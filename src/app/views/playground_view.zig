//! The "Playground" tab: a small network learns to separate two classes of
//! points in the plane while the decision boundary is drawn as it forms.
const std = @import("std");
const c = @import("sdl");
const nn = @import("nn");
const playground = @import("../playground.zig");
const Session = playground.Session;
const landscape_mod = @import("../landscape.zig");
const Landscape = landscape_mod.Landscape;
const help = @import("../help.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const Color = ui_mod.Color;
const theme = ui_mod.theme;

const default_hidden = "16, 16";
const default_learning_rate = "0.01";
const max_layer_size = 128;

/// Epochs trained per frame at each speed setting.
const speeds = [_]u32{ 1, 4, 16 };
const speed_labels = [_][]const u8{ "1x", "4x", "16x" };

/// The prediction is sampled on a grid of this many cells per side.
const grid = 100;

// ---- layout ----

const left_card: Rect = .{ .x = 20, .y = 56, .w = 440, .h = 624 };
const right_card: Rect = .{ .x = 480, .y = 56, .w = 440, .h = 624 };
const left_x = left_card.x + 20;
const right_x = right_card.x + 20;
const field_x = left_x + 150;

const hidden_field_rect: Rect = .{ .x = field_x, .y = 176, .w = 250, .h = 34 };
const activation_rect: Rect = .{ .x = field_x, .y = 220, .w = 160, .h = 34 };
const rate_field_rect: Rect = .{ .x = field_x, .y = 264, .w = 160, .h = 34 };
const start_button_rect: Rect = .{ .x = left_x, .y = 362, .w = 128, .h = 42 };
const step_button_rect: Rect = .{ .x = left_x + 136, .y = 362, .w = 128, .h = 42 };
const reset_button_rect: Rect = .{ .x = left_x + 272, .y = 362, .w = 128, .h = 42 };
const plot_rect: Rect = .{ .x = right_x, .y = 112, .w = 400, .h = 400 };

fn optionRect(index: usize, y: i32) Rect {
    return .{ .x = field_x + @as(i32, @intCast(index)) * 85, .y = y, .w = 80, .h = 34 };
}

/// Widget identifiers; kept apart from those of the other tabs.
const Id = enum(u32) { shape_first = 40, hidden = 50, activation, rate, speed_first = 55, start = 60, reset, show_boundary, show_landscape, step };

/// What the right-hand card shows.
const Plot = enum { boundary, landscape };
/// Rows of the loss landscape computed per frame.
const landscape_rows_per_frame = 3;

fn id(widget: Id) u32 {
    return @backingInt(widget);
}

const MessageKind = enum { info, warning, failure };

pub const PlaygroundView = struct {
    allocator: std.mem.Allocator,
    renderer: *c.SDL_Renderer,
    /// The network's prediction over the plane.
    boundary_texture: *c.SDL_Texture,
    boundary_dirty: bool = true,

    plot: Plot = .boundary,
    /// The loss around the current weights; null if it could not be set up.
    landscape: ?Landscape = null,
    landscape_texture: *c.SDL_Texture,
    landscape_range: struct { min: f32, max: f32 } = .{ .min = 0, .max = 1 },

    shape: playground.Shape = .spiral,
    hidden_field: ui_mod.TextField = .init(default_hidden),
    activation: nn.Activation = .relu,
    rate_field: ui_mod.TextField = .init(default_learning_rate),
    learning_rate: f32 = 0.01,
    speed: usize = 0,

    session: ?Session = null,
    running: bool = false,
    points_seed: u64,
    seed_prng: std.Random.DefaultPrng,

    message: [160]u8 = undefined,
    message_len: usize = 0,
    message_kind: MessageKind = .info,

    pub fn init(allocator: std.mem.Allocator, renderer: *c.SDL_Renderer, seed: u64) !PlaygroundView {
        const texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            grid,
            grid,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(texture);
        // Smooth the coarse grid when it is stretched over the plot.
        _ = c.SDL_SetTextureScaleMode(texture, c.SDL_ScaleModeLinear);

        const landscape_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            landscape_mod.resolution,
            landscape_mod.resolution,
        ) orelse return error.SdlFailed;
        _ = c.SDL_SetTextureScaleMode(landscape_texture, c.SDL_ScaleModeLinear);

        var prng = std.Random.DefaultPrng.init(seed);
        var view: PlaygroundView = .{
            .allocator = allocator,
            .renderer = renderer,
            .boundary_texture = texture,
            .landscape_texture = landscape_texture,
            .points_seed = prng.random().int(u64),
            .seed_prng = prng,
        };
        _ = view.rebuild();
        return view;
    }

    pub fn deinit(self: *PlaygroundView) void {
        if (self.landscape) |*landscape| landscape.deinit();
        if (self.session) |*session| session.deinit();
        c.SDL_DestroyTexture(self.landscape_texture);
        c.SDL_DestroyTexture(self.boundary_texture);
    }

    fn setMessage(self: *PlaygroundView, kind: MessageKind, comptime format: []const u8, args: anytype) void {
        const text = std.fmt.bufPrint(&self.message, format, args) catch self.message[0..0];
        self.message_len = text.len;
        self.message_kind = kind;
    }

    fn parseHidden(self: *PlaygroundView, out: *[nn.max_hidden_layers]nn.LayerSpec) ?[]nn.LayerSpec {
        return nn.parseHiddenLayers(self.hidden_field.slice(), self.activation, max_layer_size, out) catch |err| {
            switch (err) {
                error.TooManyLayers => self.setMessage(.warning, "At most {d} hidden layers.", .{nn.max_hidden_layers}),
                error.InvalidLayerSize => self.setMessage(.warning, "Hidden layer sizes must be from 1 to {d}, e.g. \"16, 16\".", .{max_layer_size}),
                error.InvalidLayer => self.setMessage(.warning, "Hidden layers are a list of sizes, e.g. \"16, 16\".", .{}),
            }
            return null;
        };
    }

    /// Replaces the network with a freshly initialized one built from the
    /// current settings. Returns false if the settings are invalid.
    fn rebuild(self: *PlaygroundView) bool {
        var specs: [nn.max_hidden_layers]nn.LayerSpec = undefined;
        const hidden = self.parseHidden(&specs) orelse return false;
        const session = Session.init(
            self.allocator,
            self.shape,
            hidden,
            self.points_seed,
            self.seed_prng.random().int(u64),
        ) catch |err| {
            switch (err) {
                error.InvalidArchitecture => self.setMessage(.warning, "Only plain layer sizes work here: the input is not an image.", .{}),
                else => self.setMessage(.failure, "Could not create the network: {s}", .{@errorName(err)}),
            }
            return false;
        };
        if (self.session) |*old| old.deinit();
        self.session = session;
        self.boundary_dirty = true;

        // The loss landscape starts over from the new weights.
        if (self.landscape) |*old| old.deinit();
        self.landscape = Landscape.init(self.allocator, &self.session.?.net, self.seed_prng.random().int(u64)) catch null;
        self.message_len = 0;
        return true;
    }

    /// Whether the network was built from the settings currently shown.
    fn sessionMatchesSettings(self: *PlaygroundView) bool {
        const session = &(self.session orelse return false);
        var specs: [nn.max_hidden_layers]nn.LayerSpec = undefined;
        const hidden = self.parseHidden(&specs) orelse return false;
        return session.net.matchesSpecs(hidden);
    }

    /// Checks the settings before training. Returns false, with a message,
    /// if they are invalid.
    fn prepare(self: *PlaygroundView, ui: *Ui) bool {
        const rate = std.fmt.parseFloat(f32, self.rate_field.slice()) catch 0.0;
        if (!(rate > 0.0 and rate <= 1.0)) {
            self.setMessage(.warning, "Learning rate must be greater than 0 and at most 1.", .{});
            return false;
        }
        self.learning_rate = rate;
        // Changed layer settings take effect by starting over.
        if (!self.sessionMatchesSettings() and !self.rebuild()) return false;
        self.message_len = 0;
        ui.focus = null;
        return true;
    }

    fn start(self: *PlaygroundView, ui: *Ui) void {
        if (self.prepare(ui)) self.running = true;
    }

    /// Trains for exactly one epoch: one pass over the points.
    fn step(self: *PlaygroundView, ui: *Ui) void {
        if (self.running or !self.prepare(ui)) return;
        self.train(1);
    }

    pub fn toggleRunning(self: *PlaygroundView, ui: *Ui) void {
        if (self.running) self.running = false else self.start(ui);
    }

    fn setShape(self: *PlaygroundView, shape: playground.Shape) void {
        if (shape == self.shape) return;
        const previous = self.shape;
        self.shape = shape;
        self.running = false;
        self.points_seed = self.seed_prng.random().int(u64);
        if (!self.rebuild()) self.shape = previous;
    }

    /// Called every frame, whether or not the tab is visible.
    pub fn update(self: *PlaygroundView) void {
        if (!self.running) return;

        // The learning rate can be changed while training.
        const rate = std.fmt.parseFloat(f32, self.rate_field.slice()) catch 0.0;
        if (rate > 0.0 and rate <= 1.0) self.learning_rate = rate;

        self.train(speeds[self.speed]);
    }

    /// Trains for `epochs` passes over the points and brings everything
    /// shown up to date.
    fn train(self: *PlaygroundView, epochs: u32) void {
        const session = &(self.session orelse return);
        for (0..epochs) |_| session.trainEpoch(self.learning_rate);
        session.evaluate();
        self.boundary_dirty = true;
        if (self.landscape) |*landscape| landscape.record(&session.net);

        if (!std.math.isFinite(session.loss)) {
            self.running = false;
            self.setMessage(.failure, "Training diverged. Reset and try a smaller learning rate.", .{});
        }
    }

    /// Samples the network's prediction over the plane into the texture.
    fn renderBoundary(self: *PlaygroundView) void {
        const session = &(self.session orelse return);
        var pixels: [grid * grid]u32 = undefined;
        for (0..grid) |row| {
            // The y axis points up.
            const y = 1.0 - 2.0 * (@as(f32, @floatFromInt(row)) + 0.5) / grid;
            for (0..grid) |column| {
                const x = -1.0 + 2.0 * (@as(f32, @floatFromInt(column)) + 0.5) / grid;
                const probability = session.probabilityAt(x, y);
                // The class color, brighter where the network is more confident.
                const tint = if (probability >= 0.5) theme.class_b else theme.class_a;
                const confidence = @abs(2.0 * probability - 1.0);
                pixels[row * grid + column] = shade(tint, 0.12 + 0.38 * confidence);
            }
        }
        _ = c.SDL_UpdateTexture(self.boundary_texture, null, &pixels, grid * @sizeOf(u32));
    }

    fn shade(color: Color, amount: f32) u32 {
        const base = theme.field;
        const r: u32 = @intFromFloat(@as(f32, @floatFromInt(base.r)) + (@as(f32, @floatFromInt(color.r)) - @as(f32, @floatFromInt(base.r))) * amount);
        const g: u32 = @intFromFloat(@as(f32, @floatFromInt(base.g)) + (@as(f32, @floatFromInt(color.g)) - @as(f32, @floatFromInt(base.g))) * amount);
        const b: u32 = @intFromFloat(@as(f32, @floatFromInt(base.b)) + (@as(f32, @floatFromInt(color.b)) - @as(f32, @floatFromInt(base.b))) * amount);
        return 0xFF000000 | (r << 16) | (g << 8) | b;
    }

    // ---- drawing ----

    pub fn draw(self: *PlaygroundView, ui: *Ui) void {
        self.drawSettingsCard(ui);
        self.drawPlotCard(ui);
    }

    fn drawSettingsCard(self: *PlaygroundView, ui: *Ui) void {
        var buffer: [128]u8 = undefined;

        ui.panel(left_card, theme.panel, theme.border);
        ui.headingWithHelp(left_x, 70, "Playground", &help.playground);
        ui.text(left_x, 104, "A network with two inputs (x, y) learns to separate two classes.", .small, theme.text_dim);

        ui.text(left_x, 140, "Dataset", .body, theme.text);
        for ([_]playground.Shape{ .spiral, .circles, .xor }, 0..) |shape, i| {
            const widget = id(.shape_first) + @as(u32, @intCast(i));
            if (ui.toggle(widget, optionRect(i, 132), shape.label(), self.shape == shape, true)) self.setShape(shape);
        }

        // The layer settings are fixed while training; pause or reset to change them.
        const editable = !self.running;
        const label_color = if (editable) theme.text else theme.text_disabled;
        ui.labelWithHelp(left_x, 184, "Hidden layers", .body, label_color, &help.playground_layers);
        ui.textField(id(.hidden), hidden_field_rect, &self.hidden_field, .list, editable);
        ui.text(left_x, 228, "Activation", .body, label_color);
        if (ui.button(id(.activation), activation_rect, self.activation.label(), .secondary, editable)) {
            self.activation = self.activation.next();
        }
        ui.text(left_x, 272, "Learning rate", .body, theme.text);
        ui.textField(id(.rate), rate_field_rect, &self.rate_field, .decimal, true);

        ui.text(left_x, 316, "Speed", .body, theme.text);
        for (speed_labels, 0..) |label, i| {
            const widget = id(.speed_first) + @as(u32, @intCast(i));
            if (ui.toggle(widget, optionRect(i, 308), label, self.speed == i, true)) self.speed = i;
        }

        const start_label = if (self.running) "Pause" else if (self.session != null and self.session.?.epoch > 0) "Continue" else "Start";
        if (ui.button(id(.start), start_button_rect, start_label, .primary, true)) self.toggleRunning(ui);
        // One epoch per click, for watching training a step at a time.
        if (ui.button(id(.step), step_button_rect, "Step", .secondary, !self.running)) self.step(ui);
        if (ui.button(id(.reset), reset_button_rect, "Reset", .secondary, true)) {
            self.running = false;
            _ = self.rebuild();
        }

        // Statistics.
        if (self.session) |*session| {
            const columns = [_]struct { label: []const u8, x: i32 }{
                .{ .label = "Epoch", .x = left_x },
                .{ .label = "Loss", .x = left_x + 140 },
                .{ .label = "Accuracy", .x = left_x + 280 },
            };
            for (columns) |column| ui.text(column.x, 432, column.label, .small, theme.text_dim);
            ui.text(columns[0].x, 452, std.fmt.bufPrint(&buffer, "{d}", .{session.epoch}) catch "", .heading, theme.text);
            ui.text(columns[1].x, 452, std.fmt.bufPrint(&buffer, "{d:.4}", .{session.loss}) catch "", .heading, theme.text);
            ui.text(columns[2].x, 452, std.fmt.bufPrint(&buffer, "{d:.1}%", .{session.accuracy}) catch "", .heading, theme.text);

            var arch_buffer: [64]u8 = undefined;
            var writer: std.Io.Writer = .fixed(&buffer);
            writer.print("{s}", .{session.net.describe(&arch_buffer)}) catch {};
            if (session.net.firstActivation()) |activation| writer.print(", {s}", .{activation.label()}) catch {};
            writer.print(", {d} parameters", .{session.net.parameterCount()}) catch {};
            ui.text(left_x, 500, writer.buffered(), .small, theme.text_dim);
        }

        ui.text(left_x, 548, "Space starts and pauses. Step trains for one epoch.", .small, theme.text_disabled);
        ui.text(left_x, 568, "Reset starts over with new random weights.", .small, theme.text_disabled);
        ui.text(left_x, 588, "Choosing a dataset generates new points.", .small, theme.text_disabled);

        const message_color = switch (self.message_kind) {
            .info => theme.text_dim,
            .warning => theme.warning,
            .failure => theme.danger_hover,
        };
        ui.text(left_x, 646, self.message[0..self.message_len], .small, message_color);
    }

    fn drawPlotCard(self: *PlaygroundView, ui: *Ui) void {
        ui.panel(right_card, theme.panel, theme.border);
        ui.text(right_x, 70, if (self.plot == .boundary) "Decision boundary" else "Loss landscape", .heading, theme.text);
        if (ui.toggle(id(.show_boundary), .{ .x = right_x + 214, .y = 68, .w = 91, .h = 30 }, "Boundary", self.plot == .boundary, true)) {
            self.plot = .boundary;
        }
        if (ui.toggle(id(.show_landscape), .{ .x = right_x + 309, .y = 68, .w = 91, .h = 30 }, "Landscape", self.plot == .landscape, true)) {
            self.plot = .landscape;
        }
        switch (self.plot) {
            .boundary => self.drawBoundary(ui),
            .landscape => self.drawLandscape(ui),
        }
    }

    fn drawBoundary(self: *PlaygroundView, ui: *Ui) void {
        if (self.boundary_dirty) {
            self.boundary_dirty = false;
            self.renderBoundary();
        }
        var dst: c.SDL_Rect = .{ .x = plot_rect.x, .y = plot_rect.y, .w = plot_rect.w, .h = plot_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.boundary_texture, null, &dst);
        ui.strokeRect(plot_rect.inset(-1), theme.border);

        if (self.session) |*session| {
            for (session.points.positions, session.points.labels) |position, label| {
                const half_w: f32 = @floatFromInt(@divTrunc(plot_rect.w, 2));
                const half_h: f32 = @floatFromInt(@divTrunc(plot_rect.h, 2));
                const px = plot_rect.x + @as(i32, @intFromFloat((position[0] + 1.0) * half_w));
                const py = plot_rect.y + @as(i32, @intFromFloat((1.0 - position[1]) * half_h));
                ui.fillRect(.{ .x = px - 3, .y = py - 3, .w = 7, .h = 7 }, theme.field);
                ui.fillRect(.{ .x = px - 2, .y = py - 2, .w = 5, .h = 5 }, if (label == 0) theme.class_a else theme.class_b);
            }
        }

        // Legend.
        ui.fillRect(.{ .x = right_x, .y = 534, .w = 12, .h = 12 }, theme.class_a);
        ui.text(right_x + 18, 532, "class A", .small, theme.text_dim);
        ui.fillRect(.{ .x = right_x + 84, .y = 534, .w = 12, .h = 12 }, theme.class_b);
        ui.text(right_x + 102, 532, "class B", .small, theme.text_dim);
        ui.helpIcon(right_x + 384, 531, &help.boundary);
        ui.text(right_x, 560, "The background is the class the network predicts at each", .small, theme.text_disabled);
        ui.text(right_x, 580, "position, brighter where it is more confident.", .small, theme.text_disabled);
    }

    /// From dark blue (low loss) through teal and orange to pale yellow (high).
    fn landscapeColor(t: f32) Color {
        const stops = [_]Color{ Color.rgb(0x0d143c), Color.rgb(0x266e8c), Color.rgb(0xf0aa3c), Color.rgb(0xfaf0aa) };
        const scaled = std.math.clamp(t, 0.0, 1.0) * @as(f32, stops.len - 1);
        const index: usize = @min(@as(usize, @intFromFloat(scaled)), stops.len - 2);
        const blend = scaled - @as(f32, @floatFromInt(index));
        const a = stops[index];
        const b = stops[index + 1];
        return .{
            .r = @intFromFloat(@as(f32, @floatFromInt(a.r)) + (@as(f32, @floatFromInt(b.r)) - @as(f32, @floatFromInt(a.r))) * blend),
            .g = @intFromFloat(@as(f32, @floatFromInt(a.g)) + (@as(f32, @floatFromInt(b.g)) - @as(f32, @floatFromInt(a.g))) * blend),
            .b = @intFromFloat(@as(f32, @floatFromInt(a.b)) + (@as(f32, @floatFromInt(b.b)) - @as(f32, @floatFromInt(a.b))) * blend),
        };
    }

    /// Position on the plot of a point of the landscape, kept inside the plot.
    fn landscapePixel(point: [2]f32) [2]i32 {
        const u = (point[0] - landscape_mod.u_min) / (landscape_mod.u_max - landscape_mod.u_min);
        const v = (landscape_mod.v_max - point[1]) / (landscape_mod.v_max - landscape_mod.v_min);
        return .{
            plot_rect.x + @as(i32, @intFromFloat(std.math.clamp(u, 0.0, 1.0) * @as(f32, @floatFromInt(plot_rect.w - 1)))),
            plot_rect.y + @as(i32, @intFromFloat(std.math.clamp(v, 0.0, 1.0) * @as(f32, @floatFromInt(plot_rect.h - 1)))),
        };
    }

    fn drawLandscape(self: *PlaygroundView, ui: *Ui) void {
        var buffer: [64]u8 = undefined;
        ui.panel(plot_rect.inset(-1), theme.field, theme.border);

        const session = &(self.session orelse return);
        const landscape = &(self.landscape orelse {
            ui.textCentered(plot_rect, "Not available for this network", .small, theme.text_disabled);
            return;
        });

        // Compute a little more of the picture every frame.
        if (landscape.advance(&session.net, &session.points, landscape_rows_per_frame)) {
            const bounds = landscape.range();
            self.landscape_range = .{ .min = bounds.min, .max = bounds.max };
            // Losses span orders of magnitude, so color by their logarithm.
            const low = @log(@max(bounds.min, 1e-6));
            const high = @max(@log(@max(bounds.max, 1e-6)), low + 1e-3);
            var pixels: [landscape_mod.resolution * landscape_mod.resolution]u32 = undefined;
            for (landscape.values, &pixels) |value, *pixel| {
                const color = landscapeColor((@log(@max(value, 1e-6)) - low) / (high - low));
                pixel.* = 0xFF000000 | (@as(u32, color.r) << 16) | (@as(u32, color.g) << 8) | color.b;
            }
            _ = c.SDL_UpdateTexture(self.landscape_texture, null, &pixels, landscape_mod.resolution * @sizeOf(u32));
        }
        if (!landscape.have_values) {
            ui.textCentered(plot_rect, "Computing...", .small, theme.text_disabled);
            return;
        }

        var dst: c.SDL_Rect = .{ .x = plot_rect.x, .y = plot_rect.y, .w = plot_rect.w, .h = plot_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.landscape_texture, null, &dst);

        // The path training took, projected onto the picture.
        var previous: ?[2]i32 = null;
        for (0..landscape.history_len) |i| {
            const pixel = landscapePixel(landscape.pathPoint(i));
            if (previous) |from| {
                ui.line(from[0], from[1], pixel[0], pixel[1], theme.text);
                ui.line(from[0], from[1] + 1, pixel[0], pixel[1] + 1, theme.text);
            }
            previous = pixel;
        }

        // Where training started, and where the weights are now.
        const origin = landscapePixel(landscape.startPoint());
        const now = landscapePixel(.{ 0, 0 });
        ui.fillRect(.{ .x = origin[0] - 5, .y = origin[1] - 5, .w = 11, .h = 11 }, theme.background);
        ui.strokeRect(.{ .x = origin[0] - 5, .y = origin[1] - 5, .w = 11, .h = 11 }, theme.text);
        ui.fillRect(.{ .x = now[0] - 5, .y = now[1] - 5, .w = 11, .h = 11 }, theme.text);
        ui.strokeRect(.{ .x = now[0] - 6, .y = now[1] - 6, .w = 13, .h = 13 }, theme.background);
        if (session.epoch > 0) ui.text(origin[0] - 14, origin[1] + 10, "start", .small, theme.text);
        ui.text(now[0] - 10, now[1] + 10, "now", .small, theme.text);

        // Color scale.
        const ramp: Rect = .{ .x = right_x + 70, .y = 534, .w = 200, .h = 12 };
        var x: i32 = 0;
        while (x < ramp.w) : (x += 4) {
            const t = @as(f32, @floatFromInt(x)) / @as(f32, @floatFromInt(ramp.w - 1));
            ui.fillRect(.{ .x = ramp.x + x, .y = ramp.y, .w = 4, .h = ramp.h }, landscapeColor(t));
        }
        ui.text(right_x, 532, std.fmt.bufPrint(&buffer, "loss {d:.3}", .{self.landscape_range.min}) catch "", .small, theme.text_dim);
        ui.text(ramp.x + ramp.w + 8, 532, std.fmt.bufPrint(&buffer, "{d:.3}", .{self.landscape_range.max}) catch "", .small, theme.text_dim);
        ui.helpIcon(right_x + 384, 531, &help.landscape);

        ui.text(right_x, 560, "The loss on a flat slice through the space of all weights,", .small, theme.text_disabled);
        ui.text(right_x, 580, "chosen to pass through the starting and the current weights.", .small, theme.text_disabled);
        ui.text(right_x, 600, "The line is the path training took, seen from above.", .small, theme.text_disabled);
    }
};
