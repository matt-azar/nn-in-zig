//! The "2D Classifier" tab: a small network learns to separate two classes of
//! points in the plane while the decision boundary is drawn as it forms.
const std = @import("std");
const c = @import("sdl");
const nn = @import("nn");
const classifier_2d = @import("../classifier_2d.zig");
const Session = classifier_2d.Session;
const loss_surface_mod = @import("../loss_surface.zig");
const LossSurface = loss_surface_mod.LossSurface;
const help = @import("../help.zig");
const boundary = @import("boundary.zig");
const schedule_control = @import("schedule_control.zig");
const schedule_mod = @import("../schedule.zig");
const relief = @import("../relief.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

const default_hidden = "16, 16";
const default_learning_rate = "0.01";
const max_layer_size = 128;
/// The numbers of the schedules are per epoch, and an epoch here is only 400
/// points, so training runs for hundreds of them.
const schedule_defaults: schedule_control.Defaults = .{
    .kind = .constant,
    .exponential = "0.995",
    .inverse_time = "0.01",
    .cosine_period = "200",
    .plateau = "0.5",
};
/// For the plateau schedule: the loss is averaged over this many epochs.
const plateau_window = 10;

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
const schedule_y = 308;
const speed_y = 352;
const start_button_rect: Rect = .{ .x = left_x, .y = 402, .w = 128, .h = 42 };
const step_button_rect: Rect = .{ .x = left_x + 136, .y = 402, .w = 128, .h = 42 };
const reset_button_rect: Rect = .{ .x = left_x + 272, .y = 402, .w = 128, .h = 42 };
const statistics_y = 468;
const plot_rect: Rect = .{ .x = right_x, .y = 112, .w = 400, .h = 400 };

fn optionRect(index: usize, y: i32) Rect {
    return .{ .x = field_x + @as(i32, @intCast(index)) * 85, .y = y, .w = 80, .h = 34 };
}

/// Widget identifiers; kept apart from those of the other tabs.
const Id = enum(u32) { shape_first = 40, hidden = 50, activation, rate, speed_first = 55, start = 60, reset, show_boundary, show_surface, step, schedule, schedule_number };

/// What the right-hand card shows.
const Plot = enum { boundary, surface };
/// Rows of the loss surface computed per frame.
const surface_rows_per_frame = 3;

fn id(widget: Id) u32 {
    return @backingInt(widget);
}

const MessageKind = enum { info, warning, failure };

pub const Classifier2dView = struct {
    allocator: std.mem.Allocator,
    renderer: *c.SDL_Renderer,
    /// The network's prediction over the plane.
    boundary_texture: *c.SDL_Texture,
    boundary_dirty: bool = true,

    plot: Plot = .boundary,
    /// The loss around the current weights; null if it could not be set up.
    surface: ?LossSurface = null,
    /// The contour map, one texture pixel per screen pixel of the plot.
    surface_texture: *c.SDL_Texture,
    surface_pixels: []u32,
    /// The contour band of each pixel, for finding the lines between bands.
    surface_bands: []u8,
    surface_range: struct { min: f32, max: f32 } = .{ .min = 0, .max = 1 },

    shape: classifier_2d.Shape = .spiral,
    hidden_field: ui_mod.TextField = .init(default_hidden),
    activation: nn.Activation = .relu,
    rate_field: ui_mod.TextField = .init(default_learning_rate),
    /// The learning rate as entered: where the schedule starts from.
    learning_rate: f32 = 0.01,
    schedule: schedule_control.ScheduleControl = .init(schedule_defaults),
    /// The learning rate as the schedule changes it, with time in epochs.
    rate: schedule_mod.Rate = .init(.constant, 0.01, 0, plateau_window),
    speed: usize = 0,

    session: ?Session = null,
    running: bool = false,
    points_seed: u64,
    seed_prng: std.Random.DefaultPrng,

    message: [160]u8 = undefined,
    message_len: usize = 0,
    message_kind: MessageKind = .info,

    pub fn init(allocator: std.mem.Allocator, renderer: *c.SDL_Renderer, seed: u64) !Classifier2dView {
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

        const surface_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            plot_rect.w,
            plot_rect.h,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(surface_texture);
        const pixel_count: usize = @intCast(plot_rect.w * plot_rect.h);
        const surface_pixels = try allocator.alloc(u32, pixel_count);
        errdefer allocator.free(surface_pixels);
        const surface_bands = try allocator.alloc(u8, pixel_count);
        errdefer allocator.free(surface_bands);

        var prng = std.Random.DefaultPrng.init(seed);
        var view: Classifier2dView = .{
            .allocator = allocator,
            .renderer = renderer,
            .boundary_texture = texture,
            .surface_texture = surface_texture,
            .surface_pixels = surface_pixels,
            .surface_bands = surface_bands,
            .points_seed = prng.random().int(u64),
            .seed_prng = prng,
        };
        _ = view.rebuild();
        return view;
    }

    pub fn deinit(self: *Classifier2dView) void {
        if (self.surface) |*surface| surface.deinit();
        if (self.session) |*session| session.deinit();
        self.allocator.free(self.surface_bands);
        self.allocator.free(self.surface_pixels);
        c.SDL_DestroyTexture(self.surface_texture);
        c.SDL_DestroyTexture(self.boundary_texture);
    }

    fn setMessage(self: *Classifier2dView, kind: MessageKind, comptime format: []const u8, args: anytype) void {
        const text = std.fmt.bufPrint(&self.message, format, args) catch self.message[0..0];
        self.message_len = text.len;
        self.message_kind = kind;
    }

    fn parseHidden(self: *Classifier2dView, out: *[nn.max_hidden_layers]nn.LayerSpec) ?[]nn.LayerSpec {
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
    fn rebuild(self: *Classifier2dView) bool {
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
        // The schedule starts over with the new network.
        self.rate = .init(self.rate.schedule, self.learning_rate, 0, plateau_window);

        // The loss surface starts over from the new weights.
        if (self.surface) |*old| old.deinit();
        self.surface = LossSurface.init(self.allocator, &self.session.?.net, self.seed_prng.random().int(u64)) catch null;
        self.message_len = 0;
        return true;
    }

    /// Whether the network was built from the settings currently shown.
    fn sessionMatchesSettings(self: *Classifier2dView) bool {
        const session = &(self.session orelse return false);
        var specs: [nn.max_hidden_layers]nn.LayerSpec = undefined;
        const hidden = self.parseHidden(&specs) orelse return false;
        return session.net.matchesSpecs(hidden);
    }

    /// Checks the settings before training. Returns false, with a message,
    /// if they are invalid.
    fn prepare(self: *Classifier2dView, ui: *Ui) bool {
        const rate = std.fmt.parseFloat(f32, self.rate_field.slice()) catch 0.0;
        if (!(rate > 0.0 and rate <= 1.0)) {
            self.setMessage(.warning, "Learning rate must be greater than 0 and at most 1.", .{});
            return false;
        }
        const schedule = self.schedule.schedule(null) orelse {
            self.setMessage(.warning, "{s}", .{self.schedule.requirement()});
            return false;
        };
        self.learning_rate = rate;
        // Changed layer settings take effect by starting over.
        if (!self.sessionMatchesSettings() and !self.rebuild()) return false;
        self.rate.follow(schedule, rate, self.time());
        self.message_len = 0;
        ui.focus = null;
        return true;
    }

    fn start(self: *Classifier2dView, ui: *Ui) void {
        if (self.prepare(ui)) self.running = true;
    }

    /// Trains for exactly one epoch: one pass over the points.
    fn step(self: *Classifier2dView, ui: *Ui) void {
        if (self.running or !self.prepare(ui)) return;
        self.train(1);
    }

    pub fn toggleRunning(self: *Classifier2dView, ui: *Ui) void {
        if (self.running) self.running = false else self.start(ui);
    }

    fn setShape(self: *Classifier2dView, shape: classifier_2d.Shape) void {
        if (shape == self.shape) return;
        const previous = self.shape;
        self.shape = shape;
        self.running = false;
        self.points_seed = self.seed_prng.random().int(u64);
        if (!self.rebuild()) self.shape = previous;
    }

    /// Called every frame, whether or not the tab is visible.
    pub fn update(self: *Classifier2dView) void {
        if (!self.running) return;

        // The learning rate and its schedule can be changed while training.
        // A setting that is not usable is ignored until it is.
        const rate = std.fmt.parseFloat(f32, self.rate_field.slice()) catch 0.0;
        if (rate > 0.0 and rate <= 1.0) self.learning_rate = rate;
        self.rate.follow(self.schedule.schedule(null) orelse self.rate.schedule, self.learning_rate, self.time());

        self.train(speeds[self.speed]);
    }

    /// The time the schedule goes by: the number of epochs trained.
    fn time(self: *const Classifier2dView) f32 {
        const session = &(self.session orelse return 0.0);
        return @floatFromInt(session.epoch);
    }

    /// The learning rate of the next epoch.
    fn currentRate(self: *const Classifier2dView) f32 {
        return self.rate.at(self.time());
    }

    /// Trains for `epochs` passes over the points and brings everything
    /// shown up to date.
    fn train(self: *Classifier2dView, epochs: u32) void {
        const session = &(self.session orelse return);
        for (0..epochs) |_| {
            session.trainEpoch(self.currentRate());
            self.rate.observe(session.training_loss);
        }
        session.evaluate();
        self.boundary_dirty = true;
        if (self.surface) |*surface| surface.record(&session.net);

        if (!std.math.isFinite(session.loss)) {
            self.running = false;
            self.setMessage(.failure, "Training diverged. Reset and try a smaller learning rate.", .{});
        }
    }

    /// Samples the network's prediction over the plane into the texture.
    fn renderBoundary(self: *Classifier2dView) void {
        const session = &(self.session orelse return);
        var pixels: [grid * grid]u32 = undefined;
        boundary.render(&session.net, &pixels, grid);
        _ = c.SDL_UpdateTexture(self.boundary_texture, null, &pixels, grid * @sizeOf(u32));
    }

    // ---- drawing ----

    pub fn draw(self: *Classifier2dView, ui: *Ui) void {
        self.drawSettingsCard(ui);
        self.drawPlotCard(ui);
    }

    fn drawSettingsCard(self: *Classifier2dView, ui: *Ui) void {
        var buffer: [128]u8 = undefined;

        ui.panel(left_card, theme.panel, theme.border);
        ui.headingWithHelp(left_x, 70, "2D Classifier", &help.classifier_2d);

        ui.text(left_x, 140, "Dataset", .body, theme.text);
        for ([_]classifier_2d.Shape{ .spiral, .circles, .xor }, 0..) |shape, i| {
            const widget = id(.shape_first) + @as(u32, @intCast(i));
            if (ui.toggle(widget, optionRect(i, 132), shape.label(), self.shape == shape, true)) self.setShape(shape);
        }

        // The layer settings are fixed while training; pause or reset to change them.
        const editable = !self.running;
        const label_color = if (editable) theme.text else theme.text_disabled;
        ui.labelWithHelp(left_x, 184, "Hidden layers", .body, label_color, &help.classifier_2d_layers);
        ui.textField(id(.hidden), hidden_field_rect, &self.hidden_field, .list, editable);
        ui.labelWithHelp(left_x, 228, "Activation", .body, label_color, &help.activation);
        if (ui.button(id(.activation), activation_rect, self.activation.label(), .secondary, editable)) {
            self.activation = self.activation.next();
        }
        ui.text(left_x, 272, "Learning rate", .body, theme.text);
        ui.textField(id(.rate), rate_field_rect, &self.rate_field, .decimal, true);

        ui.labelWithHelp(left_x, schedule_y + 8, "Rate schedule", .body, theme.text, &help.schedule);
        self.schedule.draw(ui, id(.schedule), id(.schedule_number), field_x, schedule_y, true);

        ui.text(left_x, speed_y + 8, "Speed", .body, theme.text);
        for (speed_labels, 0..) |label, i| {
            const widget = id(.speed_first) + @as(u32, @intCast(i));
            if (ui.toggle(widget, optionRect(i, speed_y), label, self.speed == i, true)) self.speed = i;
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
            for (columns) |column| ui.text(column.x, statistics_y, column.label, .small, theme.text_dim);
            ui.text(columns[0].x, statistics_y + 20, std.fmt.bufPrint(&buffer, "{d}", .{session.epoch}) catch "", .heading, theme.text);
            ui.text(columns[1].x, statistics_y + 20, std.fmt.bufPrint(&buffer, "{d:.4}", .{session.loss}) catch "", .heading, theme.text);
            ui.text(columns[2].x, statistics_y + 20, std.fmt.bufPrint(&buffer, "{d:.1}%", .{session.accuracy}) catch "", .heading, theme.text);

            // The learning rate now: shows the schedule at work.
            const rate = self.currentRate();
            const rate_text = std.fmt.bufPrint(&buffer, "Learning rate now {d:.[1]}", .{ rate, schedule_mod.significantDecimals(rate) }) catch "";
            ui.text(left_x, statistics_y + 62, rate_text, .small, theme.text_dim);

            var arch_buffer: [64]u8 = undefined;
            var writer: std.Io.Writer = .fixed(&buffer);
            writer.print("{s}", .{session.net.describe(&arch_buffer)}) catch {};
            if (session.net.firstActivation()) |activation| writer.print(", {s}", .{activation.label()}) catch {};
            writer.print(", {d} parameters", .{session.net.parameterCount()}) catch {};
            ui.text(left_x, statistics_y + 84, writer.buffered(), .small, theme.text_dim);
        }

        const message_color = switch (self.message_kind) {
            .info => theme.text_dim,
            .warning => theme.warning,
            .failure => theme.danger_hover,
        };
        ui.text(left_x, 646, self.message[0..self.message_len], .small, message_color);
    }

    fn drawPlotCard(self: *Classifier2dView, ui: *Ui) void {
        ui.panel(right_card, theme.panel, theme.border);
        ui.text(right_x, 70, if (self.plot == .boundary) "Decision boundary" else "Loss surface", .heading, theme.text);
        if (ui.toggle(id(.show_boundary), .{ .x = right_x + 214, .y = 68, .w = 91, .h = 30 }, "Boundary", self.plot == .boundary, true)) {
            self.plot = .boundary;
        }
        if (ui.toggle(id(.show_surface), .{ .x = right_x + 309, .y = 68, .w = 91, .h = 30 }, "Surface", self.plot == .surface, true)) {
            self.plot = .surface;
        }
        switch (self.plot) {
            .boundary => self.drawBoundary(ui),
            .surface => self.drawSurface(ui),
        }
    }

    fn drawBoundary(self: *Classifier2dView, ui: *Ui) void {
        if (self.boundary_dirty) {
            self.boundary_dirty = false;
            self.renderBoundary();
        }
        var dst: c.SDL_Rect = .{ .x = plot_rect.x, .y = plot_rect.y, .w = plot_rect.w, .h = plot_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.boundary_texture, null, &dst);
        ui.strokeRect(plot_rect.inset(-1), theme.border);

        if (self.session) |*session| boundary.drawPoints(ui, plot_rect, &session.points, 5);

        // Legend.
        ui.fillRect(.{ .x = right_x, .y = 534, .w = 12, .h = 12 }, theme.class_a);
        ui.text(right_x + 18, 532, "class A", .small, theme.text_dim);
        ui.fillRect(.{ .x = right_x + 84, .y = 534, .w = 12, .h = 12 }, theme.class_b);
        ui.text(right_x + 102, 532, "class B", .small, theme.text_dim);
        ui.helpIcon(right_x + 384, 531, &help.boundary);
    }

    const step_color = theme.step;

    /// Draws the loss as a contour map. The height is the logarithm of the
    /// loss, since losses span orders of magnitude.
    fn renderSurface(self: *Classifier2dView, surface: *const LossSurface) void {
        const res = loss_surface_mod.resolution;
        const bounds = surface.range();
        self.surface_range = .{ .min = bounds.min, .max = bounds.max };
        const low = @log(@max(bounds.min, 1e-6));
        const high = @max(@log(@max(bounds.max, 1e-6)), low + 1e-3);
        var heights: [res * res]f32 = undefined;
        for (surface.values, &heights) |value, *h| h.* = (@log(@max(value, 1e-6)) - low) / (high - low);

        relief.renderContours(
            &heights,
            res,
            self.surface_pixels,
            self.surface_bands,
            @intCast(plot_rect.w),
            @intCast(plot_rect.h),
        );
        _ = c.SDL_UpdateTexture(self.surface_texture, null, self.surface_pixels.ptr, plot_rect.w * @sizeOf(u32));
    }

    /// Position on the plot of a point of the surface, kept inside the plot.
    fn surfacePixel(point: [2]f32) [2]i32 {
        const u = (point[0] - loss_surface_mod.u_min) / (loss_surface_mod.u_max - loss_surface_mod.u_min);
        const v = (loss_surface_mod.v_max - point[1]) / (loss_surface_mod.v_max - loss_surface_mod.v_min);
        return .{
            plot_rect.x + @as(i32, @intFromFloat(std.math.clamp(u, 0.0, 1.0) * @as(f32, @floatFromInt(plot_rect.w - 1)))),
            plot_rect.y + @as(i32, @intFromFloat(std.math.clamp(v, 0.0, 1.0) * @as(f32, @floatFromInt(plot_rect.h - 1)))),
        };
    }

    /// Draws the predicted next step as an arrow from the current weights.
    /// Returns how many times it was enlarged to be visible (1 if not).
    fn drawStepArrow(ui: *Ui, from: [2]i32, next: loss_surface_mod.Step) f32 {
        const pixels_per_u = @as(f32, @floatFromInt(plot_rect.w - 1)) / (loss_surface_mod.u_max - loss_surface_mod.u_min);
        const pixels_per_v = @as(f32, @floatFromInt(plot_rect.h - 1)) / (loss_surface_mod.v_max - loss_surface_mod.v_min);
        return ui.arrow(from, next.u * pixels_per_u, -next.v * pixels_per_v, step_color);
    }

    fn drawSurface(self: *Classifier2dView, ui: *Ui) void {
        var buffer: [96]u8 = undefined;
        ui.panel(plot_rect.inset(-1), theme.field, theme.border);

        const session = &(self.session orelse return);
        const surface = &(self.surface orelse {
            ui.textCentered(plot_rect, "Not available for this network", .small, theme.text_disabled);
            return;
        });

        // Compute a little more of the picture every frame.
        if (surface.advance(&session.net, &session.points, self.currentRate(), surface_rows_per_frame)) {
            self.renderSurface(surface);
        }
        if (!surface.have_values) {
            ui.textCentered(plot_rect, "Computing...", .small, theme.text_disabled);
            return;
        }

        var dst: c.SDL_Rect = .{ .x = plot_rect.x, .y = plot_rect.y, .w = plot_rect.w, .h = plot_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.surface_texture, null, &dst);

        // The path training took, projected onto the picture.
        for ([_]bool{ false, true }) |top| {
            var previous: ?[2]i32 = null;
            for (0..surface.history_len) |i| {
                const pixel = surfacePixel(surface.pathPoint(i));
                if (previous) |from| {
                    if (top) {
                        ui.lineTop(from[0], from[1], pixel[0], pixel[1], theme.text);
                    } else {
                        ui.lineUnderside(from[0], from[1], pixel[0], pixel[1]);
                    }
                }
                previous = pixel;
            }
        }

        // Where training started, and where the weights are now.
        const origin = surfacePixel(surface.startPoint());
        const now = surfacePixel(.{ 0, 0 });
        ui.fillRect(.{ .x = origin[0] - 5, .y = origin[1] - 5, .w = 11, .h = 11 }, theme.background);
        ui.strokeRect(.{ .x = origin[0] - 5, .y = origin[1] - 5, .w = 11, .h = 11 }, theme.text);

        // The next step, then the marker of the current weights on top.
        const enlarged = drawStepArrow(ui, now, surface.step);
        ui.fillRect(.{ .x = now[0] - 6, .y = now[1] - 6, .w = 13, .h = 13 }, theme.background);
        ui.fillRect(.{ .x = now[0] - 4, .y = now[1] - 4, .w = 9, .h = 9 }, theme.text);

        // Height scale: the bands of the map, from lowest to highest loss.
        const ramp: Rect = .{ .x = right_x + 70, .y = 534, .w = 200, .h = 12 };
        const band_width = @divTrunc(ramp.w, relief.bands);
        for (0..relief.bands) |band| {
            const t = (@as(f32, @floatFromInt(band)) + 0.5) / relief.bands;
            ui.fillRect(.{ .x = ramp.x + @as(i32, @intCast(band)) * band_width, .y = ramp.y, .w = band_width, .h = ramp.h }, relief.color(t));
        }
        ui.text(right_x, 532, std.fmt.bufPrint(&buffer, "loss {d:.3}", .{self.surface_range.min}) catch "", .small, theme.text_dim);
        ui.text(ramp.x + ramp.w + 8, 532, std.fmt.bufPrint(&buffer, "{d:.3}", .{self.surface_range.max}) catch "", .small, theme.text_dim);
        ui.helpIcon(right_x + 384, 531, &help.loss_surface);

        // What the markers are, and the size of the step.
        ui.strokeRect(.{ .x = right_x, .y = 560, .w = 9, .h = 9 }, theme.text);
        ui.text(right_x + 16, 556, "start", .small, theme.text_dim);
        ui.fillRect(.{ .x = right_x + 66, .y = 560, .w = 9, .h = 9 }, theme.text);
        ui.text(right_x + 82, 556, "now", .small, theme.text_dim);
        ui.fillRect(.{ .x = right_x + 128, .y = 563, .w = 16, .h = 3 }, step_color);
        ui.text(right_x + 150, 556, "next step", .small, theme.text_dim);

        const next = surface.step;
        const gradient = std.fmt.bufPrint(&buffer, "Gradient size {d:.4}, with respect to all {d} weights", .{ next.gradient_size, session.net.parameterCount() }) catch "";
        ui.text(right_x, 580, gradient, .small, theme.text_dim);
        const share: u32 = @intFromFloat(@round(100.0 * next.in_plane));
        const summary = std.fmt.bufPrint(&buffer, "Step length {d:.4}, {d}% of it within this slice", .{ next.length, share }) catch "";
        ui.text(right_x, 600, summary, .small, theme.text_dim);
        if (enlarged > 1.05) {
            const note = std.fmt.bufPrint(&buffer, "Arrow drawn {d:.0} times longer than the step, to be visible", .{enlarged}) catch "";
            ui.text(right_x, 620, note, .small, theme.text_dim);
        } else if (enlarged < 0.95) {
            ui.text(right_x, 620, "Arrow drawn shorter than the step, to fit", .small, theme.text_dim);
        }
    }
};
