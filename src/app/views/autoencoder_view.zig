//! The "Autoencoder" tab: train a network to squeeze each digit through a
//! code of a few numbers and rebuild it. With a code of two numbers, every
//! digit becomes a point on a map, and any point on the map can be decoded
//! back into an image.
const std = @import("std");
const Io = std.Io;
const c = @import("sdl");
const nn = @import("nn");
const Network = nn.Network;
const autoencoder = @import("../autoencoder.zig");
const trainer_mod = @import("../trainer.zig");
const Trainer = trainer_mod.Trainer;
const loss_chart = @import("loss_chart.zig");
const schedule_control = @import("schedule_control.zig");
const help = @import("../help.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const Color = ui_mod.Color;
const theme = ui_mod.theme;

/// Where trained autoencoders are saved.
pub const model_file = "autoencoder.model";

const default_encoder = "128, 32";
const default_code_size = "2";
const default_epochs = "5";
const default_learning_rate = "0.0003";
const max_layer_size = 1024;
/// The numbers of the schedules are per epoch. The cosine wave spans the run.
const schedule_defaults: schedule_control.Defaults = .{
    .kind = .exponential,
    .exponential = "0.9",
    .inverse_time = "0.5",
    .cosine_period = null,
    .plateau = "0.5",
};

const side = 28;
const image_size = side * side;
const digit_count = 10;
/// Number of test digits shown on the map.
const map_points = 1500;
/// While training, the map is redrawn at most this often.
const live_refresh_ms = 400;

/// One color per digit, 0 to 9.
const digit_colors = [digit_count]Color{
    Color.rgb(0x4e79a7), Color.rgb(0xf28e2b), Color.rgb(0xe15759), Color.rgb(0x76b7b2), Color.rgb(0x59a14f),
    Color.rgb(0xedc948), Color.rgb(0xb07aa1), Color.rgb(0xff9da7), Color.rgb(0x9c755f), Color.rgb(0xd3d3d3),
};

// ---- layout ----

const left_card: Rect = .{ .x = 20, .y = 56, .w = 440, .h = 624 };
const right_card: Rect = .{ .x = 480, .y = 56, .w = 440, .h = 624 };
const left_x = left_card.x + 20;
const left_w = left_card.w - 40;
const right_x = right_card.x + 20;
const field_x = left_x + 150;

/// The settings, one per row.
const row_step = 40;
const encoder_y = 132;
const code_y = encoder_y + row_step;
const activation_y = code_y + row_step;
const epochs_y = activation_y + row_step;
const rate_y = epochs_y + row_step;
const schedule_y = rate_y + row_step;
/// A label sits this far below the top of its row.
const label_offset = 8;

const encoder_field_rect: Rect = .{ .x = field_x, .y = encoder_y, .w = 250, .h = 34 };
const code_field_rect: Rect = .{ .x = field_x, .y = code_y, .w = 80, .h = 34 };
const activation_rect: Rect = .{ .x = field_x, .y = activation_y, .w = 160, .h = 34 };
const epochs_field_rect: Rect = .{ .x = field_x, .y = epochs_y, .w = 80, .h = 34 };
const rate_field_rect: Rect = .{ .x = field_x, .y = rate_y, .w = 160, .h = 34 };
const train_button_rect: Rect = .{ .x = left_x, .y = 376, .w = 194, .h = 42 };
const load_button_rect: Rect = .{ .x = left_x + 206, .y = 376, .w = 194, .h = 42 };
const progress_rect: Rect = .{ .x = left_x, .y = 376, .w = 290, .h = 42 };
const cancel_button_rect: Rect = .{ .x = left_x + 300, .y = 376, .w = 100, .h = 42 };
const chart_rect: Rect = .{ .x = left_x, .y = 450, .w = left_w, .h = 98 };

const map_rect: Rect = .{ .x = right_x, .y = 108, .w = 340, .h = 340 };
const generated_rect: Rect = .{ .x = right_x, .y = 480, .w = 84, .h = 84 };
const strip_x = right_x + 100;
const strip_tile = 28;
const strip_step = 30;
const originals_y = 480;
const rebuilt_y = 536;

/// Widget identifiers; kept apart from those of the other tabs.
const Id = enum(u32) { encoder = 70, code, activation, epochs, rate, train, load, cancel, schedule, schedule_number };

fn id(widget: Id) u32 {
    return @backingInt(widget);
}

const MessageKind = enum { info, success, warning, failure };

pub const AutoencoderView = struct {
    allocator: std.mem.Allocator,
    renderer: *c.SDL_Renderer,
    trainer: *Trainer,
    seed_prng: std.Random.DefaultPrng,

    /// The autoencoder on display: the trained or loaded model, or, while
    /// training, the most recent copy handed over by the training thread.
    net: ?Network = null,
    /// Index of the code layer of `net`, and its size.
    code_layer: usize = 0,
    code_size: usize = 0,
    test_loss: ?f64 = null,
    description: [128]u8 = undefined,
    description_len: usize = 0,
    at_startup: bool = true,

    encoder_field: ui_mod.TextField = .init(default_encoder),
    code_field: ui_mod.TextField = .init(default_code_size),
    activation: nn.Activation = .relu,
    epochs_field: ui_mod.TextField = .init(default_epochs),
    rate_field: ui_mod.TextField = .init(default_learning_rate),
    schedule: schedule_control.ScheduleControl = .init(schedule_defaults),

    /// The codes of the first `map_points` test digits, valid when the code
    /// size is 2 and `have_map` is set.
    map_codes: [map_points][2]f32 = undefined,
    have_map: bool = false,
    last_refresh_ms: u32 = 0,

    /// One test image of each digit, and what the autoencoder makes of them.
    sample_index: [digit_count]usize = @splat(0),
    originals_texture: *c.SDL_Texture,
    rebuilt_texture: *c.SDL_Texture,
    /// The image decoded from the map position under the pointer.
    generated_texture: *c.SDL_Texture,
    have_generated: bool = false,
    generated_code: [2]f32 = .{ 0, 0 },

    message: [160]u8 = undefined,
    message_len: usize = 0,
    message_kind: MessageKind = .info,

    pub fn init(
        allocator: std.mem.Allocator,
        io: Io,
        renderer: *c.SDL_Renderer,
        data: trainer_mod.Dataset,
        seed: u64,
    ) !AutoencoderView {
        const originals = try createTexture(renderer, digit_count * side, side);
        errdefer c.SDL_DestroyTexture(originals);
        const rebuilt = try createTexture(renderer, digit_count * side, side);
        errdefer c.SDL_DestroyTexture(rebuilt);
        const generated = try createTexture(renderer, side, side);
        errdefer c.SDL_DestroyTexture(generated);

        const trainer = try allocator.create(Trainer);
        errdefer allocator.destroy(trainer);
        trainer.init(allocator, io, Io.Dir.cwd(), model_file, null, data, .autoencode);

        var view: AutoencoderView = .{
            .allocator = allocator,
            .renderer = renderer,
            .trainer = trainer,
            .seed_prng = std.Random.DefaultPrng.init(seed),
            .originals_texture = originals,
            .rebuilt_texture = rebuilt,
            .generated_texture = generated,
        };

        // The first test image of each digit.
        var found: [digit_count]bool = @splat(false);
        for (data.test_labels, 0..) |label, i| {
            if (label < digit_count and !found[label]) {
                found[label] = true;
                view.sample_index[label] = i;
            }
        }
        var pixels: [digit_count * image_size]u32 = undefined;
        for (0..digit_count) |digit| {
            const image = data.test_images.get(view.sample_index[digit]);
            for (image, 0..) |value, i| {
                pixels[(i / side) * digit_count * side + digit * side + i % side] = gray(value);
            }
        }
        _ = c.SDL_UpdateTexture(originals, null, &pixels, digit_count * side * @sizeOf(u32));
        view.clearImages();

        // Use the saved autoencoder straight away if there is one.
        try trainer.startLoading();
        return view;
    }

    pub fn deinit(self: *AutoencoderView) void {
        self.trainer.deinit();
        self.allocator.destroy(self.trainer);
        if (self.net) |*net| net.deinit();
        c.SDL_DestroyTexture(self.generated_texture);
        c.SDL_DestroyTexture(self.rebuilt_texture);
        c.SDL_DestroyTexture(self.originals_texture);
    }

    fn createTexture(renderer: *c.SDL_Renderer, width: c_int, height: c_int) !*c.SDL_Texture {
        return c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            width,
            height,
        ) orelse error.SdlFailed;
    }

    fn gray(value: u8) u32 {
        const v: u32 = value;
        return 0xFF000000 | (v << 16) | (v << 8) | v;
    }

    fn grayFromUnit(value: f32) u32 {
        return gray(@intFromFloat(std.math.clamp(value, 0.0, 1.0) * 255.0));
    }

    /// Whether training or loading is in progress.
    pub fn isBusy(self: *const AutoencoderView) bool {
        return self.trainer.isRunning();
    }

    fn setMessage(self: *AutoencoderView, kind: MessageKind, comptime format: []const u8, args: anytype) void {
        const text = std.fmt.bufPrint(&self.message, format, args) catch self.message[0..0];
        self.message_len = text.len;
        self.message_kind = kind;
    }

    fn describe(self: *AutoencoderView, comptime format: []const u8, args: anytype) void {
        const net = &(self.net orelse return);
        var writer: Io.Writer = .fixed(&self.description);
        var arch_buffer: [64]u8 = undefined;
        writer.print("{s}, " ++ format, .{net.describe(&arch_buffer)} ++ args) catch {};
        self.description_len = writer.buffered().len;
    }

    fn clearImages(self: *AutoencoderView) void {
        const blank: [digit_count * image_size]u32 = @splat(0xFF000000);
        _ = c.SDL_UpdateTexture(self.rebuilt_texture, null, &blank, digit_count * side * @sizeOf(u32));
        _ = c.SDL_UpdateTexture(self.generated_texture, null, &blank, side * @sizeOf(u32));
        self.have_generated = false;
    }

    // ---- actions ----

    fn startTraining(self: *AutoencoderView, ui: *Ui) void {
        var specs: [nn.max_hidden_layers]nn.LayerSpec = undefined;
        const encoder = nn.parseHiddenLayers(self.encoder_field.slice(), self.activation, max_layer_size, &specs) catch |err| {
            switch (err) {
                error.TooManyLayers => self.setMessage(.warning, "At most {d} encoder layers.", .{autoencoder.max_encoder_layers}),
                error.InvalidLayerSize => self.setMessage(.warning, "Layer sizes must be from 1 to {d}, e.g. \"128, 32\".", .{max_layer_size}),
                error.InvalidLayer => self.setMessage(.warning, "Encoder layers are a list of sizes, e.g. \"128, 32\".", .{}),
            }
            return;
        };
        const code_size = std.fmt.parseInt(u32, self.code_field.slice(), 10) catch 0;
        var layers: [nn.max_hidden_layers]nn.LayerSpec = undefined;
        const hidden = autoencoder.buildLayers(encoder, code_size, &layers) catch |err| {
            switch (err) {
                error.TooManyLayers => self.setMessage(.warning, "At most {d} encoder layers.", .{autoencoder.max_encoder_layers}),
                error.OnlyDenseLayers => self.setMessage(.warning, "Encoder layers must be plain sizes, e.g. \"128, 32\".", .{}),
                error.InvalidCodeSize => self.setMessage(.warning, "Code size must be from {d} to {d}.", .{
                    autoencoder.min_code_size,
                    autoencoder.max_code_size,
                }),
            }
            return;
        };
        const epochs = std.fmt.parseInt(u32, self.epochs_field.slice(), 10) catch 0;
        if (epochs < 1 or epochs > trainer_mod.max_epochs) {
            self.setMessage(.warning, "Epochs must be a whole number from 1 to {d}.", .{trainer_mod.max_epochs});
            return;
        }
        const learning_rate = std.fmt.parseFloat(f32, self.rate_field.slice()) catch 0.0;
        if (!(learning_rate > 0.0 and learning_rate <= 1.0)) {
            self.setMessage(.warning, "Learning rate must be greater than 0 and at most 1.", .{});
            return;
        }
        const schedule = self.schedule.schedule(@floatFromInt(epochs)) orelse {
            self.setMessage(.warning, "{s}", .{self.schedule.requirement()});
            return;
        };
        self.trainer.startTraining(.{
            .hidden = hidden,
            .epochs = epochs,
            .learning_rate = learning_rate,
            .schedule = schedule,
            .seed = self.seed_prng.random().int(u64),
        }) catch |err| {
            self.setMessage(.failure, "Could not start training: {s}", .{@errorName(err)});
            return;
        };
        ui.focus = null;
        self.setMessage(.info, "Training an autoencoder...", .{});
    }

    fn startLoading(self: *AutoencoderView) void {
        self.trainer.startLoading() catch |err| {
            self.setMessage(.failure, "Could not start loading: {s}", .{@errorName(err)});
            return;
        };
        self.setMessage(.info, "Loading the saved autoencoder...", .{});
    }

    /// Makes `new_net` the autoencoder on display. Takes ownership.
    fn adopt(self: *AutoencoderView, new_net: Network) void {
        var owned = new_net;
        const code_layer = autoencoder.codeLayer(&owned) orelse {
            owned.deinit();
            return;
        };
        if (self.net) |*old| old.deinit();
        self.net = owned;
        self.code_layer = code_layer;
        self.code_size = owned.layers[code_layer].outputs;
        self.refreshImages();
    }

    /// Called once when background work ends.
    fn finished(self: *AutoencoderView, status: trainer_mod.Status) void {
        const kind = self.trainer.kind;
        const at_startup = self.at_startup;
        self.at_startup = false;

        switch (status) {
            .succeeded => {
                const new_net = self.trainer.takeNetwork() orelse return;
                if (autoencoder.codeLayer(&new_net) == null) {
                    var rejected = new_net;
                    rejected.deinit();
                    self.setMessage(.failure, "The saved model is not an autoencoder.", .{});
                    return;
                }
                self.adopt(new_net);
                self.test_loss = self.trainer.test_loss;
                switch (kind) {
                    .train => {
                        const epochs = self.trainer.epochs;
                        self.describe("trained for {d} epoch{s}", .{ epochs, if (epochs == 1) "" else "s" });
                        self.setMessage(.success, "Training finished. Saved to {s}.", .{model_file});
                    },
                    .load => {
                        self.describe("loaded from {s}", .{model_file});
                        self.setMessage(.success, "Autoencoder loaded.", .{});
                    },
                }
            },
            .cancelled => {
                // Keep what was learned so far; it is just not saved.
                if (kind == .train) {
                    if (self.trainer.takeNetwork()) |partial| {
                        self.adopt(partial);
                        self.test_loss = null;
                        self.describe("stopped early, not saved", .{});
                    }
                }
                self.setMessage(.info, "Cancelled.", .{});
            },
            .failed => {
                const err = self.trainer.err orelse error.Unknown;
                if (kind == .load and err == error.FileNotFound) {
                    if (at_startup) {
                        self.setMessage(.info, "No saved autoencoder yet. Train one to get started.", .{});
                    } else {
                        self.setMessage(.warning, "No saved autoencoder found. Train one first.", .{});
                    }
                } else if (kind == .load) {
                    self.setMessage(.failure, "Could not load the saved autoencoder: {s}", .{@errorName(err)});
                } else {
                    self.setMessage(.failure, "Training failed: {s}", .{@errorName(err)});
                }
            },
            .idle, .running => {},
        }
    }

    /// Recomputes everything shown from `net`: the map, the rebuilt sample
    /// digits and the generated image.
    fn refreshImages(self: *AutoencoderView) void {
        const net = &(self.net orelse return);
        const images = self.trainer.data.test_images;
        var input: [image_size]f32 = undefined;

        // The rebuilt sample digits.
        var pixels: [digit_count * image_size]u32 = undefined;
        for (0..digit_count) |digit| {
            nn.normalize(images.get(self.sample_index[digit]), &input);
            net.forward(&input, 0.0, .Inference);
            for (net.output(), 0..) |value, i| {
                pixels[(i / side) * digit_count * side + digit * side + i % side] = grayFromUnit(value);
            }
        }
        _ = c.SDL_UpdateTexture(self.rebuilt_texture, null, &pixels, digit_count * side * @sizeOf(u32));

        // The map: where the encoder puts each test digit.
        self.have_map = self.code_size == 2;
        if (self.have_map) {
            const count = @min(map_points, images.count);
            for (0..count) |i| {
                nn.normalize(images.get(i), &input);
                const code = autoencoder.encode(net, self.code_layer, &input);
                self.map_codes[i] = .{ code[0], code[1] };
            }
            if (self.have_generated) self.generate(self.generated_code);
        } else {
            // Without a map there is nothing to point at.
            const blank: [image_size]u32 = @splat(0xFF000000);
            _ = c.SDL_UpdateTexture(self.generated_texture, null, &blank, side * @sizeOf(u32));
            self.have_generated = false;
        }
    }

    /// Decodes a point of the map into an image.
    fn generate(self: *AutoencoderView, code: [2]f32) void {
        const net = &(self.net orelse return);
        if (self.code_size != 2) return;
        const image = autoencoder.decode(net, self.code_layer, &code);
        var pixels: [image_size]u32 = undefined;
        for (image, &pixels) |value, *pixel| pixel.* = grayFromUnit(value);
        _ = c.SDL_UpdateTexture(self.generated_texture, null, &pixels, side * @sizeOf(u32));
        self.generated_code = code;
        self.have_generated = true;
    }

    /// While training, shows the latest copy of the network handed over by
    /// the training thread.
    fn followTraining(self: *AutoencoderView) void {
        if (!self.trainer.isTraining()) return;
        const now = c.SDL_GetTicks();
        if (self.net != null and now - self.last_refresh_ms < live_refresh_ms) return;
        const snapshot = self.trainer.snapshot.peek() orelse return;
        defer self.trainer.snapshot.release();

        // Keep a copy of our own, so that it can be used at any time.
        const matches = if (self.net) |*net| net.sameArchitecture(snapshot) else false;
        if (matches) {
            self.net.?.copyParametersFrom(snapshot);
            self.refreshImages();
        } else {
            const copy = snapshot.clone(self.allocator) catch return;
            self.adopt(copy);
        }
        self.test_loss = null;
        self.describe("training...", .{});
        self.last_refresh_ms = now;
    }

    /// Called every frame, whether or not the tab is visible.
    pub fn update(self: *AutoencoderView) void {
        if (self.trainer.poll()) |status| self.finished(status);
    }

    // ---- drawing ----

    pub fn draw(self: *AutoencoderView, ui: *Ui) void {
        self.followTraining();
        self.drawSettingsCard(ui);
        self.drawCodeCard(ui);
    }

    fn drawSettingsCard(self: *AutoencoderView, ui: *Ui) void {
        const running = self.trainer.isRunning();
        var buffer: [96]u8 = undefined;

        ui.panel(left_card, theme.panel, theme.border);
        ui.headingWithHelp(left_x, 70, "Autoencoder", &help.autoencoder);
        const description = if (self.net != null) self.description[0..self.description_len] else "No autoencoder yet";
        ui.text(left_x, 104, description, .small, theme.text_dim);

        // Settings.
        const label_color = if (running) theme.text_disabled else theme.text;
        ui.text(left_x, encoder_y + label_offset, "Encoder layers", .body, label_color);
        ui.textField(id(.encoder), encoder_field_rect, &self.encoder_field, .list, !running);
        ui.text(left_x, code_y + label_offset, "Code size", .body, label_color);
        ui.textField(id(.code), code_field_rect, &self.code_field, .integer, !running);
        ui.labelWithHelp(left_x, activation_y + label_offset, "Activation", .body, label_color, &help.activation);
        if (ui.button(id(.activation), activation_rect, self.activation.label(), .secondary, !running)) {
            self.activation = self.activation.next();
        }
        ui.text(left_x, epochs_y + label_offset, "Epochs", .body, label_color);
        ui.textField(id(.epochs), epochs_field_rect, &self.epochs_field, .integer, !running);
        ui.text(left_x, rate_y + label_offset, "Learning rate", .body, label_color);
        ui.textField(id(.rate), rate_field_rect, &self.rate_field, .decimal, !running);
        ui.labelWithHelp(left_x, schedule_y + label_offset, "Rate schedule", .body, label_color, &help.schedule);
        self.schedule.draw(ui, id(.schedule), id(.schedule_number), field_x, schedule_y, !running);

        // Actions, or progress while something is running.
        if (running) {
            const phase = self.trainer.phase.load(.acquire);
            const fraction: f32 = if (phase == .training) self.trainer.trainingProgress() else 1.0;
            ui.progressBar(progress_rect, fraction, theme.accent_pressed);
            const label = switch (phase) {
                .loading => "Loading...",
                .training => std.fmt.bufPrint(&buffer, "Epoch {d} of {d}   {d}%", .{
                    self.trainer.epoch.load(.acquire) + 1,
                    self.trainer.epochs,
                    @as(u32, @intFromFloat(fraction * 100.0)),
                }) catch "",
                .evaluating => "Testing...",
                .saving => "Saving...",
            };
            ui.textCentered(progress_rect, label, .body, theme.text);
            if (ui.button(id(.cancel), cancel_button_rect, "Cancel", .danger, true)) {
                self.trainer.requestCancel();
            }
        } else {
            if (ui.button(id(.train), train_button_rect, "Train autoencoder", .primary, true)) self.startTraining(ui);
            if (ui.button(id(.load), load_button_rect, "Load saved", .secondary, true)) self.startLoading();
        }

        ui.labelWithHelp(left_x, 428, "Training loss per pixel", .small, theme.text_dim, &help.loss);
        loss_chart.draw(ui, chart_rect, self.trainer);

        ui.text(left_x, 564, "Test loss per pixel", .small, theme.text_dim);
        if (self.test_loss) |loss| {
            ui.text(left_x, 582, std.fmt.bufPrint(&buffer, "{d:.4}", .{loss}) catch "", .heading, theme.text);
        } else {
            ui.text(left_x, 582, "--", .heading, theme.text_disabled);
        }

        const message_color = switch (self.message_kind) {
            .info => theme.text_dim,
            .success => theme.success,
            .warning => theme.warning,
            .failure => theme.danger_hover,
        };
        ui.text(left_x, 646, self.message[0..self.message_len], .small, message_color);
    }

    fn drawCodeCard(self: *AutoencoderView, ui: *Ui) void {
        var buffer: [64]u8 = undefined;

        ui.panel(right_card, theme.panel, theme.border);
        ui.headingWithHelp(right_x, 70, "Code space", &help.code_space);

        // The map.
        ui.panel(map_rect, theme.field, theme.border);
        const half_w: f32 = @floatFromInt(@divTrunc(map_rect.w, 2));
        const half_h: f32 = @floatFromInt(@divTrunc(map_rect.h, 2));
        if (self.net == null) {
            ui.textCentered(map_rect, "Train an autoencoder to see its map", .small, theme.text_disabled);
        } else if (!self.have_map) {
            ui.textCentered(map_rect, "The map needs a code size of 2", .small, theme.text_disabled);
        } else {
            const labels = self.trainer.data.test_labels;
            const count = @min(map_points, labels.len);
            for (self.map_codes[0..count], labels[0..count]) |code, label| {
                const px = map_rect.x + @as(i32, @intFromFloat((code[0] + 1.0) * half_w));
                const py = map_rect.y + @as(i32, @intFromFloat((1.0 - code[1]) * half_h));
                ui.fillRect(.{ .x = px - 1, .y = py - 1, .w = 3, .h = 3 }, digit_colors[@min(label, digit_count - 1)]);
            }

            // Decode the position under the pointer.
            const inner = map_rect.inset(1);
            if (inner.contains(ui.mouse_x, ui.mouse_y)) {
                const code = [2]f32{
                    @as(f32, @floatFromInt(ui.mouse_x - map_rect.x)) / half_w - 1.0,
                    1.0 - @as(f32, @floatFromInt(ui.mouse_y - map_rect.y)) / half_h,
                };
                if (!self.have_generated or code[0] != self.generated_code[0] or code[1] != self.generated_code[1]) {
                    self.generate(code);
                }
            }
            if (self.have_generated) {
                const px = map_rect.x + @as(i32, @intFromFloat((self.generated_code[0] + 1.0) * half_w));
                const py = map_rect.y + @as(i32, @intFromFloat((1.0 - self.generated_code[1]) * half_h));
                ui.strokeRect(.{ .x = px - 4, .y = py - 4, .w = 9, .h = 9 }, theme.text);
            }
        }

        // Which color is which digit.
        for (0..digit_count) |digit| {
            const y = map_rect.y + 34 * @as(i32, @intCast(digit));
            ui.fillRect(.{ .x = right_x + 356, .y = y + 3, .w = 12, .h = 12 }, digit_colors[digit]);
            ui.text(right_x + 376, y, std.fmt.bufPrint(&buffer, "{d}", .{digit}) catch "", .small, theme.text_dim);
        }

        // The image decoded from the pointer.
        ui.text(right_x, 458, "Generated", .small, theme.text_dim);
        var generated_dst: c.SDL_Rect = .{ .x = generated_rect.x, .y = generated_rect.y, .w = generated_rect.w, .h = generated_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.generated_texture, null, &generated_dst);
        ui.strokeRect(generated_rect.inset(-1), theme.border);

        // Sample digits and what the autoencoder rebuilds from their codes.
        ui.text(strip_x, 458, "Test digits", .small, theme.text_dim);
        ui.text(strip_x, 514, "Rebuilt from their codes", .small, theme.text_dim);
        for (0..digit_count) |digit| {
            const column: i32 = @intCast(digit);
            var src: c.SDL_Rect = .{ .x = column * side, .y = 0, .w = side, .h = side };
            var original_dst: c.SDL_Rect = .{ .x = strip_x + column * strip_step, .y = originals_y, .w = strip_tile, .h = strip_tile };
            _ = c.SDL_RenderCopy(self.renderer, self.originals_texture, &src, &original_dst);
            var rebuilt_dst: c.SDL_Rect = .{ .x = strip_x + column * strip_step, .y = rebuilt_y, .w = strip_tile, .h = strip_tile };
            _ = c.SDL_RenderCopy(self.renderer, self.rebuilt_texture, &src, &rebuilt_dst);
        }
    }
};
