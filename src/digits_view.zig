//! The "Digits" tab: train or load an MNIST model on the left, draw a digit
//! and see the prediction on the right.
const std = @import("std");
const Io = std.Io;
const c = @import("sdl");
const nn = @import("nn.zig");
const Network = nn.Network;
const preprocess = @import("preprocess.zig");
const canvas_mod = @import("canvas.zig");
const Canvas = canvas_mod.Canvas;
const trainer_mod = @import("trainer.zig");
const Trainer = trainer_mod.Trainer;
const ui_mod = @import("ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

/// Where trained models are saved, in the binary format of `nn.zig`.
pub const model_file = "mnist.model";
/// The text model of earlier versions, imported if `model_file` does not exist.
pub const legacy_model_file = "mnist_model.bin";

const default_hidden = "32, 64";
const default_epochs = "5";
const default_learning_rate = "0.0016";
const max_layer_size = 1024;

// ---- layout ----

const left_card: Rect = .{ .x = 20, .y = 56, .w = 440, .h = 624 };
const right_card: Rect = .{ .x = 480, .y = 56, .w = 440, .h = 624 };
const left_x = left_card.x + 20;
const left_w = left_card.w - 40;
const right_x = right_card.x + 20;
const field_x = left_x + 150;

const hidden_field_rect: Rect = .{ .x = field_x, .y = 132, .w = 250, .h = 34 };
const activation_rect: Rect = .{ .x = field_x, .y = 176, .w = 160, .h = 34 };
const epochs_field_rect: Rect = .{ .x = field_x, .y = 220, .w = 80, .h = 34 };
const epochs_minus_rect: Rect = .{ .x = field_x + 88, .y = 220, .w = 34, .h = 34 };
const epochs_plus_rect: Rect = .{ .x = field_x + 126, .y = 220, .w = 34, .h = 34 };
const rate_field_rect: Rect = .{ .x = field_x, .y = 264, .w = 160, .h = 34 };
const train_button_rect: Rect = .{ .x = left_x, .y = 314, .w = 194, .h = 42 };
const load_button_rect: Rect = .{ .x = left_x + 206, .y = 314, .w = 194, .h = 42 };
const progress_rect: Rect = .{ .x = left_x, .y = 314, .w = 290, .h = 42 };
const cancel_button_rect: Rect = .{ .x = left_x + 300, .y = 314, .w = 100, .h = 42 };
const chart_rect: Rect = .{ .x = left_x, .y = 394, .w = left_w, .h = 130 };

const canvas_rect: Rect = .{ .x = right_x, .y = 112, .w = canvas_mod.size, .h = canvas_mod.size };
const preview_rect: Rect = .{ .x = right_x + 300, .y = 136, .w = 84, .h = 84 };
const clear_button_rect: Rect = .{ .x = right_x + 300, .y = 112 + canvas_mod.size - 42, .w = 100, .h = 42 };
const bars_top = 442;
const bar_row_height = 20;
/// Smallest loss the chart can show; keeps the logarithm finite.
const min_plotted_loss: f32 = 1e-4;

/// Widget identifiers.
const Id = enum(u32) { hidden = 1, activation, epochs, epochs_minus, epochs_plus, rate, train, load, cancel, clear };

fn id(widget: Id) u32 {
    return @backingInt(widget);
}

const MessageKind = enum { info, success, warning, failure };

pub const DigitsView = struct {
    allocator: std.mem.Allocator,
    renderer: *c.SDL_Renderer,
    canvas_texture: *c.SDL_Texture,
    preview_texture: *c.SDL_Texture,

    canvas: *Canvas,
    drawing: bool = false,
    last_x: i32 = 0,
    last_y: i32 = 0,

    /// The model used for predictions.
    net: ?Network = null,
    /// Changes whenever `net` is replaced or background work ends.
    generation: u32 = 0,
    accuracy: ?f64 = null,
    model_description: [128]u8 = undefined,
    model_description_len: usize = 0,

    trainer: *Trainer,
    seed_prng: std.Random.DefaultPrng,
    /// The saved model is loaded at startup without complaining if it is missing.
    startup_load: bool = true,

    hidden_field: ui_mod.TextField = .init(default_hidden),
    activation: nn.Activation = .relu,
    epochs_field: ui_mod.TextField = .init(default_epochs),
    rate_field: ui_mod.TextField = .init(default_learning_rate),

    /// What the network sees: the canvas downscaled to 28x28 and centered.
    preview: [canvas_mod.image_size]u8 = @splat(0),
    canvas_blank: bool = true,
    have_prediction: bool = false,
    probabilities: [trainer_mod.output_size]f32 = @splat(0),
    predicted: usize = 0,

    message: [160]u8 = undefined,
    message_len: usize = 0,
    message_kind: MessageKind = .info,

    pub fn init(
        allocator: std.mem.Allocator,
        io: Io,
        renderer: *c.SDL_Renderer,
        data: trainer_mod.Dataset,
        seed: u64,
    ) !DigitsView {
        const canvas_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            canvas_mod.size,
            canvas_mod.size,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(canvas_texture);

        const preview_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            canvas_mod.image_side,
            canvas_mod.image_side,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(preview_texture);

        const canvas = try allocator.create(Canvas);
        errdefer allocator.destroy(canvas);
        canvas.init();

        const trainer = try allocator.create(Trainer);
        errdefer allocator.destroy(trainer);
        trainer.init(allocator, io, Io.Dir.cwd(), model_file, legacy_model_file, data);

        var view: DigitsView = .{
            .allocator = allocator,
            .renderer = renderer,
            .canvas_texture = canvas_texture,
            .preview_texture = preview_texture,
            .canvas = canvas,
            .trainer = trainer,
            .seed_prng = std.Random.DefaultPrng.init(seed),
        };
        // Use the saved model straight away if there is one.
        view.startLoading(false);
        return view;
    }

    pub fn deinit(self: *DigitsView) void {
        self.trainer.deinit();
        self.allocator.destroy(self.trainer);
        if (self.net) |*net| net.deinit();
        self.allocator.destroy(self.canvas);
        c.SDL_DestroyTexture(self.preview_texture);
        c.SDL_DestroyTexture(self.canvas_texture);
    }

    pub fn isBusy(self: *const DigitsView) bool {
        return self.trainer.isRunning();
    }

    fn setMessage(self: *DigitsView, kind: MessageKind, comptime format: []const u8, args: anytype) void {
        const text = std.fmt.bufPrint(&self.message, format, args) catch self.message[0..0];
        self.message_len = text.len;
        self.message_kind = kind;
    }

    /// Describes the current model, e.g. "784-32-64-10, ReLU, trained for 5 epochs".
    fn describeModel(self: *DigitsView, comptime format: []const u8, args: anytype) void {
        const net = &(self.net orelse return);
        var writer: Io.Writer = .fixed(&self.model_description);
        var arch_buffer: [64]u8 = undefined;
        writer.print("{s}", .{net.describe(&arch_buffer)}) catch {};
        if (net.firstActivation()) |activation| writer.print(", {s}", .{activation.label()}) catch {};
        writer.print(", " ++ format, args) catch {};
        self.model_description_len = writer.buffered().len;
    }

    // ---- actions ----

    fn startTraining(self: *DigitsView, ui: *Ui) void {
        var specs: [nn.max_hidden_layers]nn.LayerSpec = undefined;
        const hidden = nn.parseHiddenLayers(self.hidden_field.slice(), self.activation, max_layer_size, &specs) catch |err| {
            switch (err) {
                error.TooManyLayers => self.setMessage(.warning, "At most {d} hidden layers.", .{nn.max_hidden_layers}),
                error.InvalidLayerSize => self.setMessage(.warning, "Layer sizes must be from 1 to {d}, e.g. \"32, 64\".", .{max_layer_size}),
                error.InvalidLayer => self.setMessage(.warning, "Layers look like \"32, 64\" or \"c8, p, c16, p, 64\".", .{}),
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
        self.trainer.startTraining(.{
            .hidden = hidden,
            .epochs = epochs,
            .learning_rate = learning_rate,
            .seed = self.seed_prng.random().int(u64),
        }) catch |err| {
            switch (err) {
                error.InvalidArchitecture => self.setMessage(.warning, "Those layers do not fit: c and p must come before sizes.", .{}),
                else => self.setMessage(.failure, "Could not start training: {s}", .{@errorName(err)}),
            }
            return;
        };
        ui.focus = null;
        self.setMessage(.info, "Training a new model...", .{});
    }

    fn startLoading(self: *DigitsView, announce: bool) void {
        self.trainer.startLoading() catch |err| {
            self.setMessage(.failure, "Could not start loading: {s}", .{@errorName(err)});
            return;
        };
        if (announce) self.setMessage(.info, "Loading the saved model...", .{});
    }

    /// Called once when background work ends.
    fn finished(self: *DigitsView, status: trainer_mod.Status) void {
        const kind = self.trainer.kind;
        const quiet_if_missing = self.startup_load;
        self.startup_load = false;
        self.generation +%= 1;

        switch (status) {
            .succeeded => {
                const new_net = self.trainer.takeNetwork() orelse return;
                if (self.net) |*old| old.deinit();
                self.net = new_net;
                self.accuracy = self.trainer.accuracy;
                switch (kind) {
                    .train => {
                        const epochs = self.trainer.epochs;
                        self.describeModel("trained for {d} epoch{s}", .{ epochs, if (epochs == 1) "" else "s" });
                        self.setMessage(.success, "Training finished. Model saved to {s}.", .{model_file});
                    },
                    .load => if (self.trainer.loaded_legacy) {
                        self.describeModel("imported from {s}", .{legacy_model_file});
                        self.setMessage(.success, "Model imported from the old format.", .{});
                    } else {
                        self.describeModel("loaded from {s}", .{model_file});
                        self.setMessage(.success, "Model loaded.", .{});
                    },
                }
                self.updatePrediction();
            },
            .cancelled => {
                if (self.net != null) {
                    self.setMessage(.info, "Cancelled. The previous model is still in use.", .{});
                } else {
                    self.setMessage(.info, "Cancelled.", .{});
                }
            },
            .failed => {
                const err = self.trainer.err orelse error.Unknown;
                if (kind == .load and err == error.FileNotFound) {
                    if (quiet_if_missing) {
                        self.setMessage(.info, "No saved model yet. Train a new model to get started.", .{});
                    } else {
                        self.setMessage(.warning, "No saved model found. Train a new model first.", .{});
                    }
                } else if (kind == .load) {
                    self.setMessage(.failure, "Could not load the saved model: {s}", .{@errorName(err)});
                } else {
                    self.setMessage(.failure, "Training failed: {s}", .{@errorName(err)});
                }
            },
            .idle, .running => {},
        }
    }

    fn stepEpochs(self: *DigitsView, delta: i32) void {
        const current = std.fmt.parseInt(i32, self.epochs_field.slice(), 10) catch 0;
        const next = std.math.clamp(current + delta, 1, trainer_mod.max_epochs);
        var buffer: [8]u8 = undefined;
        self.epochs_field.set(std.fmt.bufPrint(&buffer, "{d}", .{next}) catch "1");
    }

    /// Recomputes the network input and the prediction from the canvas.
    fn updatePrediction(self: *DigitsView) void {
        self.canvas.downscale(&self.preview);
        // MNIST digits are centered by their center of mass.
        preprocess.centerByMass(&self.preview);
        self.canvas_blank = self.canvas.isBlank();

        self.have_prediction = false;
        if (self.net) |*net| {
            if (!self.canvas_blank) {
                var input: [trainer_mod.input_size]f32 = undefined;
                nn.normalize(&self.preview, &input);
                net.forward(&input, 0.0, .Inference);
                @memcpy(&self.probabilities, net.output());
                self.predicted = net.predict();
                self.have_prediction = true;
            }
        }

        var pixels: [canvas_mod.image_size]u32 = undefined;
        for (self.preview, &pixels) |value, *pixel| {
            const v: u32 = value;
            pixel.* = 0xFF000000 | (v << 16) | (v << 8) | v;
        }
        _ = c.SDL_UpdateTexture(self.preview_texture, null, &pixels, canvas_mod.image_side * @sizeOf(u32));
    }

    // ---- events ----

    /// Only called while the tab is visible.
    pub fn handleEvent(self: *DigitsView, event: *const c.SDL_Event, ui: *const Ui) void {
        switch (event.type) {
            c.SDL_KEYDOWN => if (!ui.hasFocus() and event.key.keysym.sym == c.SDLK_c) self.canvas.clear(),
            c.SDL_MOUSEBUTTONDOWN => if (event.button.button == c.SDL_BUTTON_LEFT and
                canvas_rect.contains(event.button.x, event.button.y))
            {
                self.drawing = true;
                self.last_x = event.button.x - canvas_rect.x;
                self.last_y = event.button.y - canvas_rect.y;
                self.canvas.stamp(self.last_x, self.last_y);
            },
            c.SDL_MOUSEBUTTONUP => if (event.button.button == c.SDL_BUTTON_LEFT) {
                self.drawing = false;
            },
            c.SDL_MOUSEMOTION => if (self.drawing) {
                const x = event.motion.x - canvas_rect.x;
                const y = event.motion.y - canvas_rect.y;
                self.canvas.stroke(self.last_x, self.last_y, x, y);
                self.last_x = x;
                self.last_y = y;
            },
            else => {},
        }
    }

    /// Called every frame, whether or not the tab is visible.
    pub fn update(self: *DigitsView) void {
        if (self.trainer.poll()) |status| self.finished(status);

        if (self.canvas.dirty) {
            self.canvas.dirty = false;
            _ = c.SDL_UpdateTexture(self.canvas_texture, null, &self.canvas.pixels, canvas_mod.size * @sizeOf(u32));
            self.updatePrediction();
        }
    }

    // ---- drawing ----

    pub fn draw(self: *DigitsView, ui: *Ui) void {
        self.drawModelCard(ui);
        self.drawDigitCard(ui);
    }

    fn drawModelCard(self: *DigitsView, ui: *Ui) void {
        const running = self.trainer.isRunning();
        var buffer: [96]u8 = undefined;

        ui.panel(left_card, theme.panel, theme.border);
        ui.text(left_x, 70, "Model", .heading, theme.text);
        const description = if (self.net != null) self.model_description[0..self.model_description_len] else "No model loaded";
        ui.text(left_x, 104, description, .small, theme.text_dim);

        // Settings.
        const label_color = if (running) theme.text_disabled else theme.text;
        ui.text(left_x, 140, "Hidden layers", .body, label_color);
        ui.textField(id(.hidden), hidden_field_rect, &self.hidden_field, .list, !running);
        ui.text(left_x, 184, "Activation", .body, label_color);
        if (ui.button(id(.activation), activation_rect, self.activation.label(), .secondary, !running)) {
            self.activation = self.activation.next();
        }
        ui.text(left_x, 228, "Epochs", .body, label_color);
        ui.textField(id(.epochs), epochs_field_rect, &self.epochs_field, .integer, !running);
        if (ui.button(id(.epochs_minus), epochs_minus_rect, "-", .secondary, !running)) self.stepEpochs(-1);
        if (ui.button(id(.epochs_plus), epochs_plus_rect, "+", .secondary, !running)) self.stepEpochs(1);
        ui.text(left_x, 272, "Learning rate", .body, label_color);
        ui.textField(id(.rate), rate_field_rect, &self.rate_field, .decimal, !running);

        // Actions, or progress while something is running.
        if (running) {
            const phase = self.trainer.phase.load(.acquire);
            const fraction: f32 = if (phase == .training) self.trainer.trainingProgress() else 1.0;
            ui.progressBar(progress_rect, fraction, theme.accent_pressed);
            const label = switch (phase) {
                .loading => "Loading model...",
                .training => std.fmt.bufPrint(&buffer, "Epoch {d} of {d}   {d}%", .{
                    self.trainer.epoch.load(.acquire) + 1,
                    self.trainer.epochs,
                    @as(u32, @intFromFloat(fraction * 100.0)),
                }) catch "",
                .evaluating => "Testing accuracy...",
                .saving => "Saving model...",
            };
            ui.textCentered(progress_rect, label, .body, theme.text);
            if (ui.button(id(.cancel), cancel_button_rect, "Cancel", .danger, true)) {
                self.trainer.requestCancel();
            }
        } else {
            if (ui.button(id(.train), train_button_rect, "Train new model", .primary, true)) self.startTraining(ui);
            if (ui.button(id(.load), load_button_rect, "Load saved model", .secondary, true)) self.startLoading(true);
        }

        self.drawLossChart(ui);

        // Accuracy.
        ui.text(left_x, 540, "Test accuracy", .small, theme.text_dim);
        if (self.accuracy) |accuracy| {
            const value = std.fmt.bufPrint(&buffer, "{d:.2}%", .{accuracy}) catch "";
            ui.text(left_x, 558, value, .display, theme.text);
            const value_width = ui.textWidth(value, .display);
            const count = std.fmt.bufPrint(&buffer, "on {d} test images", .{self.trainer.data.test_images.count}) catch "";
            ui.text(left_x + value_width + 14, 579, count, .small, theme.text_dim);
        } else {
            ui.text(left_x, 558, "--", .display, theme.text_disabled);
        }

        // Message line.
        const message_color = switch (self.message_kind) {
            .info => theme.text_dim,
            .success => theme.success,
            .warning => theme.warning,
            .failure => theme.danger_hover,
        };
        ui.text(left_x, 646, self.message[0..self.message_len], .small, message_color);
    }

    fn drawLossChart(self: *DigitsView, ui: *Ui) void {
        var buffer: [48]u8 = undefined;

        ui.text(left_x, 372, "Training loss", .small, theme.text_dim);
        ui.panel(chart_rect, theme.field, theme.border);

        const count = self.trainer.loss_count.load(.acquire);
        if (count == 0) {
            ui.textCentered(chart_rect, "The loss curve appears here during training", .small, theme.text_disabled);
            return;
        }

        const plot = chart_rect.inset(10);

        // The loss drops steeply at first and then slowly, so it is plotted
        // on a logarithmic scale to keep the later progress visible.
        var max_loss: f32 = 0.0;
        var min_loss: f32 = std.math.floatMax(f32);
        for (self.trainer.loss_points[0..count]) |*point| {
            const value = @max(point.load(.acquire), min_plotted_loss);
            max_loss = @max(max_loss, value);
            min_loss = @min(min_loss, value);
        }
        const log_top = @log(max_loss * 1.1);
        const log_bottom = @min(@log(min_loss * 0.8), log_top - 1.0);

        // Faint vertical lines at the epoch boundaries.
        const epochs = self.trainer.epochs;
        if (epochs > 1 and epochs <= 20) {
            for (1..epochs) |epoch| {
                const x = plot.x + @divTrunc(plot.w * @as(i32, @intCast(epoch)), @as(i32, @intCast(epochs)));
                ui.line(x, plot.y, x, plot.y + plot.h, theme.control);
            }
        }

        // The x axis spans the whole run, so the curve grows from left to right.
        const expected = @max(self.trainer.expectedLossPoints(), 2);
        const x_step = @as(f32, @floatFromInt(plot.w)) / @as(f32, @floatFromInt(expected - 1));
        var previous_x: i32 = 0;
        var previous_y: i32 = 0;
        for (self.trainer.loss_points[0..count], 0..) |*point, i| {
            const value = @max(point.load(.acquire), min_plotted_loss);
            const height = (@log(value) - log_bottom) / (log_top - log_bottom);
            const x = plot.x + @as(i32, @intFromFloat(x_step * @as(f32, @floatFromInt(i))));
            const y = plot.y + plot.h - @as(i32, @intFromFloat(height * @as(f32, @floatFromInt(plot.h))));
            if (i > 0) {
                ui.line(previous_x, previous_y, x, y, theme.accent);
                ui.line(previous_x, previous_y + 1, x, y + 1, theme.accent);
            }
            previous_x = x;
            previous_y = y;
        }

        const latest = self.trainer.loss_points[count - 1].load(.acquire);
        const latest_text = std.fmt.bufPrint(&buffer, "latest {d:.4}", .{latest}) catch "";
        ui.textRight(chart_rect.x + chart_rect.w - 10, chart_rect.y + 8, latest_text, .small, theme.text);
        ui.textRight(chart_rect.x + chart_rect.w - 10, chart_rect.y + 26, "log scale", .small, theme.text_dim);
    }

    fn drawDigitCard(self: *DigitsView, ui: *Ui) void {
        var buffer: [48]u8 = undefined;

        ui.panel(right_card, theme.panel, theme.border);
        ui.text(right_x, 70, "Draw a digit", .heading, theme.text);

        // Canvas.
        var canvas_dst: c.SDL_Rect = .{ .x = canvas_rect.x, .y = canvas_rect.y, .w = canvas_rect.w, .h = canvas_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.canvas_texture, null, &canvas_dst);
        ui.strokeRect(canvas_rect.inset(-1), theme.border);
        if (self.canvas_blank) {
            ui.textCentered(canvas_rect, "Draw here with the mouse", .small, theme.text_disabled);
        }

        // What the network sees.
        ui.text(preview_rect.x, 112, "Network input", .small, theme.text_dim);
        var preview_dst: c.SDL_Rect = .{ .x = preview_rect.x, .y = preview_rect.y, .w = preview_rect.w, .h = preview_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.preview_texture, null, &preview_dst);
        ui.strokeRect(preview_rect.inset(-1), theme.border);
        ui.text(preview_rect.x, preview_rect.y + preview_rect.h + 8, "28 x 28, centered", .small, theme.text_disabled);

        if (ui.button(id(.clear), clear_button_rect, "Clear", .secondary, !self.canvas_blank)) self.canvas.clear();

        // Prediction.
        ui.text(right_x, 412, "Prediction", .small, theme.text_dim);
        if (self.net == null) {
            ui.textRight(right_x + 400, 412, "Train or load a model first", .small, theme.text_disabled);
        } else if (!self.have_prediction) {
            ui.textRight(right_x + 400, 412, "Draw a digit to see a prediction", .small, theme.text_disabled);
        } else {
            const summary = std.fmt.bufPrint(&buffer, "{d}  ({d:.1}%)", .{
                self.predicted,
                100.0 * self.probabilities[self.predicted],
            }) catch "";
            ui.textRight(right_x + 400, 408, summary, .body, theme.text);
        }

        for (0..trainer_mod.output_size) |digit| {
            const y = bars_top + bar_row_height * @as(i32, @intCast(digit));
            const is_top = self.have_prediction and digit == self.predicted;
            const probability: f32 = if (self.have_prediction) self.probabilities[digit] else 0.0;

            const digit_text = std.fmt.bufPrint(&buffer, "{d}", .{digit}) catch "";
            ui.text(right_x, y, digit_text, .small, if (is_top) theme.text else theme.text_dim);
            ui.progressBar(
                .{ .x = right_x + 22, .y = y + 3, .w = 318, .h = 12 },
                probability,
                if (is_top) theme.accent else theme.text_disabled,
            );
            if (self.have_prediction) {
                const percent = std.fmt.bufPrint(&buffer, "{d:.1}%", .{100.0 * probability}) catch "";
                ui.textRight(right_x + 400, y, percent, .small, if (is_top) theme.text else theme.text_dim);
            }
        }
    }
};
