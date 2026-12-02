//! The "Digits" tab: train or load an MNIST model on the left, draw a digit
//! and see the prediction on the right.
const std = @import("std");
const Io = std.Io;
const c = @import("sdl");
const nn = @import("nn");
const Network = nn.Network;
const drawing_mod = @import("../drawing.zig");
const Drawing = drawing_mod.Drawing;
const trainer_mod = @import("../trainer.zig");
const loss_chart = @import("loss_chart.zig");
const schedule_control = @import("schedule_control.zig");
const session_mod = @import("../model_session.zig");
const ModelSession = session_mod.ModelSession;
const help = @import("../help.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

// The settings the tab starts with: chosen by trying many on this data, for
// a good model from a short wait. They gave 98.6% on the test images after
// 7.5 seconds of training on a 2.1 GHz Xeon; the next step up in accuracy,
// 98.8% with "c8k5, p, 64", took twice as long.
const default_hidden = "c4k5, p, 64";
const default_epochs = "3";
const default_learning_rate = "0.02";
const max_layer_size = 1024;
/// The numbers of the schedules are per epoch. The cosine wave spans the run.
const schedule_defaults: schedule_control.Defaults = .{
    .kind = .cosine,
    .exponential = "0.9",
    .inverse_time = "0.5",
    .cosine_period = null,
    .plateau = "0.5",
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
const hidden_y = 132;
const activation_y = hidden_y + row_step;
const epochs_y = activation_y + row_step;
const rate_y = epochs_y + row_step;
const schedule_y = rate_y + row_step;
/// A label sits this far below the top of its row.
const label_offset = 8;

const hidden_field_rect: Rect = .{ .x = field_x, .y = hidden_y, .w = 250, .h = 34 };
const activation_rect: Rect = .{ .x = field_x, .y = activation_y, .w = 160, .h = 34 };
const epochs_field_rect: Rect = .{ .x = field_x, .y = epochs_y, .w = 80, .h = 34 };
const epochs_minus_rect: Rect = .{ .x = field_x + 88, .y = epochs_y, .w = 34, .h = 34 };
const epochs_plus_rect: Rect = .{ .x = field_x + 126, .y = epochs_y, .w = 34, .h = 34 };
const rate_field_rect: Rect = .{ .x = field_x, .y = rate_y, .w = 160, .h = 34 };
const train_button_rect: Rect = .{ .x = left_x, .y = 338, .w = 194, .h = 42 };
const load_button_rect: Rect = .{ .x = left_x + 206, .y = 338, .w = 194, .h = 42 };
const progress_rect: Rect = .{ .x = left_x, .y = 338, .w = 290, .h = 42 };
const cancel_button_rect: Rect = .{ .x = left_x + 300, .y = 338, .w = 100, .h = 42 };
const chart_rect: Rect = .{ .x = left_x, .y = 414, .w = left_w, .h = 110 };

const canvas_size = 280;
const canvas_rect: Rect = .{ .x = right_x, .y = 112, .w = canvas_size, .h = canvas_size };
const preview_rect: Rect = .{ .x = right_x + 300, .y = 136, .w = 84, .h = 84 };
const clear_button_rect: Rect = .{ .x = right_x + 300, .y = 112 + canvas_size - 42, .w = 100, .h = 42 };
const bars_top = 442;
const bar_row_height = 20;

/// Widget identifiers.
const Id = enum(u32) { hidden = 1, activation, epochs, epochs_minus, epochs_plus, rate, train, load, cancel, clear, schedule, schedule_number };

fn id(widget: Id) u32 {
    return @backingInt(widget);
}

const MessageKind = enum { info, success, warning, failure };

pub const DigitsView = struct {
    /// The digit being drawn, shared with other tabs.
    drawing: *Drawing,
    /// The version of the drawing the prediction was made for.
    predicted_version: ?u32 = null,

    /// The shared model: the network used for predictions and its trainer.
    session: *ModelSession,
    seed_prng: std.Random.DefaultPrng,

    hidden_field: ui_mod.TextField = .init(default_hidden),
    activation: nn.Activation = .relu,
    epochs_field: ui_mod.TextField = .init(default_epochs),
    rate_field: ui_mod.TextField = .init(default_learning_rate),
    schedule: schedule_control.ScheduleControl = .init(schedule_defaults),

    have_prediction: bool = false,
    probabilities: [trainer_mod.output_size]f32 = @splat(0),
    predicted: usize = 0,

    message: [160]u8 = undefined,
    message_len: usize = 0,
    message_kind: MessageKind = .info,

    pub fn init(drawing: *Drawing, session: *ModelSession, seed: u64) DigitsView {
        return .{
            .drawing = drawing,
            .session = session,
            .seed_prng = std.Random.DefaultPrng.init(seed),
        };
    }

    fn setMessage(self: *DigitsView, kind: MessageKind, comptime format: []const u8, args: anytype) void {
        const text = std.fmt.bufPrint(&self.message, format, args) catch self.message[0..0];
        self.message_len = text.len;
        self.message_kind = kind;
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
        const schedule = self.schedule.schedule(@floatFromInt(epochs)) orelse {
            self.setMessage(.warning, "{s}", .{self.schedule.requirement()});
            return;
        };
        self.session.trainer.startTraining(.{
            .hidden = hidden,
            .epochs = epochs,
            .learning_rate = learning_rate,
            .schedule = schedule,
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
        self.session.trainer.startLoading() catch |err| {
            self.setMessage(.failure, "Could not start loading: {s}", .{@errorName(err)});
            return;
        };
        if (announce) self.setMessage(.info, "Loading the saved model...", .{});
    }

    /// Called once when background training or loading ends.
    pub fn modelEvent(self: *DigitsView, event: session_mod.Event) void {
        switch (event.status) {
            .succeeded => {
                switch (event.kind) {
                    .train => self.setMessage(.success, "Training finished. Model saved to {s}.", .{session_mod.model_file}),
                    .load => if (event.loaded_legacy) {
                        self.setMessage(.success, "Model imported from the old format.", .{});
                    } else {
                        self.setMessage(.success, "Model loaded.", .{});
                    },
                }
                self.updatePrediction();
            },
            .cancelled => {
                if (self.session.net != null) {
                    self.setMessage(.info, "Cancelled. The previous model is still in use.", .{});
                } else {
                    self.setMessage(.info, "Cancelled.", .{});
                }
            },
            .failed => {
                const err = event.err orelse error.Unknown;
                if (event.kind == .load and err == error.FileNotFound) {
                    if (event.at_startup) {
                        self.setMessage(.info, "No saved model yet. Train a new model to get started.", .{});
                    } else {
                        self.setMessage(.warning, "No saved model found. Train a new model first.", .{});
                    }
                } else if (event.kind == .load) {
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

    /// Recomputes the prediction for the current drawing.
    fn updatePrediction(self: *DigitsView) void {
        self.predicted_version = self.drawing.version;
        self.have_prediction = false;
        if (self.session.net) |*net| {
            if (!self.drawing.blank) {
                net.forward(&self.drawing.input, 0.0, .Inference);
                @memcpy(&self.probabilities, net.output());
                self.predicted = net.predict();
                self.have_prediction = true;
            }
        }
    }

    // ---- events ----

    /// Only called while the tab is visible.
    pub fn handleEvent(self: *DigitsView, event: *const c.SDL_Event, ui: *const Ui) void {
        if (event.type == c.SDL_KEYDOWN and !ui.hasFocus() and event.key.keysym.sym == c.SDLK_c) self.drawing.clear();
        self.drawing.handleEvent(event, canvas_rect);
    }

    /// Called every frame, whether or not the tab is visible.
    pub fn update(self: *DigitsView) void {
        if (self.predicted_version != self.drawing.version) self.updatePrediction();
    }

    // ---- drawing ----

    pub fn draw(self: *DigitsView, ui: *Ui) void {
        self.drawModelCard(ui);
        self.drawDigitCard(ui);
    }

    fn drawModelCard(self: *DigitsView, ui: *Ui) void {
        const running = self.session.trainer.isRunning();
        var buffer: [96]u8 = undefined;

        ui.panel(left_card, theme.panel, theme.border);
        ui.headingWithHelp(left_x, 70, "Model", &help.model);
        ui.text(left_x, 104, self.session.description(), .small, theme.text_dim);

        // Settings.
        const label_color = if (running) theme.text_disabled else theme.text;
        ui.labelWithHelp(left_x, hidden_y + label_offset, "Hidden layers", .body, label_color, &help.hidden_layers);
        ui.textField(id(.hidden), hidden_field_rect, &self.hidden_field, .list, !running);
        ui.labelWithHelp(left_x, activation_y + label_offset, "Activation", .body, label_color, &help.activation);
        if (ui.button(id(.activation), activation_rect, self.activation.label(), .secondary, !running)) {
            self.activation = self.activation.next();
        }
        ui.text(left_x, epochs_y + label_offset, "Epochs", .body, label_color);
        ui.textField(id(.epochs), epochs_field_rect, &self.epochs_field, .integer, !running);
        if (ui.button(id(.epochs_minus), epochs_minus_rect, "-", .secondary, !running)) self.stepEpochs(-1);
        if (ui.button(id(.epochs_plus), epochs_plus_rect, "+", .secondary, !running)) self.stepEpochs(1);
        ui.text(left_x, rate_y + label_offset, "Learning rate", .body, label_color);
        ui.textField(id(.rate), rate_field_rect, &self.rate_field, .decimal, !running);
        ui.labelWithHelp(left_x, schedule_y + label_offset, "Rate schedule", .body, label_color, &help.schedule);
        self.schedule.draw(ui, id(.schedule), id(.schedule_number), field_x, schedule_y, !running);

        // Actions, or progress while something is running.
        if (running) {
            const phase = self.session.trainer.phase.load(.acquire);
            const fraction: f32 = if (phase == .training) self.session.trainer.trainingProgress() else 1.0;
            ui.progressBar(progress_rect, fraction, theme.accent_pressed);
            const label = switch (phase) {
                .loading => "Loading model...",
                .training => std.fmt.bufPrint(&buffer, "Epoch {d} of {d}   {d}%", .{
                    self.session.trainer.epoch.load(.acquire) + 1,
                    self.session.trainer.epochs,
                    @as(u32, @intFromFloat(fraction * 100.0)),
                }) catch "",
                .evaluating => "Testing accuracy...",
                .saving => "Saving model...",
            };
            ui.textCentered(progress_rect, label, .body, theme.text);
            if (ui.button(id(.cancel), cancel_button_rect, "Cancel", .danger, true)) {
                self.session.trainer.requestCancel();
            }
        } else {
            if (ui.button(id(.train), train_button_rect, "Train new model", .primary, true)) self.startTraining(ui);
            if (ui.button(id(.load), load_button_rect, "Load saved model", .secondary, true)) self.startLoading(true);
        }

        ui.labelWithHelp(left_x, 392, "Training loss", .small, theme.text_dim, &help.loss);
        loss_chart.draw(ui, chart_rect, self.session.trainer);

        // Accuracy.
        ui.text(left_x, 540, "Test accuracy", .small, theme.text_dim);
        if (self.session.accuracy) |accuracy| {
            const value = std.fmt.bufPrint(&buffer, "{d:.2}%", .{accuracy}) catch "";
            ui.text(left_x, 558, value, .display, theme.text);
            const value_width = ui.textWidth(value, .display);
            const count = std.fmt.bufPrint(&buffer, "on {d} test images", .{self.session.trainer.data.test_images.count}) catch "";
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

    fn drawDigitCard(self: *DigitsView, ui: *Ui) void {
        var buffer: [48]u8 = undefined;

        ui.panel(right_card, theme.panel, theme.border);
        ui.headingWithHelp(right_x, 70, "Draw a digit", &help.draw);

        self.drawing.drawCanvas(ui, canvas_rect);

        // What the network sees.
        ui.text(preview_rect.x, 112, "Network input", .small, theme.text_dim);
        self.drawing.drawPreview(ui, preview_rect);

        if (ui.button(id(.clear), clear_button_rect, "Clear", .secondary, !self.drawing.blank)) self.drawing.clear();

        // Prediction.
        ui.text(right_x, 412, "Prediction", .small, theme.text_dim);
        if (self.session.net == null) {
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
