const std = @import("std");
const Io = std.Io;
const c = @import("sdl");
const nn = @import("nn.zig");
const Network = nn.Network;
const mnist_loader = @import("mnist_loader.zig");
const preprocess = @import("preprocess.zig");
const canvas_mod = @import("canvas.zig");
const Canvas = canvas_mod.Canvas;
const trainer_mod = @import("trainer.zig");
const Trainer = trainer_mod.Trainer;
const ui_mod = @import("ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

const model_file = "mnist_model.bin";
const train_image_file = "raw/train-images-idx3-ubyte";
const train_label_file = "raw/train-labels-idx1-ubyte";
const test_image_file = "raw/t10k-images-idx3-ubyte";
const test_label_file = "raw/t10k-labels-idx1-ubyte";

const default_epochs = "5";
const default_learning_rate = "0.0016";

// ---- layout ----

const window_width = 940;
const window_height = 640;

const left_card: Rect = .{ .x = 20, .y = 20, .w = 440, .h = 600 };
const right_card: Rect = .{ .x = 480, .y = 20, .w = 440, .h = 600 };
const left_x = left_card.x + 20;
const left_w = left_card.w - 40;
const right_x = right_card.x + 20;

const epochs_field_rect: Rect = .{ .x = left_x + 150, .y = 104, .w = 80, .h = 34 };
const epochs_minus_rect: Rect = .{ .x = left_x + 238, .y = 104, .w = 34, .h = 34 };
const epochs_plus_rect: Rect = .{ .x = left_x + 276, .y = 104, .w = 34, .h = 34 };
const rate_field_rect: Rect = .{ .x = left_x + 150, .y = 150, .w = 160, .h = 34 };
const train_button_rect: Rect = .{ .x = left_x, .y = 204, .w = 194, .h = 42 };
const load_button_rect: Rect = .{ .x = left_x + 206, .y = 204, .w = 194, .h = 42 };
const progress_rect: Rect = .{ .x = left_x, .y = 204, .w = 290, .h = 42 };
const cancel_button_rect: Rect = .{ .x = left_x + 300, .y = 204, .w = 100, .h = 42 };
const chart_rect: Rect = .{ .x = left_x, .y = 296, .w = left_w, .h = 170 };

const canvas_rect: Rect = .{ .x = right_x, .y = 76, .w = canvas_mod.size, .h = canvas_mod.size };
const preview_rect: Rect = .{ .x = right_x + 300, .y = 100, .w = 84, .h = 84 };
const clear_button_rect: Rect = .{ .x = right_x + 300, .y = 76 + canvas_mod.size - 42, .w = 100, .h = 42 };
const bars_top = 406;
/// Smallest loss the chart can show; keeps the logarithm finite.
const min_plotted_loss: f32 = 1e-4;
const bar_row_height = 20;

/// Widget identifiers.
const Id = enum(u32) { epochs = 1, epochs_minus, epochs_plus, rate, train, load, cancel, clear };

fn id(widget: Id) u32 {
    return @backingInt(widget);
}

const MessageKind = enum { info, success, warning, failure };

const App = struct {
    io: Io,
    window: *c.SDL_Window,
    renderer: *c.SDL_Renderer,
    canvas_texture: *c.SDL_Texture,
    preview_texture: *c.SDL_Texture,
    ui: Ui,

    canvas: *Canvas,
    drawing: bool = false,
    last_x: i32 = 0,
    last_y: i32 = 0,

    /// The model used for predictions. Only meaningful if `have_model`.
    net: *Network,
    have_model: bool = false,
    accuracy: ?f64 = null,
    model_description: [96]u8 = undefined,
    model_description_len: usize = 0,

    trainer: *Trainer,
    seed_prng: std.Random.DefaultPrng,

    epochs_field: ui_mod.TextField = .init(default_epochs),
    rate_field: ui_mod.TextField = .init(default_learning_rate),

    /// What the network sees: the canvas downscaled to 28x28 and centered.
    preview: [canvas_mod.image_size]u8 = @splat(0),
    canvas_blank: bool = true,
    have_prediction: bool = false,
    probabilities: [Network.output_size]f64 = @splat(0),
    predicted: usize = 0,

    message: [160]u8 = undefined,
    message_len: usize = 0,
    message_kind: MessageKind = .info,

    quit: bool = false,

    fn setMessage(self: *App, kind: MessageKind, comptime format: []const u8, args: anytype) void {
        const text = std.fmt.bufPrint(&self.message, format, args) catch self.message[0..0];
        self.message_len = text.len;
        self.message_kind = kind;
    }

    fn setModelDescription(self: *App, comptime format: []const u8, args: anytype) void {
        const text = std.fmt.bufPrint(&self.model_description, format, args) catch self.model_description[0..0];
        self.model_description_len = text.len;
    }

    // ---- actions ----

    fn startTraining(self: *App) void {
        const epochs = std.fmt.parseInt(u32, self.epochs_field.slice(), 10) catch 0;
        if (epochs < 1 or epochs > trainer_mod.max_epochs) {
            self.setMessage(.warning, "Epochs must be a whole number from 1 to {d}.", .{trainer_mod.max_epochs});
            return;
        }
        const learning_rate = std.fmt.parseFloat(f64, self.rate_field.slice()) catch 0.0;
        if (!(learning_rate > 0.0 and learning_rate <= 1.0)) {
            self.setMessage(.warning, "Learning rate must be greater than 0 and at most 1.", .{});
            return;
        }
        self.trainer.startTraining(epochs, learning_rate, self.seed_prng.random().int(u64)) catch |err| {
            self.setMessage(.failure, "Could not start training: {s}", .{@errorName(err)});
            return;
        };
        self.ui.focus = null;
        self.setMessage(.info, "Training a new model...", .{});
    }

    fn startLoading(self: *App, announce: bool) void {
        self.trainer.startLoading() catch |err| {
            self.setMessage(.failure, "Could not start loading: {s}", .{@errorName(err)});
            return;
        };
        self.ui.focus = null;
        if (announce) self.setMessage(.info, "Loading {s}...", .{model_file});
    }

    /// Called once when background work ends.
    fn finished(self: *App, status: trainer_mod.Status, quiet_if_missing: bool) void {
        const kind = self.trainer.kind;
        switch (status) {
            .succeeded => {
                self.net.* = self.trainer.net;
                self.have_model = true;
                self.accuracy = self.trainer.accuracy;
                switch (kind) {
                    .train => {
                        const epochs = self.trainer.epochs;
                        self.setModelDescription("Trained for {d} epoch{s}", .{ epochs, if (epochs == 1) "" else "s" });
                        self.setMessage(.success, "Training finished. Model saved to {s}.", .{model_file});
                    },
                    .load => {
                        self.setModelDescription("Loaded from {s}", .{model_file});
                        self.setMessage(.success, "Model loaded.", .{});
                    },
                }
                self.updatePrediction();
            },
            .cancelled => {
                if (self.have_model) {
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
                    self.setMessage(.failure, "Could not load {s}: {s}", .{ model_file, @errorName(err) });
                } else {
                    self.setMessage(.failure, "Training failed: {s}", .{@errorName(err)});
                }
            },
            .idle, .running => {},
        }
    }

    fn stepEpochs(self: *App, delta: i32) void {
        const current = std.fmt.parseInt(i32, self.epochs_field.slice(), 10) catch 0;
        const next = std.math.clamp(current + delta, 1, trainer_mod.max_epochs);
        var buffer: [8]u8 = undefined;
        self.epochs_field.set(std.fmt.bufPrint(&buffer, "{d}", .{next}) catch "1");
    }

    /// Recomputes the network input and the prediction from the canvas.
    fn updatePrediction(self: *App) void {
        self.canvas.downscale(&self.preview);
        // MNIST digits are centered by their center of mass.
        preprocess.centerByMass(&self.preview);
        self.canvas_blank = self.canvas.isBlank();

        self.have_prediction = self.have_model and !self.canvas_blank;
        if (self.have_prediction) {
            var input: [Network.image_size]f64 = undefined;
            nn.normalize(&self.preview, &input);
            self.net.forward(&input, 0.0, .Inference);
            self.probabilities = self.net.output;
            self.predicted = self.net.predict();
        }

        var pixels: [canvas_mod.image_size]u32 = undefined;
        for (self.preview, &pixels) |value, *pixel| {
            const v: u32 = value;
            pixel.* = 0xFF000000 | (v << 16) | (v << 8) | v;
        }
        _ = c.SDL_UpdateTexture(self.preview_texture, null, &pixels, canvas_mod.image_side * @sizeOf(u32));
    }

    // ---- events ----

    fn handleEvent(self: *App, event: *const c.SDL_Event) void {
        switch (event.type) {
            c.SDL_QUIT => self.quit = true,
            c.SDL_KEYDOWN => if (!self.ui.hasFocus()) switch (event.key.keysym.sym) {
                c.SDLK_c => self.canvas.clear(),
                c.SDLK_ESCAPE => if (!self.trainer.isRunning()) {
                    self.quit = true;
                },
                else => {},
            },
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
        self.ui.handleEvent(event);
    }

    // ---- drawing ----

    fn drawModelCard(self: *App) void {
        const ui = &self.ui;
        const running = self.trainer.isRunning();
        var buffer: [96]u8 = undefined;

        ui.panel(left_card, theme.panel, theme.border);
        ui.text(left_x, 34, "Model", .heading, theme.text);
        const description = if (self.have_model) self.model_description[0..self.model_description_len] else "No model loaded";
        ui.text(left_x, 68, description, .small, theme.text_dim);

        // Settings.
        const label_color = if (running) theme.text_disabled else theme.text;
        ui.text(left_x, 112, "Epochs", .body, label_color);
        ui.numberField(id(.epochs), epochs_field_rect, &self.epochs_field, false, !running);
        if (ui.button(id(.epochs_minus), epochs_minus_rect, "-", .secondary, !running)) self.stepEpochs(-1);
        if (ui.button(id(.epochs_plus), epochs_plus_rect, "+", .secondary, !running)) self.stepEpochs(1);
        ui.text(left_x, 158, "Learning rate", .body, label_color);
        ui.numberField(id(.rate), rate_field_rect, &self.rate_field, true, !running);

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
            if (ui.button(id(.train), train_button_rect, "Train new model", .primary, true)) self.startTraining();
            if (ui.button(id(.load), load_button_rect, "Load saved model", .secondary, true)) self.startLoading(true);
        }

        self.drawLossChart();

        // Accuracy.
        ui.text(left_x, 482, "Test accuracy", .small, theme.text_dim);
        if (self.accuracy) |accuracy| {
            const value = std.fmt.bufPrint(&buffer, "{d:.2}%", .{accuracy}) catch "";
            ui.text(left_x, 500, value, .display, theme.text);
            const count = std.fmt.bufPrint(&buffer, "on {d} test images", .{self.trainer.data.test_images.count}) catch "";
            ui.text(left_x + ui.textWidth(value, .display) + 14, 521, count, .small, theme.text_dim);
        } else {
            ui.text(left_x, 500, "--", .display, theme.text_disabled);
        }

        // Message line.
        const message_color = switch (self.message_kind) {
            .info => theme.text_dim,
            .success => theme.success,
            .warning => theme.warning,
            .failure => theme.danger_hover,
        };
        ui.text(left_x, 584, self.message[0..self.message_len], .small, message_color);
    }

    fn drawLossChart(self: *App) void {
        const ui = &self.ui;
        var buffer: [48]u8 = undefined;

        ui.text(left_x, 272, "Training loss", .small, theme.text_dim);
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

    fn drawDigitCard(self: *App) void {
        const ui = &self.ui;
        var buffer: [48]u8 = undefined;

        ui.panel(right_card, theme.panel, theme.border);
        ui.text(right_x, 34, "Draw a digit", .heading, theme.text);

        // Canvas.
        var canvas_dst: c.SDL_Rect = .{ .x = canvas_rect.x, .y = canvas_rect.y, .w = canvas_rect.w, .h = canvas_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.canvas_texture, null, &canvas_dst);
        ui.strokeRect(canvas_rect.inset(-1), theme.border);
        if (self.canvas_blank) {
            ui.textCentered(canvas_rect, "Draw here with the mouse", .small, theme.text_disabled);
        }

        // What the network sees.
        ui.text(preview_rect.x, 76, "Network input", .small, theme.text_dim);
        var preview_dst: c.SDL_Rect = .{ .x = preview_rect.x, .y = preview_rect.y, .w = preview_rect.w, .h = preview_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.preview_texture, null, &preview_dst);
        ui.strokeRect(preview_rect.inset(-1), theme.border);
        ui.text(preview_rect.x, preview_rect.y + preview_rect.h + 8, "28 x 28, centered", .small, theme.text_disabled);

        if (ui.button(id(.clear), clear_button_rect, "Clear", .secondary, !self.canvas_blank)) self.canvas.clear();

        // Prediction.
        ui.text(right_x, 376, "Prediction", .small, theme.text_dim);
        if (!self.have_model) {
            ui.textRight(right_x + 400, 376, "Train or load a model first", .small, theme.text_disabled);
        } else if (!self.have_prediction) {
            ui.textRight(right_x + 400, 376, "Draw a digit to see a prediction", .small, theme.text_disabled);
        } else {
            const summary = std.fmt.bufPrint(&buffer, "{d}  ({d:.1}%)", .{
                self.predicted,
                100.0 * self.probabilities[self.predicted],
            }) catch "";
            ui.textRight(right_x + 400, 372, summary, .body, theme.text);
        }

        for (0..Network.output_size) |digit| {
            const y = bars_top + bar_row_height * @as(i32, @intCast(digit));
            const is_top = self.have_prediction and digit == self.predicted;
            const probability: f32 = if (self.have_prediction) @floatCast(self.probabilities[digit]) else 0.0;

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

    // ---- main loop ----

    fn run(self: *App) void {
        // Use the saved model straight away if there is one.
        var startup_load = true;
        self.startLoading(false);

        while (!self.quit) {
            const frame_start = c.SDL_GetTicks();

            self.ui.beginFrame();
            var event: c.SDL_Event = undefined;
            while (c.SDL_PollEvent(&event) != 0) self.handleEvent(&event);

            if (self.trainer.poll()) |status| {
                self.finished(status, startup_load);
                startup_load = false;
            }

            if (self.canvas.dirty) {
                self.canvas.dirty = false;
                _ = c.SDL_UpdateTexture(self.canvas_texture, null, &self.canvas.pixels, canvas_mod.size * @sizeOf(u32));
                self.updatePrediction();
            }

            self.ui.clear(theme.background);
            self.drawModelCard();
            self.drawDigitCard();
            self.ui.endFrame();
            c.SDL_RenderPresent(self.renderer);

            // Roughly 60 frames per second.
            const elapsed = c.SDL_GetTicks() - frame_start;
            if (elapsed < 16) c.SDL_Delay(16 - elapsed);
        }

        // Do not leave the background thread running.
        self.trainer.requestCancel();
        _ = self.trainer.wait();
    }
};

/// Opens a TrueType font. `override` (the NN_FONT environment variable) takes
/// precedence; otherwise a few common system locations are tried.
fn openFonts(renderer: *c.SDL_Renderer, override: ?[*:0]const u8) !Ui {
    const candidates = [_][*:0]const u8{
        // Debian / Ubuntu
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        // Fedora
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
        // Arch
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        // Windows
        "C:\\Windows\\Fonts\\segoeui.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        // macOS
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    };
    if (override) |path| {
        if (Ui.init(renderer, path)) |ui| return ui else |_| {}
    }
    for (candidates) |path| {
        if (Ui.init(renderer, path)) |ui| return ui else |_| {}
    }
    return error.FontNotFound;
}

fn sdlFailure(what: []const u8) error{SdlFailed} {
    std.log.err("{s}: {s}. Is a display available?", .{ what, c.SDL_GetError() });
    return error.SdlFailed;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    // The dataset is loaded once and shared, read-only, with the training thread.
    const train_images = try loadImagesOrExplain(allocator, io, train_image_file);
    defer train_images.deinit(allocator);
    const train_labels = try loadLabelsOrExplain(allocator, io, train_label_file);
    defer allocator.free(train_labels);
    const test_images = try loadImagesOrExplain(allocator, io, test_image_file);
    defer test_images.deinit(allocator);
    const test_labels = try loadLabelsOrExplain(allocator, io, test_label_file);
    defer allocator.free(test_labels);

    if (train_images.count != train_labels.len or test_images.count != test_labels.len) {
        std.log.err("Mismatch between the number of images and labels.", .{});
        return error.DatasetMismatch;
    }

    // main() is defined in Zig rather than through SDL_main.
    c.SDL_SetMainReady();
    if (c.SDL_Init(c.SDL_INIT_VIDEO) != 0) return sdlFailure("Could not initialize SDL");
    defer c.SDL_Quit();
    if (c.TTF_Init() != 0) return sdlFailure("Could not initialize SDL_ttf");
    defer c.TTF_Quit();

    const centered: c_int = 0x2FFF0000; // SDL_WINDOWPOS_CENTERED
    const window = c.SDL_CreateWindow(
        "Neural Network in Zig - MNIST digits",
        centered,
        centered,
        window_width,
        window_height,
        0,
    ) orelse return sdlFailure("Could not create the window");
    defer c.SDL_DestroyWindow(window);

    const renderer = c.SDL_CreateRenderer(window, -1, 0) orelse return sdlFailure("Could not create the renderer");
    defer c.SDL_DestroyRenderer(renderer);

    const canvas_texture = c.SDL_CreateTexture(
        renderer,
        c.SDL_PIXELFORMAT_ARGB8888,
        c.SDL_TEXTUREACCESS_STREAMING,
        canvas_mod.size,
        canvas_mod.size,
    ) orelse return sdlFailure("Could not create the canvas texture");
    defer c.SDL_DestroyTexture(canvas_texture);

    const preview_texture = c.SDL_CreateTexture(
        renderer,
        c.SDL_PIXELFORMAT_ARGB8888,
        c.SDL_TEXTUREACCESS_STREAMING,
        canvas_mod.image_side,
        canvas_mod.image_side,
    ) orelse return sdlFailure("Could not create the preview texture");
    defer c.SDL_DestroyTexture(preview_texture);

    const font_override: ?[:0]u8 = if (init.environ_map.get("NN_FONT")) |path|
        try allocator.dupeSentinel(u8, path, 0)
    else
        null;
    defer if (font_override) |path| allocator.free(path);

    var ui = openFonts(renderer, if (font_override) |path| path.ptr else null) catch |err| {
        std.log.err(
            "No usable TrueType font was found. Set the NN_FONT environment variable to the path of a .ttf file.",
            .{},
        );
        return err;
    };
    defer ui.deinit();

    const canvas = try allocator.create(Canvas);
    defer allocator.destroy(canvas);
    canvas.init();

    const net = try allocator.create(Network);
    defer allocator.destroy(net);
    net.* = Network.init(0);

    const trainer = try allocator.create(Trainer);
    defer allocator.destroy(trainer);
    trainer.init(io, Io.Dir.cwd(), model_file, .{
        .train_images = train_images,
        .train_labels = train_labels,
        .test_images = test_images,
        .test_labels = test_labels,
    });

    var seed: u64 = undefined;
    io.random(std.mem.asBytes(&seed));

    var app: App = .{
        .io = io,
        .window = window,
        .renderer = renderer,
        .canvas_texture = canvas_texture,
        .preview_texture = preview_texture,
        .ui = ui,
        .canvas = canvas,
        .net = net,
        .trainer = trainer,
        .seed_prng = std.Random.DefaultPrng.init(seed),
    };
    // `app.ui` is a copy; make sure the copy that owns the text cache is the one cleaned up.
    defer ui = app.ui;

    c.SDL_StartTextInput();
    defer c.SDL_StopTextInput();

    app.run();
}

fn explainMissingFile(file_name: []const u8, err: anyerror) void {
    std.log.err(
        "Could not load '{s}': {s}. Run the program from the project root (e.g. with `zig build run`).",
        .{ file_name, @errorName(err) },
    );
}

fn loadImagesOrExplain(allocator: std.mem.Allocator, io: Io, file_name: []const u8) !mnist_loader.Images {
    return mnist_loader.loadImages(allocator, io, file_name) catch |err| {
        explainMissingFile(file_name, err);
        return err;
    };
}

fn loadLabelsOrExplain(allocator: std.mem.Allocator, io: Io, file_name: []const u8) ![]u8 {
    return mnist_loader.loadLabels(allocator, io, file_name) catch |err| {
        explainMissingFile(file_name, err);
        return err;
    };
}
