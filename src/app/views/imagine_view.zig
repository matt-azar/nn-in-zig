//! The "Imagine" tab: what does each digit look like to the model?
//!
//! Instead of adjusting the weights to fit an image, this adjusts an image to
//! fit the weights: starting from an empty picture, it repeatedly nudges the
//! pixels in whatever direction makes the network more sure it sees a given
//! digit. The result is the network's own idea of that digit, which is
//! usually nothing like a person's.
const std = @import("std");
const c = @import("sdl");
const nn = @import("nn");
const Network = nn.Network;
const ModelSession = @import("../model_session.zig").ModelSession;
const help = @import("../help.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

const side = 28;
const image_size = side * side;
const digit_count = 10;

/// How far the pixels move per step, relative to the gradient.
const step_size: f32 = 0.5;
/// Pulls pixels that do not matter back towards black, so that the picture
/// only keeps the ink the network cares about.
const decay: f32 = 0.01;
const steps_per_frame = 2;

const Start = enum { blank, noise };

// ---- layout ----

const left_card: Rect = .{ .x = 20, .y = 56, .w = 440, .h = 624 };
const right_card: Rect = .{ .x = 480, .y = 56, .w = 440, .h = 624 };
const left_x = left_card.x + 20;
const right_x = right_card.x + 20;
const field_x = left_x + 150;

const start_button_rect: Rect = .{ .x = left_x, .y = 250, .w = 194, .h = 42 };
const reset_button_rect: Rect = .{ .x = left_x + 206, .y = 250, .w = 194, .h = 42 };
const large_rect: Rect = .{ .x = right_x, .y = 108, .w = 252, .h = 252 };
const tiles_y = 398;
const tile_size = 38;
const tile_step = 40;

/// Widget identifiers; kept apart from those of the other tabs.
const start_id = 130;
const reset_id = 131;
const blank_id = 132;
const noise_id = 133;

pub const ImagineView = struct {
    renderer: *c.SDL_Renderer,
    session: *ModelSession,
    prng: std.Random.DefaultPrng,

    /// One image per digit, each being shaped to look like that digit to
    /// the network.
    images: [digit_count][image_size]f32 = @splat(@splat(0)),
    /// How sure the network is that each image shows its digit.
    confidence: [digit_count]f32 = @splat(0),
    /// The probabilities the network gives the selected image.
    probabilities: [digit_count]f32 = @splat(0),
    texture: *c.SDL_Texture,

    selected: usize = 7,
    start: Start = .blank,
    running: bool = false,
    steps: u32 = 0,
    seen_generation: ?u32 = null,

    pub fn init(renderer: *c.SDL_Renderer, session: *ModelSession, seed: u64) !ImagineView {
        const texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            digit_count * side,
            side,
        ) orelse return error.SdlFailed;
        var view: ImagineView = .{
            .renderer = renderer,
            .session = session,
            .prng = std.Random.DefaultPrng.init(seed),
            .texture = texture,
        };
        view.reset();
        return view;
    }

    pub fn deinit(self: *ImagineView) void {
        c.SDL_DestroyTexture(self.texture);
    }

    fn usable(net: *const Network) bool {
        return net.input_size == image_size and net.outputSize() == digit_count and net.output_kind == .softmax;
    }

    /// Starts all ten images over.
    fn reset(self: *ImagineView) void {
        const random = self.prng.random();
        for (&self.images) |*image| {
            for (image) |*pixel| {
                pixel.* = switch (self.start) {
                    .blank => 0.0,
                    .noise => random.float(f32) * 0.3,
                };
            }
        }
        self.steps = 0;
        self.measure();
        self.upload();
    }

    pub fn toggleRunning(self: *ImagineView) void {
        self.running = !self.running and self.session.net != null;
    }

    /// One step for each digit: move the pixels so that the network becomes
    /// more sure of that digit.
    fn step(self: *ImagineView, net: *Network) void {
        var gradient: [image_size]f32 = undefined;
        for (&self.images, 0..) |*image, digit| {
            net.forward(image, 0.0, .Inference);
            // The gradient of the loss for "this is the digit", with respect
            // to the pixels rather than the weights.
            net.computeGradients(digit);
            net.inputGradient(&gradient);
            for (image, gradient) |*pixel, g| {
                pixel.* = std.math.clamp(pixel.* - step_size * (g + decay * pixel.*), 0.0, 1.0);
            }
        }
        self.steps += 1;
    }

    /// Asks the network what it thinks of the images as they are now.
    fn measure(self: *ImagineView) void {
        const net = &(self.session.net orelse return);
        if (!usable(net)) return;
        for (&self.images, 0..) |*image, digit| {
            net.forward(image, 0.0, .Inference);
            self.confidence[digit] = net.output()[digit];
            if (digit == self.selected) @memcpy(&self.probabilities, net.output());
        }
    }

    /// The images are shown with their brightest pixel as white: the model
    /// is often satisfied by very faint ink, which would be hard to see.
    fn upload(self: *ImagineView) void {
        var pixels: [digit_count * image_size]u32 = undefined;
        for (self.images, 0..) |image, digit| {
            var brightest: f32 = 0;
            for (image) |value| brightest = @max(brightest, value);
            const gain: f32 = if (brightest > 0) 1.0 / brightest else 0.0;
            for (image, 0..) |value, i| {
                const v: u32 = @intFromFloat(std.math.clamp(value * gain, 0.0, 1.0) * 255.0);
                pixels[(i / side) * digit_count * side + digit * side + i % side] = 0xFF000000 | (v << 16) | (v << 8) | v;
            }
        }
        _ = c.SDL_UpdateTexture(self.texture, null, &pixels, digit_count * side * @sizeOf(u32));
    }

    pub fn draw(self: *ImagineView, ui: *Ui) void {
        // A new model has its own ideas: start over.
        if (self.seen_generation != self.session.generation) {
            self.seen_generation = self.session.generation;
            self.running = false;
            self.reset();
        }
        if (self.running) {
            if (self.session.net) |*net| {
                if (usable(net)) {
                    for (0..steps_per_frame) |_| self.step(net);
                    self.measure();
                    self.upload();
                }
            } else {
                self.running = false;
            }
        }
        self.drawSettingsCard(ui);
        self.drawImagesCard(ui);
    }

    fn drawSettingsCard(self: *ImagineView, ui: *Ui) void {
        var buffer: [64]u8 = undefined;
        const have_model = if (self.session.net) |*net| usable(net) else false;

        ui.panel(left_card, theme.panel, theme.border);
        ui.headingWithHelp(left_x, 70, "Imagine", &help.imagine);
        ui.text(left_x, 104, "What does each digit look like to the model?", .small, theme.text_dim);

        const explanation = [_][]const u8{
            "Training adjusts the weights to fit the images. This does",
            "the reverse: it keeps the weights fixed and adjusts ten",
            "images, one per digit, until the model is sure of each.",
        };
        for (explanation, 0..) |line, i| ui.text(left_x, 136 + 20 * @as(i32, @intCast(i)), line, .small, theme.text_dim);

        ui.text(left_x, 212, "Start from", .body, theme.text);
        if (ui.toggle(blank_id, .{ .x = field_x, .y = 204, .w = 80, .h = 34 }, "Blank", self.start == .blank, true)) {
            if (self.start != .blank) {
                self.start = .blank;
                self.reset();
            }
        }
        if (ui.toggle(noise_id, .{ .x = field_x + 85, .y = 204, .w = 80, .h = 34 }, "Noise", self.start == .noise, true)) {
            if (self.start != .noise) {
                self.start = .noise;
                self.reset();
            }
        }

        const start_label = if (self.running) "Pause" else if (self.steps > 0) "Continue" else "Start";
        if (ui.button(start_id, start_button_rect, start_label, .primary, have_model)) self.toggleRunning();
        if (ui.button(reset_id, reset_button_rect, "Reset", .secondary, have_model)) {
            self.running = false;
            self.reset();
        }

        ui.text(left_x, 320, "Steps", .small, theme.text_dim);
        ui.text(left_x, 340, std.fmt.bufPrint(&buffer, "{d}", .{self.steps}) catch "", .heading, theme.text);
        ui.text(left_x, 384, "Model", .small, theme.text_dim);
        ui.text(left_x, 404, self.session.description(), .small, theme.text);

        const notes = [_][]const u8{
            "The images rarely look like digits to a person, yet the",
            "model is nearly certain about them. It has learned which",
            "pixels separate the digits in its training data, not what",
            "a digit is. Different models imagine differently: train",
            "another one on the Digits tab and compare.",
        };
        for (notes, 0..) |line, i| ui.text(left_x, 452 + 20 * @as(i32, @intCast(i)), line, .small, theme.text_disabled);

        if (!have_model) {
            ui.text(left_x, 646, "Train or load a model on the Digits tab first.", .small, theme.warning);
        } else {
            ui.text(left_x, 646, "Space starts and pauses.", .small, theme.text_disabled);
        }
    }

    fn drawImagesCard(self: *ImagineView, ui: *Ui) void {
        var buffer: [64]u8 = undefined;

        ui.panel(right_card, theme.panel, theme.border);
        const title = std.fmt.bufPrint(&buffer, "The model's \"{d}\"", .{self.selected}) catch "";
        ui.text(right_x, 70, title, .heading, theme.text);

        // The selected image, large.
        var src: c.SDL_Rect = .{ .x = @intCast(self.selected * side), .y = 0, .w = side, .h = side };
        var dst: c.SDL_Rect = .{ .x = large_rect.x, .y = large_rect.y, .w = large_rect.w, .h = large_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.texture, &src, &dst);
        ui.strokeRect(large_rect.inset(-1), theme.border);

        // What the model makes of it.
        const bars_x = right_x + 268;
        ui.text(bars_x, 108, "Model's reading", .small, theme.text_dim);
        for (0..digit_count) |digit| {
            const y = 132 + 23 * @as(i32, @intCast(digit));
            const is_target = digit == self.selected;
            ui.text(bars_x, y, std.fmt.bufPrint(&buffer, "{d}", .{digit}) catch "", .small, if (is_target) theme.text else theme.text_dim);
            ui.progressBar(
                .{ .x = bars_x + 16, .y = y + 3, .w = 70, .h = 12 },
                self.probabilities[digit],
                if (is_target) theme.accent else theme.text_disabled,
            );
            const percent = std.fmt.bufPrint(&buffer, "{d:.0}%", .{100.0 * self.probabilities[digit]}) catch "";
            ui.textRight(right_x + 400, y, percent, .small, if (is_target) theme.text else theme.text_dim);
        }

        // All ten; click one to look at it.
        ui.text(right_x, 376, "All ten digits (click one)", .small, theme.text_dim);
        for (0..digit_count) |digit| {
            const column: i32 = @intCast(digit);
            const rect: Rect = .{ .x = right_x + column * tile_step, .y = tiles_y, .w = tile_size, .h = tile_size };
            var tile_src: c.SDL_Rect = .{ .x = column * side, .y = 0, .w = side, .h = side };
            var tile_dst: c.SDL_Rect = .{ .x = rect.x, .y = rect.y, .w = rect.w, .h = rect.h };
            _ = c.SDL_RenderCopy(self.renderer, self.texture, &tile_src, &tile_dst);
            const hovered = rect.contains(ui.mouse_x, ui.mouse_y);
            ui.strokeRect(rect.inset(-1), if (digit == self.selected) theme.accent else if (hovered) theme.text_dim else theme.border);
            if (hovered and ui.mouse_pressed and digit != self.selected) {
                self.selected = digit;
                self.measure();
            }
            const label_rect: Rect = .{ .x = rect.x, .y = tiles_y + tile_size + 4, .w = tile_size, .h = 16 };
            ui.textCentered(label_rect, std.fmt.bufPrint(&buffer, "{d}", .{digit}) catch "", .small, theme.text_dim);
            const confidence_rect: Rect = .{ .x = rect.x, .y = tiles_y + tile_size + 22, .w = tile_size, .h = 16 };
            const sure = std.fmt.bufPrint(&buffer, "{d:.0}%", .{100.0 * self.confidence[digit]}) catch "";
            ui.textCentered(confidence_rect, sure, .small, theme.text_disabled);
        }
        ui.text(right_x, 492, "Under each image: how sure the model is that it shows", .small, theme.text_disabled);
        ui.text(right_x, 512, "that digit. Brightness is scaled so the faintest ink is visible.", .small, theme.text_disabled);
    }
};
