//! A small picture of what the model on the Descent tab does with its
//! current weights: the line or curve it fits, the regions a classifier
//! assigns to each class, or its reading of a few digits. It shows the model
//! that the ball on the loss surface stands for.
const std = @import("std");
const c = @import("sdl");
const mnist = @import("data").mnist;
const points_mod = @import("data").points;
const descent_mod = @import("../descent.zig");
const WeightPlane = @import("../weight_plane.zig").WeightPlane;
const boundary = @import("boundary.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

/// The prediction of a classifier of points is sampled on a grid of this
/// many cells per side.
const boundary_side = 48;
/// The digits shown: `digits_per_side` rows of as many.
const digits_per_side = 3;
pub const digit_count = digits_per_side * digits_per_side;
const digits_texture_side = digits_per_side * mnist.image_rows;

pub const Content = union(enum) {
    /// A model with the two weights `w`, and the data it is fitted to.
    model: struct { model: *const descent_mod.Model, w: [2]f32 },
    /// A network classifying points, with the weights it had at a recording
    /// of its training.
    points: struct { plane: *WeightPlane, recording: usize, points: *const points_mod.Points },
    /// A network reading digits, likewise: the first `digit_count` samples
    /// of `plane`, whose pictures were given to `setDigits`.
    digits: struct { plane: *WeightPlane, recording: usize },

    pub fn caption(self: Content) []const u8 {
        return switch (self) {
            .model => "data and fit",
            .points => "what it predicts",
            .digits => "what it answers",
        };
    }
};

pub const ModelInset = struct {
    renderer: *c.SDL_Renderer,
    boundary_texture: *c.SDL_Texture,
    digits_texture: *c.SDL_Texture,

    pub fn init(renderer: *c.SDL_Renderer) !ModelInset {
        const boundary_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            boundary_side,
            boundary_side,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(boundary_texture);
        _ = c.SDL_SetTextureScaleMode(boundary_texture, c.SDL_ScaleModeLinear);
        const digits_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            digits_texture_side,
            digits_texture_side,
        ) orelse return error.SdlFailed;
        _ = c.SDL_SetTextureScaleMode(digits_texture, c.SDL_ScaleModeLinear);
        return .{ .renderer = renderer, .boundary_texture = boundary_texture, .digits_texture = digits_texture };
    }

    pub fn deinit(self: *ModelInset) void {
        c.SDL_DestroyTexture(self.digits_texture);
        c.SDL_DestroyTexture(self.boundary_texture);
    }

    /// Sets the pictures of the digits: the first `digit_count` of `images`.
    pub fn setDigits(self: *ModelInset, images: mnist.Images) void {
        var pixels: [digits_texture_side * digits_texture_side]u32 = undefined;
        for (0..digit_count) |digit| {
            const image = images.get(digit);
            const left = (digit % digits_per_side) * mnist.image_cols;
            const top = (digit / digits_per_side) * mnist.image_rows;
            for (0..mnist.image_rows) |row| {
                for (0..mnist.image_cols) |column| {
                    const value: u32 = image[row * mnist.image_cols + column];
                    pixels[(top + row) * digits_texture_side + left + column] = 0xFF000000 | (value << 16) | (value << 8) | value;
                }
            }
        }
        _ = c.SDL_UpdateTexture(self.digits_texture, null, &pixels, digits_texture_side * @sizeOf(u32));
    }

    /// Draws the model into `rect`.
    pub fn draw(self: *ModelInset, ui: *Ui, rect: Rect, content: Content) void {
        ui.panel(rect.inset(-1), theme.field, theme.border);
        var clip: c.SDL_Rect = .{ .x = rect.x, .y = rect.y, .w = rect.w, .h = rect.h };
        _ = c.SDL_RenderSetClipRect(self.renderer, &clip);
        defer _ = c.SDL_RenderSetClipRect(self.renderer, null);

        switch (content) {
            .model => |shown| drawFit(ui, rect, shown.model, shown.w),
            .points => |shown| {
                shown.plane.loadRecording(shown.recording);
                var pixels: [boundary_side * boundary_side]u32 = undefined;
                boundary.render(&shown.plane.net, &pixels, boundary_side);
                _ = c.SDL_UpdateTexture(self.boundary_texture, null, &pixels, boundary_side * @sizeOf(u32));
                _ = c.SDL_RenderCopy(self.renderer, self.boundary_texture, null, &clip);
                boundary.drawPoints(ui, rect, shown.points, 3);
            },
            .digits => |shown| self.drawDigits(ui, rect, shown.plane, shown.recording),
        }
    }

    /// The data as dots and the model's prediction as a line.
    fn drawFit(ui: *Ui, rect: Rect, model: *const descent_mod.Model, w: [2]f32) void {
        var x_min = model.xs[0];
        var x_max = model.xs[0];
        var y_min = model.ys[0];
        var y_max = model.ys[0];
        for (model.xs, model.ys) |x, y| {
            x_min = @min(x_min, x);
            x_max = @max(x_max, x);
            y_min = @min(y_min, y);
            y_max = @max(y_max, y);
        }
        // Room around the data, more of it above and below: a model that
        // fits badly is far from the data.
        const x_margin = 0.08 * (x_max - x_min);
        const y_margin = 0.5 * (y_max - y_min);
        x_min -= x_margin;
        x_max += x_margin;
        y_min -= y_margin;
        y_max += y_margin;

        const width: f32 = @floatFromInt(rect.w - 1);
        const height: f32 = @floatFromInt(rect.h - 1);
        const far = 4.0 * height;

        const segments = 48;
        for ([_]bool{ false, true }) |top| {
            var previous: ?[2]i32 = null;
            for (0..segments + 1) |i| {
                const t = @as(f32, @floatFromInt(i)) / segments;
                const y = model.predict(w, x_min + (x_max - x_min) * t);
                // Kept within reach of the picture, which cuts off the rest.
                const down = std.math.clamp((y_max - y) / (y_max - y_min) * height, -far, far);
                const pixel = [2]i32{
                    rect.x + @as(i32, @intFromFloat(t * width)),
                    rect.y + @as(i32, @intFromFloat(if (std.math.isFinite(down)) down else far)),
                };
                if (previous) |from| {
                    if (top) {
                        ui.lineTop(from[0], from[1], pixel[0], pixel[1], theme.accent);
                    } else {
                        ui.lineUnderside(from[0], from[1], pixel[0], pixel[1]);
                    }
                }
                previous = pixel;
            }
        }
        for (model.xs, model.ys) |x, y| {
            const px = rect.x + @as(i32, @intFromFloat((x - x_min) / (x_max - x_min) * width));
            const py = rect.y + @as(i32, @intFromFloat((y_max - y) / (y_max - y_min) * height));
            ui.fillRect(.{ .x = px - 2, .y = py - 2, .w = 5, .h = 5 }, theme.field);
            ui.fillRect(.{ .x = px - 1, .y = py - 1, .w = 3, .h = 3 }, theme.text);
        }
    }

    /// A few digits, each with the network's answer: green if right, red if
    /// wrong.
    fn drawDigits(self: *ModelInset, ui: *Ui, rect: Rect, plane: *WeightPlane, recording: usize) void {
        var dst: c.SDL_Rect = .{ .x = rect.x, .y = rect.y, .w = rect.w, .h = rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.digits_texture, null, &dst);

        plane.loadRecording(recording);
        const cell_w = @divTrunc(rect.w, digits_per_side);
        const cell_h = @divTrunc(rect.h, digits_per_side);
        for (0..@min(digit_count, plane.samples.count())) |digit| {
            plane.net.forward(plane.samples.input(digit), 0.0, .Inference);
            const answer = plane.net.predict();
            const right = answer == plane.samples.labels[digit];
            const x = rect.x + @as(i32, @intCast(digit % digits_per_side)) * cell_w;
            const y = rect.y + @as(i32, @intCast(digit / digits_per_side)) * cell_h;
            const text = [1]u8{'0' + @as(u8, @intCast(answer))};
            ui.fillRect(.{ .x = x, .y = y, .w = 13, .h = 16 }, theme.field);
            ui.text(x + 3, y, &text, .small, if (right) theme.success else theme.danger_hover);
        }
    }
};
