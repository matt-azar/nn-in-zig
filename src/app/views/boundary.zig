//! Drawing what a network with two inputs predicts over the plane: the
//! color of the class it favors at each place, brighter where it is more
//! confident, with the points it is trained on. Shared by the tabs that show
//! such a network.
const std = @import("std");
const nn = @import("nn");
const points_mod = @import("data").points;
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const Color = ui_mod.Color;
const theme = ui_mod.theme;

fn shade(color: Color, amount: f32) u32 {
    const base = theme.field;
    const r: u32 = @intFromFloat(@as(f32, @floatFromInt(base.r)) + (@as(f32, @floatFromInt(color.r)) - @as(f32, @floatFromInt(base.r))) * amount);
    const g: u32 = @intFromFloat(@as(f32, @floatFromInt(base.g)) + (@as(f32, @floatFromInt(color.g)) - @as(f32, @floatFromInt(base.g))) * amount);
    const b: u32 = @intFromFloat(@as(f32, @floatFromInt(base.b)) + (@as(f32, @floatFromInt(color.b)) - @as(f32, @floatFromInt(base.b))) * amount);
    return 0xFF000000 | (r << 16) | (g << 8) | b;
}

/// Samples the prediction of `net` over the square from -1 to 1 into
/// `pixels` (ARGB, `side` x `side`, row by row from the top).
pub fn render(net: *nn.Network, pixels: []u32, side: usize) void {
    std.debug.assert(pixels.len == side * side);
    const cells: f32 = @floatFromInt(side);
    for (0..side) |row| {
        // The y axis points up.
        const y = 1.0 - 2.0 * (@as(f32, @floatFromInt(row)) + 0.5) / cells;
        for (0..side) |column| {
            const x = -1.0 + 2.0 * (@as(f32, @floatFromInt(column)) + 0.5) / cells;
            const input = [2]f32{ x, y };
            net.forward(&input, 0.0, .Inference);
            const probability = net.output()[1];
            const tint = if (probability >= 0.5) theme.class_b else theme.class_a;
            const confidence = @abs(2.0 * probability - 1.0);
            pixels[row * side + column] = shade(tint, 0.12 + 0.38 * confidence);
        }
    }
}

/// Draws the points over a picture of the square that fills `rect`, each
/// as a square of `size` pixels in the color of its class. Larger squares
/// get a dark outline.
pub fn drawPoints(ui: *Ui, rect: Rect, points: *const points_mod.Points, size: i32) void {
    const half_w: f32 = @floatFromInt(@divTrunc(rect.w, 2));
    const half_h: f32 = @floatFromInt(@divTrunc(rect.h, 2));
    const half = @divTrunc(size, 2);
    for (points.positions, points.labels) |position, label| {
        const px = rect.x + @as(i32, @intFromFloat((position[0] + 1.0) * half_w));
        const py = rect.y + @as(i32, @intFromFloat((1.0 - position[1]) * half_h));
        if (size >= 5) ui.fillRect(.{ .x = px - half - 1, .y = py - half - 1, .w = size + 2, .h = size + 2 }, theme.field);
        ui.fillRect(.{ .x = px - half, .y = py - half, .w = size, .h = size }, if (label == 0) theme.class_a else theme.class_b);
    }
}
