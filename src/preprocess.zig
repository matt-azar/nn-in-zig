//! Preprocessing for user-drawn digits.
const std = @import("std");

const side = 28;
const size = side * side;

/// Translates the image so that its center of mass sits at the center of the
/// 28x28 field, which is how the MNIST digits were positioned. Without this, a
/// digit drawn off-center looks nothing like the training data.
pub fn centerByMass(image: *[size]u8) void {
    var total: f64 = 0;
    var sum_x: f64 = 0;
    var sum_y: f64 = 0;
    for (0..side) |y| {
        for (0..side) |x| {
            const v: f64 = @floatFromInt(image[y * side + x]);
            total += v;
            sum_x += v * @as(f64, @floatFromInt(x));
            sum_y += v * @as(f64, @floatFromInt(y));
        }
    }
    if (total == 0) return; // blank image

    const center = @as(f64, side - 1) / 2.0;
    const dx: isize = @intFromFloat(@round(center - sum_x / total));
    const dy: isize = @intFromFloat(@round(center - sum_y / total));
    if (dx == 0 and dy == 0) return;

    const source = image.*;
    @memset(image, 0);
    for (0..side) |y| {
        for (0..side) |x| {
            const nx = @as(isize, @intCast(x)) + dx;
            const ny = @as(isize, @intCast(y)) + dy;
            if (nx < 0 or nx >= side or ny < 0 or ny >= side) continue;
            image[@as(usize, @intCast(ny)) * side + @as(usize, @intCast(nx))] = source[y * side + x];
        }
    }
}

test "blank image is unchanged" {
    var image: [size]u8 = @splat(0);
    centerByMass(&image);
    for (image) |p| try std.testing.expectEqual(@as(u8, 0), p);
}

test "off-center blob is moved to the center" {
    var image: [size]u8 = @splat(0);
    // 2x2 blob in the top-left corner.
    image[0] = 255;
    image[1] = 255;
    image[side] = 255;
    image[side + 1] = 255;

    centerByMass(&image);

    var lit: usize = 0;
    for (image) |p| {
        if (p != 0) lit += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), lit);
    for ([_]usize{ 13, 14 }) |y| {
        for ([_]usize{ 13, 14 }) |x| {
            try std.testing.expectEqual(@as(u8, 255), image[y * side + x]);
        }
    }
}
