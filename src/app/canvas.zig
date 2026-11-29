//! The drawing canvas: a square grayscale-on-black bitmap that the user
//! paints on with a round brush, and that is downscaled to a 28x28 image for
//! the network.
const std = @import("std");

/// Side length of the canvas in pixels.
pub const size = 280;
/// Side length of the downscaled image.
pub const image_side = 28;
pub const image_size = image_side * image_side;
const scale = size / image_side;
/// Brush radius in canvas pixels. A diameter of two image pixels roughly
/// matches the stroke width of the MNIST digits.
const brush_radius = scale;

/// Pixel values in ARGB8888 format, ready to be uploaded to a texture.
pub const ink: u32 = 0xFFFFFFFF;
pub const background: u32 = 0xFF000000;

pub const Canvas = struct {
    pixels: [size * size]u32,
    /// Set whenever the pixels change; cleared by whoever consumes the change.
    dirty: bool,

    pub fn init(self: *Canvas) void {
        self.clear();
    }

    pub fn clear(self: *Canvas) void {
        @memset(&self.pixels, background);
        self.dirty = true;
    }

    /// Paints a filled circle centered on (cx, cy). Coordinates outside the
    /// canvas are allowed; the circle is clipped.
    pub fn stamp(self: *Canvas, cx: i32, cy: i32) void {
        var dy: i32 = -brush_radius;
        while (dy <= brush_radius) : (dy += 1) {
            var dx: i32 = -brush_radius;
            while (dx <= brush_radius) : (dx += 1) {
                if (dx * dx + dy * dy > brush_radius * brush_radius) continue;
                const px = cx + dx;
                const py = cy + dy;
                if (px < 0 or px >= size or py < 0 or py >= size) continue;
                self.pixels[@as(usize, @intCast(py)) * size + @as(usize, @intCast(px))] = ink;
            }
        }
        self.dirty = true;
    }

    /// Paints a continuous stroke between two points, so that fast mouse
    /// movement does not leave gaps.
    pub fn stroke(self: *Canvas, x0: i32, y0: i32, x1: i32, y1: i32) void {
        const steps: i32 = @intCast(@max(@abs(x1 - x0), @abs(y1 - y0)));
        if (steps == 0) {
            self.stamp(x0, y0);
            return;
        }
        var i: i32 = 0;
        while (i <= steps) : (i += 1) {
            self.stamp(x0 + @divTrunc((x1 - x0) * i, steps), y0 + @divTrunc((y1 - y0) * i, steps));
        }
    }

    pub fn isBlank(self: *const Canvas) bool {
        for (self.pixels) |p| {
            if (p != background) return false;
        }
        return true;
    }

    /// Downscales to 28x28 by averaging each block of pixels. The result is
    /// a white digit on a black background, like MNIST.
    pub fn downscale(self: *const Canvas, out: *[image_size]u8) void {
        for (0..image_side) |row| {
            for (0..image_side) |col| {
                var sum: u32 = 0;
                for (0..scale) |dy| {
                    for (0..scale) |dx| {
                        sum += self.pixels[(row * scale + dy) * size + col * scale + dx] & 0xFF;
                    }
                }
                out[row * image_side + col] = @intCast(sum / (scale * scale));
            }
        }
    }
};

const testing = std.testing;

test "new canvas is blank and downscales to zeros" {
    const canvas = try testing.allocator.create(Canvas);
    defer testing.allocator.destroy(canvas);
    canvas.init();

    try testing.expect(canvas.isBlank());
    var image: [image_size]u8 = undefined;
    canvas.downscale(&image);
    for (image) |p| try testing.expectEqual(@as(u8, 0), p);
}

test "stamp paints around the point and clips at the edges" {
    const canvas = try testing.allocator.create(Canvas);
    defer testing.allocator.destroy(canvas);
    canvas.init();
    canvas.dirty = false;

    canvas.stamp(140, 140);
    try testing.expect(canvas.dirty);
    try testing.expectEqual(ink, canvas.pixels[140 * size + 140]);
    try testing.expectEqual(ink, canvas.pixels[140 * size + 140 + brush_radius]);
    try testing.expectEqual(background, canvas.pixels[140 * size + 140 + brush_radius + 1]);

    // Must not crash or wrap around.
    canvas.stamp(-3, -3);
    canvas.stamp(size + 3, size + 3);
    try testing.expectEqual(ink, canvas.pixels[0]);
    try testing.expectEqual(ink, canvas.pixels[size * size - 1]);
}

test "stroke leaves no gaps" {
    const canvas = try testing.allocator.create(Canvas);
    defer testing.allocator.destroy(canvas);
    canvas.init();

    canvas.stroke(20, 140, 260, 140);
    var x: usize = 20;
    while (x <= 260) : (x += 1) {
        try testing.expectEqual(ink, canvas.pixels[140 * size + x]);
    }

    var image: [image_size]u8 = undefined;
    canvas.downscale(&image);
    try testing.expectEqual(@as(u8, 255), image[14 * image_side + 14]);
    try testing.expectEqual(@as(u8, 0), image[2 * image_side + 14]);

    canvas.clear();
    try testing.expect(canvas.isBlank());
}
