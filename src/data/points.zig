//! Small two-dimensional classification problems: points of two classes in
//! the square [-1, 1] x [-1, 1].
const std = @import("std");

pub const Shape = enum {
    spiral,
    circles,
    xor,

    pub fn label(self: Shape) []const u8 {
        return switch (self) {
            .spiral => "Spiral",
            .circles => "Circles",
            .xor => "XOR",
        };
    }
};

pub const point_count = 400;
pub const class_count = 2;

pub const Points = struct {
    positions: [point_count][2]f32,
    labels: [point_count]u8,

    /// Generates `point_count` points, half of each class.
    pub fn generate(shape: Shape, seed: u64) Points {
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        var points: Points = undefined;

        for (0..point_count) |i| {
            const class: u8 = @intCast(i % class_count);
            // Position within the class, in [0, 1).
            const t = @as(f32, @floatFromInt(i / class_count)) / @as(f32, point_count / class_count);
            points.labels[i] = class;
            points.positions[i] = switch (shape) {
                .spiral => blk: {
                    // Two arms winding one and a half turns out from the center.
                    const radius = 0.08 + 0.85 * t;
                    const angle = t * 3.0 * std.math.pi + @as(f32, @floatFromInt(class)) * std.math.pi;
                    break :blk .{
                        radius * @cos(angle) + random.floatNorm(f32) * 0.02,
                        radius * @sin(angle) + random.floatNorm(f32) * 0.02,
                    };
                },
                .circles => blk: {
                    // A disc of one class inside a ring of the other.
                    const angle = random.float(f32) * 2.0 * std.math.pi;
                    const radius = if (class == 0)
                        0.38 * @sqrt(random.float(f32))
                    else
                        0.62 + 0.28 * random.float(f32);
                    break :blk .{ radius * @cos(angle), radius * @sin(angle) };
                },
                .xor => blk: {
                    // Opposite quadrants share a class.
                    const x = (0.08 + 0.84 * random.float(f32)) * @as(f32, if (random.boolean()) 1.0 else -1.0);
                    const y_sign: f32 = if ((x > 0) == (class == 0)) 1.0 else -1.0;
                    const y = (0.08 + 0.84 * random.float(f32)) * y_sign;
                    break :blk .{ x, y };
                },
            };
        }
        return points;
    }
};

const testing = std.testing;

test "points are balanced and inside the square" {
    for ([_]Shape{ .spiral, .circles, .xor }) |shape| {
        const points = Points.generate(shape, 1);
        var class_one: usize = 0;
        for (points.positions, points.labels) |position, label| {
            try testing.expect(@abs(position[0]) <= 1.0 and @abs(position[1]) <= 1.0);
            try testing.expect(label < class_count);
            class_one += label;
        }
        try testing.expectEqual(@as(usize, point_count / 2), class_one);
    }
}

test "generation is reproducible" {
    const a = Points.generate(.spiral, 5);
    const b = Points.generate(.spiral, 5);
    const c = Points.generate(.spiral, 6);
    try testing.expectEqualSlices(u8, std.mem.asBytes(&a.positions), std.mem.asBytes(&b.positions));
    try testing.expect(!std.mem.eql(u8, std.mem.asBytes(&a.positions), std.mem.asBytes(&c.positions)));
}
