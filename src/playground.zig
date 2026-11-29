//! A small two-dimensional classification problem for watching a network
//! learn: points of two classes in the square [-1, 1] x [-1, 1], and a network
//! with two inputs (x and y) and two outputs (one per class).
const std = @import("std");
const nn = @import("nn.zig");
const Network = nn.Network;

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

/// A network together with the points it is being trained on.
pub const Session = struct {
    points: Points,
    net: Network,
    order: [point_count]u16,
    prng: std.Random.DefaultPrng,
    /// Number of passes over the points so far.
    epoch: u32,
    /// Mean loss and accuracy (in percent) over the points, from the most
    /// recent `evaluate`.
    loss: f32,
    accuracy: f32,

    /// `points_seed` determines where the points are; `seed` determines the
    /// initial weights and the order of training.
    pub fn init(
        allocator: std.mem.Allocator,
        shape: Shape,
        hidden: []const nn.LayerSpec,
        points_seed: u64,
        seed: u64,
    ) !Session {
        var net = try Network.init(allocator, 2, hidden, class_count, seed);
        net.initializeParameters();

        var session: Session = .{
            .points = Points.generate(shape, points_seed),
            .net = net,
            .order = undefined,
            .prng = std.Random.DefaultPrng.init(seed ^ 0x2545f491),
            .epoch = 0,
            .loss = 0,
            .accuracy = 0,
        };
        for (&session.order, 0..) |*o, i| o.* = @intCast(i);
        session.evaluate();
        return session;
    }

    pub fn deinit(self: *Session) void {
        self.net.deinit();
    }

    /// One pass of stochastic gradient descent over all points, in a new
    /// random order.
    pub fn trainEpoch(self: *Session, learning_rate: f32) void {
        self.prng.random().shuffle(u16, &self.order);
        for (self.order) |index| {
            const input = &self.points.positions[index];
            self.net.forward(input, 0.0, .Training);
            self.net.backpropagate(input, self.points.labels[index], learning_rate);
        }
        self.epoch += 1;
    }

    /// Updates `loss` and `accuracy`.
    pub fn evaluate(self: *Session) void {
        var loss: f32 = 0;
        var correct: u32 = 0;
        for (&self.points.positions, self.points.labels) |*input, label| {
            self.net.forward(input, 0.0, .Inference);
            loss += self.net.cost(label);
            if (self.net.predict() == label) correct += 1;
        }
        self.loss = loss / point_count;
        self.accuracy = 100.0 * @as(f32, @floatFromInt(correct)) / point_count;
    }

    /// The probability the network gives class 1 at the point (x, y).
    pub fn probabilityAt(self: *Session, x: f32, y: f32) f32 {
        const input = [2]f32{ x, y };
        self.net.forward(&input, 0.0, .Inference);
        return self.net.output()[1];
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

fn expectLearns(shape: Shape, hidden: []const nn.LayerSpec, learning_rate: f32, epochs: u32, min_accuracy: f32) !void {
    var session = try Session.init(testing.allocator, shape, hidden, 4, 9);
    defer session.deinit();
    const initial_loss = session.loss;
    for (0..epochs) |_| session.trainEpoch(learning_rate);
    session.evaluate();
    errdefer std.debug.print("{s}: accuracy {d:.1}%, loss {d:.3}\n", .{ shape.label(), session.accuracy, session.loss });
    try testing.expectEqual(epochs, session.epoch);
    try testing.expect(session.loss < initial_loss);
    try testing.expect(session.accuracy >= min_accuracy);
}

test "a network without hidden layers cannot solve XOR, one with a hidden layer can" {
    var linear = try Session.init(testing.allocator, .xor, &.{}, 4, 9);
    defer linear.deinit();
    for (0..300) |_| linear.trainEpoch(0.03);
    linear.evaluate();
    try testing.expect(linear.accuracy < 80.0);

    try expectLearns(.xor, &.{.{ .size = 8, .activation = .tanh }}, 0.03, 300, 97.0);
}

test "circles and spiral are learned" {
    try expectLearns(.circles, &.{.{ .size = 8, .activation = .tanh }}, 0.03, 300, 97.0);
    const two_layers = [_]nn.LayerSpec{ .{ .size = 16 }, .{ .size = 16 } };
    try expectLearns(.spiral, &two_layers, 0.01, 500, 97.0);
}
