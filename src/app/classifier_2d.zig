//! Training a small network on a two-dimensional classification problem,
//! for watching it learn: the network has two inputs (the x and y of a
//! point) and two outputs (one per class).
const std = @import("std");
const nn = @import("nn");
const Network = nn.Network;
const points_mod = @import("data").points;

pub const Shape = points_mod.Shape;
pub const Points = points_mod.Points;
pub const point_count = points_mod.point_count;
pub const class_count = points_mod.class_count;

/// A network together with the points it is being trained on.
pub const Session = struct {
    points: Points,
    net: Network,
    order: [point_count]u16,
    prng: std.Random.DefaultPrng,
    /// Number of passes over the points so far.
    epoch: u32,
    /// Mean loss over the points during the most recent `trainEpoch`, each
    /// measured just before the step taken for that point.
    training_loss: f32,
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
            .training_loss = 0,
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
        var loss: f32 = 0;
        for (self.order) |index| {
            const input = &self.points.positions[index];
            self.net.forward(input, 0.0, .Training);
            loss += self.net.cost(self.points.labels[index]);
            self.net.backpropagate(input, self.points.labels[index], learning_rate);
        }
        self.training_loss = loss / point_count;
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
};

const testing = std.testing;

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
