//! A plane through the weight space of a network, for drawing its loss as a
//! surface.
//!
//! A network has far more than two weights, so its loss cannot be drawn
//! whole. Here three networks are trained on the same data from different
//! random starting weights, and the loss is looked at on the plane that
//! passes through the three sets of weights they end up with. Every point of
//! the plane is one complete set of weights, and the loss there is the real
//! loss of the network with those weights on the data.
const std = @import("std");
const nn = @import("nn");
const Network = nn.Network;

/// The data a network is trained on: inputs of equal size, each with the
/// class it belongs to.
pub const Samples = struct {
    /// All inputs, one after the other.
    inputs: []const f32,
    labels: []const u8,
    input_size: usize,

    pub fn count(self: Samples) usize {
        return self.labels.len;
    }

    pub fn input(self: Samples, index: usize) []const f32 {
        return self.inputs[index * self.input_size ..][0..self.input_size];
    }
};

/// How the three networks are built and trained.
pub const Recipe = struct {
    input_shape: nn.Shape,
    hidden: []const nn.LayerSpec,
    classes: usize,
    /// Passes over the samples, by stochastic gradient descent.
    epochs: u32,
    learning_rate: f32,
};

pub const solution_count = 3;

/// Trains one network, a part at a time, so that the window stays responsive.
pub const Training = struct {
    net: Network,
    samples: Samples,
    recipe: Recipe,
    order: []u32,
    allocator: std.mem.Allocator,
    prng: std.Random.DefaultPrng,
    epoch: u32 = 0,
    /// The next entry of `order` to train on.
    position: usize = 0,

    pub fn init(allocator: std.mem.Allocator, samples: Samples, recipe: Recipe, seed: u64) !Training {
        var net = try Network.initShaped(allocator, recipe.input_shape, recipe.hidden, recipe.classes, seed);
        errdefer net.deinit();
        net.initializeParameters();
        const order = try allocator.alloc(u32, samples.count());
        for (order, 0..) |*o, i| o.* = @intCast(i);
        var training: Training = .{
            .net = net,
            .samples = samples,
            .recipe = recipe,
            .order = order,
            .allocator = allocator,
            .prng = std.Random.DefaultPrng.init(seed ^ 0x9e3779b97f4a7c15),
        };
        training.prng.random().shuffle(u32, training.order);
        return training;
    }

    /// Frees everything but the network, which the caller takes over.
    pub fn finish(self: *Training) Network {
        self.allocator.free(self.order);
        return self.net;
    }

    pub fn deinit(self: *Training) void {
        self.allocator.free(self.order);
        self.net.deinit();
    }

    pub fn done(self: *const Training) bool {
        return self.epoch >= self.recipe.epochs;
    }

    /// The share of the training that is done, from 0 to 1.
    pub fn progress(self: *const Training) f32 {
        const per_epoch: f32 = @floatFromInt(self.order.len);
        const total = per_epoch * @as(f32, @floatFromInt(self.recipe.epochs));
        return (@as(f32, @floatFromInt(self.epoch)) * per_epoch + @as(f32, @floatFromInt(self.position))) / total;
    }

    /// Trains on up to `sample_budget` more samples.
    pub fn advance(self: *Training, sample_budget: usize) void {
        var remaining = sample_budget;
        while (remaining > 0 and !self.done()) : (remaining -= 1) {
            const index = self.order[self.position];
            const input = self.samples.input(index);
            self.net.forward(input, 0.0, .Training);
            self.net.backpropagate(input, self.samples.labels[index], self.recipe.learning_rate);
            self.position += 1;
            if (self.position == self.order.len) {
                self.position = 0;
                self.epoch += 1;
                self.prng.random().shuffle(u32, self.order);
            }
        }
    }
};

fn dot(a: []const f32, b: []const f32) f32 {
    var total: f64 = 0;
    for (a, b) |x, y| total += @as(f64, x) * y;
    return @floatCast(total);
}

/// The plane through the weights of three trained networks, with the loss
/// of the network at any point of it.
///
/// A point of the plane is given by two coordinates, measured in the same
/// units as the weights, along two directions at right angles to each
/// other. The middle of the three networks is at (0, 0).
pub const WeightPlane = struct {
    allocator: std.mem.Allocator,
    /// The network whose weights are set to a point of the plane.
    net: Network,
    samples: Samples,
    /// The weights at (0, 0), and the two directions, each of length 1.
    origin: []f32,
    axis1: []f32,
    axis2: []f32,
    probe: []f32,
    gradient_sum: []f32,
    /// Where the three trained networks are.
    solutions: [solution_count][2]f32,
    /// The plane is shown from -half_range to half_range in both
    /// coordinates.
    half_range: f32,

    /// Takes over `net`, which must have the architecture of `solutions`
    /// and is used as working space. On failure `net` is left to the caller.
    pub fn init(allocator: std.mem.Allocator, net: Network, samples: Samples, solutions: [solution_count]*const Network) !WeightPlane {
        const count = net.parameterCount();
        var buffers: [5][]f32 = undefined;
        var allocated: usize = 0;
        errdefer for (buffers[0..allocated]) |buffer| allocator.free(buffer);
        for (&buffers) |*buffer| {
            buffer.* = try allocator.alloc(f32, count);
            allocated += 1;
        }
        var plane: WeightPlane = .{
            .allocator = allocator,
            .net = net,
            .samples = samples,
            .origin = buffers[0],
            .axis1 = buffers[1],
            .axis2 = buffers[2],
            .probe = buffers[3],
            .gradient_sum = buffers[4],
            .solutions = undefined,
            .half_range = 1,
        };

        // The middle of the three sets of weights.
        @memset(plane.origin, 0);
        for (solutions) |solution| {
            solution.getParameters(plane.probe);
            for (plane.origin, plane.probe) |*o, value| o.* += value / solution_count;
        }
        // The first direction points from the middle to the first network;
        // the second is the part of the direction to the second network that
        // is at right angles to the first.
        solutions[0].getParameters(plane.axis1);
        for (plane.axis1, plane.origin) |*a, o| a.* -= o;
        const length1 = @sqrt(dot(plane.axis1, plane.axis1));
        if (!(length1 > 1e-6)) return error.DegeneratePlane;
        for (plane.axis1) |*a| a.* /= length1;

        solutions[1].getParameters(plane.axis2);
        for (plane.axis2, plane.origin) |*a, o| a.* -= o;
        const along = dot(plane.axis2, plane.axis1);
        for (plane.axis2, plane.axis1) |*a, first| a.* -= along * first;
        const length2 = @sqrt(dot(plane.axis2, plane.axis2));
        if (!(length2 > 1e-6)) return error.DegeneratePlane;
        for (plane.axis2) |*a| a.* /= length2;

        var farthest: f32 = 0;
        for (solutions, &plane.solutions) |solution, *place| {
            solution.getParameters(plane.probe);
            for (plane.probe, plane.origin) |*value, o| value.* -= o;
            place.* = .{ dot(plane.probe, plane.axis1), dot(plane.probe, plane.axis2) };
            farthest = @max(farthest, @max(@abs(place[0]), @abs(place[1])));
        }
        // Room around the networks, to show the ground between and beyond them.
        plane.half_range = farthest * 1.45;
        return plane;
    }

    pub fn deinit(self: *WeightPlane) void {
        for ([_][]f32{ self.origin, self.axis1, self.axis2, self.probe, self.gradient_sum }) |buffer| self.allocator.free(buffer);
        self.net.deinit();
    }

    /// Gives `net` the weights at the point `w` of the plane.
    pub fn setWeights(self: *WeightPlane, w: [2]f32) void {
        for (self.probe, self.origin, self.axis1, self.axis2) |*value, o, a, b| value.* = o + w[0] * a + w[1] * b;
        self.net.setParameters(self.probe);
    }

    /// The mean loss over the samples of the network with the weights at `w`.
    pub fn loss(self: *WeightPlane, w: [2]f32) f32 {
        self.setWeights(w);
        var total: f64 = 0;
        for (0..self.samples.count()) |i| {
            self.net.forward(self.samples.input(i), 0.0, .Inference);
            total += self.net.cost(self.samples.labels[i]);
        }
        return @floatCast(total / @as(f64, @floatFromInt(self.samples.count())));
    }

    pub const Evaluation = struct {
        loss: f32,
        /// The derivative of the loss with respect to each coordinate.
        gradient: [2]f32,
        /// The share of the samples the network classifies correctly.
        accuracy: f32,
    };

    /// The loss at `w`, and its gradient within the plane: the gradient with
    /// respect to all weights, of which only the part along the plane is kept.
    pub fn evaluate(self: *WeightPlane, w: [2]f32) Evaluation {
        self.setWeights(w);
        @memset(self.gradient_sum, 0);
        var total: f64 = 0;
        var correct: usize = 0;
        for (0..self.samples.count()) |i| {
            const input = self.samples.input(i);
            const label = self.samples.labels[i];
            self.net.forward(input, 0.0, .Inference);
            total += self.net.cost(label);
            if (self.net.predict() == label) correct += 1;
            self.net.computeGradients(label);
            self.net.accumulateGradients(input, self.gradient_sum);
        }
        const count: f32 = @floatFromInt(self.samples.count());
        return .{
            .loss = @floatCast(total / count),
            .gradient = .{ dot(self.gradient_sum, self.axis1) / count, dot(self.gradient_sum, self.axis2) / count },
            .accuracy = @as(f32, @floatFromInt(correct)) / count,
        };
    }
};

/// Trains the three networks one after the other and then lays the plane
/// through them, a part at a time.
pub const Builder = struct {
    allocator: std.mem.Allocator,
    /// The networks are trained on `train_samples`; the loss on the plane is
    /// measured on `shown_samples` (which may be the same, or a part).
    train_samples: Samples,
    shown_samples: Samples,
    recipe: Recipe,
    prng: std.Random.DefaultPrng,
    nets: [solution_count]Network = undefined,
    /// How many of `nets` are trained.
    trained: usize = 0,
    training: ?Training = null,
    plane: ?WeightPlane = null,

    pub fn init(allocator: std.mem.Allocator, train_samples: Samples, shown_samples: Samples, recipe: Recipe, seed: u64) !Builder {
        var builder: Builder = .{
            .allocator = allocator,
            .train_samples = train_samples,
            .shown_samples = shown_samples,
            .recipe = recipe,
            .prng = std.Random.DefaultPrng.init(seed),
        };
        builder.training = try Training.init(allocator, train_samples, recipe, builder.prng.random().int(u64));
        return builder;
    }

    pub fn deinit(self: *Builder) void {
        if (self.training) |*training| training.deinit();
        if (self.plane) |*plane| plane.deinit();
        for (self.nets[0..self.trained]) |*net| net.deinit();
    }

    pub fn done(self: *const Builder) bool {
        return self.plane != null;
    }

    /// The share of the work that is done, from 0 to 1.
    pub fn progress(self: *const Builder) f32 {
        const current: f32 = if (self.training) |*training| training.progress() else 0;
        return (@as(f32, @floatFromInt(self.trained)) + current) / solution_count;
    }

    /// Trains on up to `sample_budget` more samples.
    pub fn advance(self: *Builder, sample_budget: usize) !void {
        if (self.done()) return;
        const training = &self.training.?;
        training.advance(sample_budget);
        if (!training.done()) return;

        self.nets[self.trained] = training.finish();
        self.trained += 1;
        self.training = null;
        if (self.trained < solution_count) {
            self.training = try Training.init(self.allocator, self.train_samples, self.recipe, self.prng.random().int(u64));
            return;
        }

        var scratch = try self.nets[0].clone(self.allocator);
        errdefer scratch.deinit();
        self.plane = try WeightPlane.init(self.allocator, scratch, self.shown_samples, .{ &self.nets[0], &self.nets[1], &self.nets[2] });
    }

    /// Hands over the finished plane, which the caller must `deinit`.
    pub fn takePlane(self: *Builder) ?WeightPlane {
        const plane = self.plane;
        self.plane = null;
        return plane;
    }
};

const points_mod = @import("data").points;

/// The points of a two-dimensional classification problem as samples.
pub fn pointSamples(points: *const points_mod.Points) Samples {
    return .{
        .inputs = @as([*]const f32, @ptrCast(&points.positions))[0 .. points_mod.point_count * 2],
        .labels = &points.labels,
        .input_size = 2,
    };
}

const testing = std.testing;

test "the plane passes through the three networks, and its gradient is right" {
    const points = points_mod.Points.generate(.circles, 3);
    const samples = pointSamples(&points);
    const hidden = [_]nn.LayerSpec{.{ .size = 8, .activation = .tanh }};
    const recipe: Recipe = .{ .input_shape = .flat(2), .hidden = &hidden, .classes = 2, .epochs = 60, .learning_rate = 0.03 };

    var nets: [solution_count]Network = undefined;
    for (&nets, 0..) |*net, i| {
        var training = try Training.init(testing.allocator, samples, recipe, 100 + i);
        try testing.expectEqual(@as(f32, 0), training.progress());
        while (!training.done()) training.advance(1000);
        try testing.expectEqual(@as(f32, 1), training.progress());
        net.* = training.finish();
    }
    defer for (&nets) |*net| net.deinit();

    const scratch = try nets[0].clone(testing.allocator);
    var plane = try WeightPlane.init(testing.allocator, scratch, samples, .{ &nets[0], &nets[1], &nets[2] });
    defer plane.deinit();

    // At the place of each network the plane has that network's weights.
    const expected = try testing.allocator.alloc(f32, nets[0].parameterCount());
    defer testing.allocator.free(expected);
    for (&nets, plane.solutions) |*net, place| {
        try testing.expect(@abs(place[0]) < plane.half_range and @abs(place[1]) < plane.half_range);
        plane.setWeights(place);
        net.getParameters(expected);
        plane.net.getParameters(plane.probe);
        for (expected, plane.probe) |e, actual| try testing.expectApproxEqAbs(e, actual, 1e-4);
        // They were trained, so the loss there is low.
        try testing.expect(plane.loss(place) < 0.4);
    }
    try testing.expectApproxEqAbs(@as(f32, 0), dot(plane.axis1, plane.axis2), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1), dot(plane.axis2, plane.axis2), 1e-5);

    // The gradient agrees with the slope of the loss.
    const w = [2]f32{ 0.3 * plane.half_range, -0.2 * plane.half_range };
    const evaluation = plane.evaluate(w);
    try testing.expectApproxEqAbs(plane.loss(w), evaluation.loss, 1e-5);
    const h = 1e-2;
    for (0..2) |axis| {
        var plus = w;
        var minus = w;
        plus[axis] += h;
        minus[axis] -= h;
        const numeric = (plane.loss(plus) - plane.loss(minus)) / (2.0 * h);
        try testing.expectApproxEqAbs(numeric, evaluation.gradient[axis], 0.02 * @max(1.0, @abs(numeric)));
    }
}
