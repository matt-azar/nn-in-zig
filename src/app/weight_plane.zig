//! A plane through the weight space of a network, for drawing its loss as a
//! surface with the route its training took.
//!
//! A network has far more than two weights, so its loss cannot be drawn
//! whole. Here a network is trained once, and its weights are recorded at
//! regular intervals on the way. The loss is then looked at on a plane that
//! contains the weights training started from and the weights it ended with,
//! turned about the line between them so that it holds as much of the route
//! as a plane can. Every point of the plane is one complete set of weights,
//! and the loss there is the real loss of the network with those weights on
//! the data.
//!
//! The route itself does not lie in the plane, apart from its two ends. What
//! is drawn on the plane is its shadow: for each recording, the point of the
//! plane nearest to it.
const std = @import("std");
const nn = @import("nn");
const Network = nn.Network;
const schedule_mod = @import("schedule.zig");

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

/// How the network is built and trained.
pub const Recipe = struct {
    input_shape: nn.Shape,
    hidden: []const nn.LayerSpec,
    classes: usize,
    /// Passes over the samples, by stochastic gradient descent.
    epochs: u32,
    /// The weights are recorded after every this many samples. It must
    /// divide the number of samples trained on in all.
    record_interval: usize,
    learning_rate: f32,
    /// How the learning rate changes, with time counted in recordings.
    schedule: schedule_mod.Schedule = .constant,
};

/// For a schedule that waits for the loss to stop falling: the number of
/// recordings whose losses are averaged.
const plateau_window = 5;

/// The weights of a network at regular intervals of its training.
pub const Run = struct {
    allocator: std.mem.Allocator,
    parameter_count: usize,
    /// The recorded weights, one set after the other. The first set is the
    /// weights training started from.
    weights: []f32,
    /// The learning rate training went on with after each recording.
    rates: []f32,
    /// The number of recordings made so far.
    count: usize = 0,
    /// The number of samples trained on between two recordings, and in one
    /// pass over the data.
    interval: usize,
    epoch_length: usize,

    fn init(allocator: std.mem.Allocator, parameter_count: usize, capacity: usize, interval: usize, epoch_length: usize) !Run {
        const weights = try allocator.alloc(f32, capacity * parameter_count);
        errdefer allocator.free(weights);
        const rates = try allocator.alloc(f32, capacity);
        return .{
            .allocator = allocator,
            .parameter_count = parameter_count,
            .weights = weights,
            .rates = rates,
            .interval = interval,
            .epoch_length = epoch_length,
        };
    }

    pub fn deinit(self: *Run) void {
        self.allocator.free(self.rates);
        self.allocator.free(self.weights);
    }

    pub fn recording(self: *const Run, index: usize) []const f32 {
        std.debug.assert(index < self.count);
        return self.weights[index * self.parameter_count ..][0..self.parameter_count];
    }

    /// How many passes over the data training had made at a recording.
    pub fn epochAt(self: *const Run, index: usize) f32 {
        return @as(f32, @floatFromInt(index * self.interval)) / @as(f32, @floatFromInt(self.epoch_length));
    }

    /// Whether every recording falls on the end of a pass over the data.
    pub fn recordsWholeEpochs(self: *const Run) bool {
        return self.interval % self.epoch_length == 0;
    }
};

/// The mean loss of `net` over `samples`.
fn meanLoss(net: *Network, samples: Samples) f64 {
    var total: f64 = 0;
    for (0..samples.count()) |i| {
        net.forward(samples.input(i), 0.0, .Inference);
        total += net.cost(samples.labels[i]);
    }
    return total / @as(f64, @floatFromInt(samples.count()));
}

/// Trains a network and records its weights on the way, a part at a time, so
/// that the window stays responsive.
pub const Training = struct {
    allocator: std.mem.Allocator,
    net: Network,
    /// The network is trained on `samples`. `shown_samples` (which may be
    /// the same, or a part) are those the loss on the plane is measured on.
    samples: Samples,
    shown_samples: Samples,
    recipe: Recipe,
    order: []u32,
    prng: std.Random.DefaultPrng,
    rate: schedule_mod.Rate,
    /// The learning rate in use.
    learning_rate: f32,
    run: Run,
    epoch: u32 = 0,
    /// The next entry of `order` to train on.
    position: usize = 0,
    samples_since_recording: usize = 0,
    /// The weights stopped being numbers: the learning rate is too large.
    diverged: bool = false,

    pub fn init(allocator: std.mem.Allocator, samples: Samples, shown_samples: Samples, recipe: Recipe, seed: u64) !Training {
        const total = samples.count() * recipe.epochs;
        std.debug.assert(recipe.record_interval > 0 and total > 0 and total % recipe.record_interval == 0);

        var net = try Network.initShaped(allocator, recipe.input_shape, recipe.hidden, recipe.classes, seed);
        errdefer net.deinit();
        net.initializeParameters();
        var run = try Run.init(allocator, net.parameterCount(), total / recipe.record_interval + 1, recipe.record_interval, samples.count());
        errdefer run.deinit();
        const order = try allocator.alloc(u32, samples.count());
        for (order, 0..) |*o, i| o.* = @intCast(i);

        var training: Training = .{
            .allocator = allocator,
            .net = net,
            .samples = samples,
            .shown_samples = shown_samples,
            .recipe = recipe,
            .order = order,
            .prng = std.Random.DefaultPrng.init(seed ^ 0x9e3779b97f4a7c15),
            .rate = .init(recipe.schedule, recipe.learning_rate, 0, plateau_window),
            .learning_rate = recipe.learning_rate,
            .run = run,
        };
        training.prng.random().shuffle(u32, training.order);
        training.record();
        return training;
    }

    pub fn deinit(self: *Training) void {
        self.allocator.free(self.order);
        self.run.deinit();
        self.net.deinit();
    }

    pub fn done(self: *const Training) bool {
        return self.diverged or self.epoch >= self.recipe.epochs;
    }

    /// The share of the training that is done, from 0 to 1.
    pub fn progress(self: *const Training) f32 {
        const per_epoch: f32 = @floatFromInt(self.order.len);
        const total = per_epoch * @as(f32, @floatFromInt(self.recipe.epochs));
        return (@as(f32, @floatFromInt(self.epoch)) * per_epoch + @as(f32, @floatFromInt(self.position))) / total;
    }

    /// Records the weights as they are now, and sets the learning rate that
    /// training goes on with.
    fn record(self: *Training) void {
        const index = self.run.count;
        const weights = self.run.weights[index * self.run.parameter_count ..][0..self.run.parameter_count];
        self.net.getParameters(weights);
        for (weights) |value| {
            if (!std.math.isFinite(value)) {
                self.diverged = true;
                return;
            }
        }
        if (self.rate.schedule == .plateau) self.rate.observe(meanLoss(&self.net, self.shown_samples));
        self.learning_rate = self.rate.at(@floatFromInt(index));
        self.run.rates[index] = self.learning_rate;
        self.run.count = index + 1;
    }

    /// Trains on up to `sample_budget` more samples.
    pub fn advance(self: *Training, sample_budget: usize) void {
        var remaining = sample_budget;
        while (remaining > 0 and !self.done()) : (remaining -= 1) {
            const index = self.order[self.position];
            const input = self.samples.input(index);
            self.net.forward(input, 0.0, .Training);
            self.net.backpropagate(input, self.samples.labels[index], self.learning_rate);
            self.position += 1;
            if (self.position == self.order.len) {
                self.position = 0;
                self.epoch += 1;
                self.prng.random().shuffle(u32, self.order);
            }
            self.samples_since_recording += 1;
            if (self.samples_since_recording == self.recipe.record_interval) {
                self.samples_since_recording = 0;
                self.record();
            }
        }
    }

    /// Lays the plane through the finished run. The plane takes over the
    /// network and the recordings: after success this training must not be
    /// used again, and not be given to `deinit`. After failure it is whole.
    pub fn intoPlane(self: *Training) !WeightPlane {
        std.debug.assert(self.done());
        if (self.diverged) return error.Diverged;
        const plane = try WeightPlane.init(self.allocator, self.net, self.shown_samples, self.run);
        self.allocator.free(self.order);
        return plane;
    }
};

fn dot(a: []const f32, b: []const f32) f64 {
    var total: f64 = 0;
    for (a, b) |x, y| total += @as(f64, x) * y;
    return total;
}

/// The product of `direction` with the weights `weights` as seen from
/// `origin`.
fn offsetDot(weights: []const f32, origin: []const f32, direction: []const f32) f64 {
    var total: f64 = 0;
    for (weights, origin, direction) |w, o, d| total += @as(f64, w - o) * d;
    return total;
}

/// Takes out of `vector` its part along `axis`, which has length 1, and
/// gives it length 1. Returns false if nothing is left of it.
fn straighten(vector: []f32, axis: []const f32) bool {
    // Twice: if nearly all of the vector lies along the axis, what the
    // first pass leaves is mostly rounding error, and not at right angles.
    for (0..2) |_| {
        const along: f32 = @floatCast(dot(vector, axis));
        for (vector, axis) |*v, a| v.* -= along * a;
    }
    const length: f32 = @floatCast(@sqrt(dot(vector, vector)));
    if (!(length > 0) or !std.math.isFinite(length)) return false;
    for (vector) |*v| v.* /= length;
    return true;
}

/// Finds the direction at right angles to `axis1` in which the recordings
/// of `run` stray farthest from the line through the last of them along
/// `axis1`. It is the first principal component of what is left of the
/// recordings, seen from the last, once their part along `axis1` is taken
/// out, and it is found by power iteration. `sum` is working space. Returns
/// false if the recordings do not leave that line.
fn widestDeviation(run: *const Run, axis1: []const f32, axis2: []f32, sum: []f32) bool {
    const end = run.recording(run.count - 1);

    // Start from the recording farthest from the line.
    var farthest: usize = 0;
    var farthest_distance: f64 = 0;
    for (0..run.count - 1) |i| {
        const weights = run.recording(i);
        var squared: f64 = 0;
        for (weights, end) |w, e| squared += @as(f64, w - e) * (w - e);
        const along = offsetDot(weights, end, axis1);
        const distance = squared - along * along;
        if (distance > farthest_distance) {
            farthest_distance = distance;
            farthest = i;
        }
    }
    for (axis2, run.recording(farthest), end) |*a, w, e| a.* = w - e;
    if (!straighten(axis2, axis1)) return false;

    const iterations = 24;
    for (0..iterations) |_| {
        @memset(sum, 0);
        for (0..run.count - 1) |i| {
            const weights = run.recording(i);
            const along: f32 = @floatCast(offsetDot(weights, end, axis2));
            for (sum, weights, end) |*s, w, e| s.* += along * (w - e);
        }
        if (!straighten(sum, axis1)) return false;
        @memcpy(axis2, sum);
    }

    // Of the two ways the direction can point, the one most of the route
    // lies on.
    var side: f64 = 0;
    for (0..run.count - 1) |i| side += offsetDot(run.recording(i), end, axis2);
    if (side < 0) {
        for (axis2) |*a| a.* = -a.*;
    }
    return true;
}

/// A plane that holds the start and the end of a training run, with the
/// loss of the network at any point of it.
///
/// A point of the plane is given by two coordinates, measured in the same
/// units as the weights, along two directions at right angles to each
/// other. The weights training ended with are at (0, 0), and those it
/// started from on the first axis, at a negative coordinate.
pub const WeightPlane = struct {
    allocator: std.mem.Allocator,
    /// The network whose weights are set to a point of the plane or to a
    /// recording.
    net: Network,
    samples: Samples,
    run: Run,
    /// The two directions, each of length 1.
    axis1: []f32,
    axis2: []f32,
    probe: []f32,
    /// The gradients of the loss at every sample, added up by `evaluateRecording`.
    gradient_sum: []f32,
    /// For each recording, the point of the plane nearest to it.
    places: [][2]f32,
    /// The share of the route, from 0 to 1, that the plane holds: of the
    /// squared distances of the recordings from the end, the part that lies
    /// along the plane.
    held: f32,
    /// The plane is shown around `center`, `half_range` to each side in
    /// both coordinates.
    center: [2]f32,
    half_range: f32,

    /// Takes over `net`, which the recordings of `run` were made of and
    /// which is used as working space, and `run`, which must hold at least
    /// two recordings. On failure both are left to the caller.
    pub fn init(allocator: std.mem.Allocator, net: Network, samples: Samples, run: Run) !WeightPlane {
        const count = net.parameterCount();
        std.debug.assert(run.parameter_count == count and run.count >= 2);
        var buffers: [4][]f32 = undefined;
        var allocated: usize = 0;
        errdefer for (buffers[0..allocated]) |buffer| allocator.free(buffer);
        for (&buffers) |*buffer| {
            buffer.* = try allocator.alloc(f32, count);
            allocated += 1;
        }
        const places = try allocator.alloc([2]f32, run.count);
        errdefer allocator.free(places);
        var plane: WeightPlane = .{
            .allocator = allocator,
            .net = net,
            .samples = samples,
            .run = run,
            .axis1 = buffers[0],
            .axis2 = buffers[1],
            .probe = buffers[2],
            .gradient_sum = buffers[3],
            .places = places,
            .held = 0,
            .center = .{ 0, 0 },
            .half_range = 1,
        };

        // The first direction points from the start to the end.
        const start = run.recording(0);
        const end = run.recording(run.count - 1);
        for (plane.axis1, end, start) |*a, e, s| a.* = e - s;
        const length: f32 = @floatCast(@sqrt(dot(plane.axis1, plane.axis1)));
        if (!(length > 1e-6) or !std.math.isFinite(length)) return error.DegeneratePlane;
        for (plane.axis1) |*a| a.* /= length;
        if (!widestDeviation(&run, plane.axis1, plane.axis2, plane.probe)) {
            // The route is a straight line, which every plane through it
            // holds whole: any second direction will do.
            var prng = std.Random.DefaultPrng.init(count);
            for (plane.axis2) |*a| a.* = prng.random().floatNorm(f32);
            if (!straighten(plane.axis2, plane.axis1)) return error.DegeneratePlane;
        }

        var low = [2]f32{ 0, 0 };
        var high = [2]f32{ 0, 0 };
        var within: f64 = 0;
        var whole: f64 = 0;
        for (plane.places, 0..) |*place, i| {
            const weights = run.recording(i);
            place.* = .{ @floatCast(offsetDot(weights, end, plane.axis1)), @floatCast(offsetDot(weights, end, plane.axis2)) };
            for (0..2) |axis| {
                low[axis] = @min(low[axis], place[axis]);
                high[axis] = @max(high[axis], place[axis]);
            }
            within += @as(f64, place[0]) * place[0] + @as(f64, place[1]) * place[1];
            for (weights, end) |w, e| whole += @as(f64, w - e) * (w - e);
        }
        plane.held = @floatCast(@min(within / whole, 1.0));
        // Room around the route, to show the ground beside and beyond it.
        plane.center = .{ (low[0] + high[0]) * 0.5, (low[1] + high[1]) * 0.5 };
        plane.half_range = 0.5 * @max(high[0] - low[0], high[1] - low[1]) * 1.35;
        return plane;
    }

    pub fn deinit(self: *WeightPlane) void {
        self.allocator.free(self.places);
        for ([_][]f32{ self.axis1, self.axis2, self.probe, self.gradient_sum }) |buffer| self.allocator.free(buffer);
        self.run.deinit();
        self.net.deinit();
    }

    /// Gives `net` the weights at the point `w` of the plane.
    pub fn setWeights(self: *WeightPlane, w: [2]f32) void {
        const end = self.run.recording(self.run.count - 1);
        for (self.probe, end, self.axis1, self.axis2) |*value, e, a, b| value.* = e + w[0] * a + w[1] * b;
        self.net.setParameters(self.probe);
    }

    /// Gives `net` the weights of a recording.
    pub fn loadRecording(self: *WeightPlane, index: usize) void {
        self.net.setParameters(self.run.recording(index));
    }

    /// The mean loss over the samples of the network with the weights at `w`.
    pub fn loss(self: *WeightPlane, w: [2]f32) f32 {
        self.setWeights(w);
        return @floatCast(meanLoss(&self.net, self.samples));
    }

    pub const Evaluation = struct {
        loss: f32,
        /// The size of the gradient of the loss with respect to all the
        /// weights.
        gradient_size: f32,
        /// The share of the samples the network classifies correctly.
        accuracy: f32,
    };

    /// How the network did at a recording: with the weights it really had,
    /// which are not those of the plane.
    pub fn evaluateRecording(self: *WeightPlane, index: usize) Evaluation {
        self.loadRecording(index);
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
        const count: f64 = @floatFromInt(self.samples.count());
        return .{
            .loss = @floatCast(total / count),
            .gradient_size = @floatCast(@sqrt(dot(self.gradient_sum, self.gradient_sum)) / count),
            .accuracy = @floatCast(@as(f64, @floatFromInt(correct)) / count),
        };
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

const test_hidden = [_]nn.LayerSpec{.{ .size = 8, .activation = .tanh }};

fn testRecipe(learning_rate: f32, schedule: schedule_mod.Schedule) Recipe {
    return .{
        .input_shape = .flat(2),
        .hidden = &test_hidden,
        .classes = 2,
        .epochs = 60,
        .record_interval = points_mod.point_count,
        .learning_rate = learning_rate,
        .schedule = schedule,
    };
}

/// Trains to the end and lays the plane.
fn testPlane(samples: Samples, recipe: Recipe, seed: u64) !WeightPlane {
    var training = try Training.init(testing.allocator, samples, samples, recipe, seed);
    errdefer training.deinit();
    try testing.expectEqual(@as(f32, 0), training.progress());
    while (!training.done()) training.advance(1000);
    try testing.expectEqual(@as(f32, 1), training.progress());
    return training.intoPlane();
}

test "the plane holds the start and the end of the run, and most of the route" {
    const points = points_mod.Points.generate(.circles, 3);
    const samples = pointSamples(&points);
    var plane = try testPlane(samples, testRecipe(0.03, .constant), 100);
    defer plane.deinit();

    const run = &plane.run;
    try testing.expectEqual(@as(usize, 61), run.count);
    try testing.expectEqual(run.count, plane.places.len);
    try testing.expect(run.recordsWholeEpochs());
    try testing.expectEqual(@as(f32, 60), run.epochAt(run.count - 1));
    for (run.rates) |rate| try testing.expectEqual(@as(f32, 0.03), rate);

    try testing.expectApproxEqAbs(@as(f64, 1), dot(plane.axis1, plane.axis1), 1e-5);
    try testing.expectApproxEqAbs(@as(f64, 1), dot(plane.axis2, plane.axis2), 1e-5);
    try testing.expectApproxEqAbs(@as(f64, 0), dot(plane.axis1, plane.axis2), 1e-5);

    // The start is on the first axis and the end at (0, 0), and at both the
    // plane has the weights of the recording.
    const first = plane.places[0];
    const last = plane.places[run.count - 1];
    try testing.expect(first[0] < -0.1);
    try testing.expectApproxEqAbs(@as(f32, 0), first[1], 1e-4);
    try testing.expectEqual([2]f32{ 0, 0 }, last);
    for ([_]usize{ 0, run.count - 1 }) |index| {
        plane.setWeights(plane.places[index]);
        plane.net.getParameters(plane.probe);
        for (run.recording(index), plane.probe) |expected, actual| try testing.expectApproxEqAbs(expected, actual, 1e-4);
        try testing.expectApproxEqAbs(plane.evaluateRecording(index).loss, plane.loss(plane.places[index]), 1e-4);
    }

    // Training worked, and the route is within the region shown.
    const before = plane.evaluateRecording(0);
    const after = plane.evaluateRecording(run.count - 1);
    try testing.expect(after.loss < 0.4 and after.loss < before.loss);
    try testing.expect(after.accuracy > before.accuracy);
    for (plane.places) |place| {
        try testing.expect(@abs(place[0] - plane.center[0]) < plane.half_range);
        try testing.expect(@abs(place[1] - plane.center[1]) < plane.half_range);
    }

    // The second direction is the best there is: the plane holds more of
    // the route than its first axis alone, and than a plane turned to any
    // other recording.
    try testing.expect(plane.held > 0.5 and plane.held <= 1.0);
    const end = run.recording(run.count - 1);
    var whole: f64 = 0;
    var along_first: f64 = 0;
    for (0..run.count) |i| {
        for (run.recording(i), end) |w, e| whole += @as(f64, w - e) * (w - e);
        along_first += @as(f64, plane.places[i][0]) * plane.places[i][0];
    }
    try testing.expect(plane.held > along_first / whole);
    const other = try testing.allocator.alloc(f32, run.parameter_count);
    defer testing.allocator.free(other);
    for ([_]usize{ 1, run.count / 2, run.count - 2 }) |index| {
        for (other, run.recording(index), end) |*o, w, e| o.* = w - e;
        try testing.expect(straighten(other, plane.axis1));
        var within = along_first;
        for (0..run.count) |i| {
            const across = offsetDot(run.recording(i), end, other);
            within += across * across;
        }
        try testing.expect(plane.held >= within / whole - 1e-3);
    }
}

test "a vector almost along the axis is still brought to right angles with it" {
    var axis: [64]f32 = undefined;
    var vector: [64]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(1);
    const random = prng.random();
    for (&axis) |*a| a.* = random.floatNorm(f32);
    const length: f32 = @floatCast(@sqrt(dot(&axis, &axis)));
    for (&axis) |*a| a.* /= length;
    for (&vector, axis) |*v, a| v.* = 1e6 * a + 0.01 * random.floatNorm(f32);
    try testing.expect(straighten(&vector, &axis));
    try testing.expectApproxEqAbs(@as(f64, 0), dot(&vector, &axis), 1e-5);
    try testing.expectApproxEqAbs(@as(f64, 1), dot(&vector, &vector), 1e-5);

    // Nothing is left of no vector at all.
    @memset(&vector, 0);
    try testing.expect(!straighten(&vector, &axis));
}

test "a route that is a straight line still gets a plane" {
    const points = points_mod.Points.generate(.xor, 5);
    var net = try Network.initShaped(testing.allocator, .flat(2), &test_hidden, 2, 5);
    net.initializeParameters();
    const count = net.parameterCount();
    // The weights jump once and then stay where they are, as they do when
    // a learning rate that is far too large ruins the network at once.
    var run = try Run.init(testing.allocator, count, 3, points_mod.point_count, points_mod.point_count);
    net.getParameters(run.weights[0..count]);
    for (run.weights[count..][0..count], run.weights[0..count], 0..) |*moved, start, i| {
        moved.* = start + 0.5 * @as(f32, @floatFromInt(i % 7));
    }
    @memcpy(run.weights[2 * count ..][0..count], run.weights[count..][0..count]);
    @memset(run.rates, 0.01);
    run.count = 3;

    var plane = WeightPlane.init(testing.allocator, net, pointSamples(&points), run) catch |err| {
        run.deinit();
        net.deinit();
        return err;
    };
    defer plane.deinit();
    try testing.expectApproxEqAbs(@as(f64, 1), dot(plane.axis2, plane.axis2), 1e-5);
    try testing.expectApproxEqAbs(@as(f64, 0), dot(plane.axis1, plane.axis2), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1), plane.held, 1e-5);
    try testing.expect(plane.places[0][0] < -1.0 and plane.half_range > 0);
    for (plane.places) |place| try testing.expectApproxEqAbs(@as(f32, 0), place[1], 1e-3);
    try testing.expectEqual([2]f32{ 0, 0 }, plane.places[1]);
}

test "the gradient at a recording agrees with the slope of the loss" {
    const points = points_mod.Points.generate(.circles, 3);
    const samples = pointSamples(&points);
    var plane = try testPlane(samples, testRecipe(0.03, .constant), 100);
    defer plane.deinit();

    // The start lies in the plane, so the slope of the surface along each
    // axis there is the part of the gradient along that axis.
    const start = plane.places[0];
    const evaluation = plane.evaluateRecording(0);
    const count: f64 = @floatFromInt(samples.count());
    const slopes = [2]f64{ dot(plane.gradient_sum, plane.axis1) / count, dot(plane.gradient_sum, plane.axis2) / count };
    try testing.expect(evaluation.gradient_size >= @sqrt(slopes[0] * slopes[0] + slopes[1] * slopes[1]) - 1e-5);
    const h = 1e-2;
    for (0..2) |axis| {
        var plus = start;
        var minus = start;
        plus[axis] += h;
        minus[axis] -= h;
        const numeric: f64 = (plane.loss(plus) - plane.loss(minus)) / (2.0 * h);
        try testing.expectApproxEqAbs(numeric, slopes[axis], 0.02 * @max(1.0, @abs(numeric)));
    }
}

test "the learning rate follows its schedule, one recording at a time" {
    const points = points_mod.Points.generate(.xor, 5);
    const samples = pointSamples(&points);
    var plane = try testPlane(samples, testRecipe(0.04, .{ .exponential = 0.9 }), 7);
    defer plane.deinit();
    for (plane.run.rates, 0..) |rate, i| {
        try testing.expectApproxEqRel(0.04 * std.math.pow(f32, 0.9, @floatFromInt(i)), rate, 1e-4);
    }

    // On plateau: the rate never rises, and it is only ever halved.
    var waiting = try testPlane(samples, testRecipe(0.04, .{ .plateau = 0.5 }), 7);
    defer waiting.deinit();
    var previous: f32 = 0.04;
    for (waiting.run.rates) |rate| {
        try testing.expect(rate == previous or rate == previous * 0.5);
        previous = rate;
    }
}

test "training that diverges is stopped, and gives no plane" {
    const points = points_mod.Points.generate(.circles, 3);
    const samples = pointSamples(&points);
    var recipe = testRecipe(1e30, .constant);
    recipe.hidden = &.{.{ .size = 8 }};
    var training = try Training.init(testing.allocator, samples, samples, recipe, 100);
    defer training.deinit();
    while (!training.done()) training.advance(1000);
    try testing.expect(training.diverged);
    try testing.expect(training.epoch < recipe.epochs);
    try testing.expectError(error.Diverged, training.intoPlane());
}
