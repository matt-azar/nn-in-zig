//! The loss surface of a small network: the loss as a function of the
//! weights, shown on a two-dimensional slice through the (much higher
//! dimensional) space of all weights.
//!
//! The slice passes through the weights the network started with and the
//! weights it has now. Its first axis is the straight line between them, with
//! the start at -1 and the current weights at 0; its second axis is a random
//! direction at right angles to the first, of the same length. The path
//! training actually took is projected onto the slice.
const std = @import("std");
const nn = @import("nn");
const Network = nn.Network;
const points_mod = @import("data").points;
const Points = points_mod.Points;

/// Grid points per side. The grid is laid out so that the start and the
/// current weights fall exactly on grid points.
pub const resolution = 33;
pub const u_min: f32 = -1.5;
pub const u_max: f32 = 0.5;
pub const v_min: f32 = -1.0;
pub const v_max: f32 = 1.0;
pub const start_column = 8;
pub const center_column = 24;
pub const center_row = 16;

const max_history = 256;
/// Upper bound on the number of values kept for the path.
const history_budget = 2_000_000;

/// A predicted training step, as seen on a slice.
pub const Step = struct {
    /// Its components along the two axes of the slice, in slice units.
    u: f32 = 0,
    v: f32 = 0,
    /// Its full length in weight space.
    length: f32 = 0,
    /// The size of the gradient it follows: of the loss summed over the
    /// points, with respect to all the weights.
    gradient_size: f32 = 0,
    /// The share of that length that lies within the slice, from 0 to 1.
    /// The rest points in directions the slice does not show.
    in_plane: f32 = 0,
};

pub const LossSurface = struct {
    allocator: std.mem.Allocator,
    /// A copy of the network whose weights are overwritten to probe the loss.
    scratch: Network,
    parameter_count: usize,
    prng: std.Random.DefaultPrng,

    /// The weights at the last `reset`.
    start: []f32,
    /// Two fixed random directions.
    random_a: []f32,
    random_b: []f32,

    /// The slice being computed, a few rows at a time.
    center: []f32,
    axis1: []f32,
    axis2: []f32,
    pending: []f32,
    next_row: usize,
    computing: bool,
    /// The weights have changed since the slice being computed was started.
    stale: bool,

    /// The most recently completed slice: the mean loss at each grid point,
    /// row by row, and the center and axes it was computed for.
    values: []f32,
    shown_center: []f32,
    shown_axis1: []f32,
    shown_axis2: []f32,
    have_values: bool,

    /// Weights recorded during training, oldest first, for drawing the path.
    history: []f32,
    history_capacity: usize,
    history_len: usize,
    /// Only every `history_stride`-th call to `record` is kept.
    history_stride: usize,
    records_until_keep: usize,

    probe: []f32,
    /// Sum of the gradients of the loss at every point, at the center.
    gradient: []f32,

    /// The next training step predicted from the gradient: where one epoch
    /// with the given learning rate would move the weights, to first order.
    /// `pending_step` belongs to the slice being computed, `step` to the
    /// slice shown.
    pending_step: Step,
    step: Step,

    pub fn init(allocator: std.mem.Allocator, net: *const Network, seed: u64) !LossSurface {
        var scratch = try net.clone(allocator);
        errdefer scratch.deinit();
        const count = net.parameterCount();
        const capacity: usize = @min(max_history, history_budget / @max(count, 1));

        var buffers: [10][]f32 = undefined;
        var allocated: usize = 0;
        errdefer for (buffers[0..allocated]) |buffer| allocator.free(buffer);
        const sizes = [buffers.len]usize{
            count, count, count, count,                   count,
            count, count, count, resolution * resolution, resolution * resolution,
        };
        for (sizes, 0..) |size, i| {
            buffers[i] = try allocator.alloc(f32, size);
            allocated = i + 1;
        }
        const history = try allocator.alloc(f32, if (capacity >= 8) capacity * count else 0);
        errdefer allocator.free(history);
        const probe = try allocator.alloc(f32, count);
        errdefer allocator.free(probe);
        const gradient = try allocator.alloc(f32, count);

        var surface: LossSurface = .{
            .allocator = allocator,
            .scratch = scratch,
            .parameter_count = count,
            .prng = std.Random.DefaultPrng.init(seed),
            .start = buffers[0],
            .random_a = buffers[1],
            .random_b = buffers[2],
            .center = buffers[3],
            .axis1 = buffers[4],
            .axis2 = buffers[5],
            .shown_center = buffers[6],
            .shown_axis1 = buffers[7],
            .pending = buffers[8],
            .values = buffers[9],
            .shown_axis2 = undefined,
            .next_row = 0,
            .computing = false,
            .stale = true,
            .have_values = false,
            .history = history,
            .history_capacity = if (capacity >= 8) capacity else 0,
            .history_len = 0,
            .history_stride = 1,
            .records_until_keep = 0,
            .probe = probe,
            .gradient = gradient,
            .pending_step = .{},
            .step = .{},
        };
        surface.shown_axis2 = try allocator.alloc(f32, count);
        surface.reset(net);
        return surface;
    }

    pub fn deinit(self: *LossSurface) void {
        const buffers = [_][]f32{
            self.start,        self.random_a,    self.random_b,    self.center,  self.axis1,  self.axis2,
            self.shown_center, self.shown_axis1, self.shown_axis2, self.pending, self.values, self.history,
            self.probe,        self.gradient,
        };
        for (buffers) |buffer| self.allocator.free(buffer);
        self.scratch.deinit();
    }

    /// Whether `net` has the architecture this surface was created for.
    pub fn fits(self: *const LossSurface, net: *const Network) bool {
        return self.scratch.sameArchitecture(net);
    }

    /// Starts over from the current weights of `net`, which become the start.
    pub fn reset(self: *LossSurface, net: *const Network) void {
        net.getParameters(self.start);
        const random = self.prng.random();
        for (self.random_a) |*value| value.* = random.floatNorm(f32);
        for (self.random_b) |*value| value.* = random.floatNorm(f32);
        self.history_len = 0;
        self.history_stride = 1;
        self.records_until_keep = 0;
        self.have_values = false;
        self.computing = false;
        self.stale = true;
        self.record(net);
    }

    /// Notes that the weights of `net` have changed, and remembers them for
    /// the path.
    pub fn record(self: *LossSurface, net: *const Network) void {
        self.stale = true;
        if (self.history_capacity == 0) return;
        if (self.records_until_keep > 0) {
            self.records_until_keep -= 1;
            return;
        }
        self.records_until_keep = self.history_stride - 1;

        if (self.history_len == self.history_capacity) {
            // Full: keep every other entry and record half as often from now on.
            const n = self.parameter_count;
            var kept: usize = 0;
            var i: usize = 0;
            while (i < self.history_len) : (i += 2) {
                std.mem.copyForwards(f32, self.history[kept * n ..][0..n], self.history[i * n ..][0..n]);
                kept += 1;
            }
            self.history_len = kept;
            self.history_stride *= 2;
            self.records_until_keep = self.history_stride - 1;
        }
        net.getParameters(self.history[self.history_len * self.parameter_count ..][0..self.parameter_count]);
        self.history_len += 1;
    }

    fn dot(a: []const f32, b: []const f32) f32 {
        var sum: f64 = 0;
        for (a, b) |x, y| sum += @as(f64, x) * y;
        return @floatCast(sum);
    }

    /// Chooses the slice through the current weights of `net`.
    /// Predicts the next training step at the center of the slice being
    /// computed. Training visits the points one at a time, each moving the
    /// weights by the learning rate times the gradient of that point's loss;
    /// to first order a whole epoch moves them by the learning rate times
    /// the sum of those gradients.
    fn predictStep(self: *LossSurface, points: *const Points, learning_rate: f32) void {
        @memset(self.gradient, 0);
        for (&points.positions, points.labels) |*input, label| {
            // A gradient step of size 1 from the center changes each weight
            // by minus its gradient.
            self.scratch.setParameters(self.center);
            self.scratch.forward(input, 0.0, .Training);
            self.scratch.backpropagate(input, label, 1.0);
            self.scratch.getParameters(self.probe);
            for (self.gradient, self.center, self.probe) |*g, before, after| g.* += before - after;
        }

        const axis_length_squared = dot(self.axis1, self.axis1);
        const u = -learning_rate * dot(self.gradient, self.axis1) / axis_length_squared;
        const v = -learning_rate * dot(self.gradient, self.axis2) / axis_length_squared;
        const gradient_size = @sqrt(dot(self.gradient, self.gradient));
        const length = learning_rate * gradient_size;
        const within = @sqrt(axis_length_squared) * @sqrt(u * u + v * v);
        self.pending_step = .{
            .u = u,
            .v = v,
            .length = length,
            .gradient_size = gradient_size,
            .in_plane = if (length > 0) @min(within / length, 1.0) else 0,
        };
    }

    fn begin(self: *LossSurface, net: *const Network) void {
        net.getParameters(self.center);

        // First axis: from the start to the current weights. Before any
        // training there is no such line, so a random direction is used.
        for (self.axis1, self.center, self.start) |*a, now, start| a.* = now - start;
        var length = @sqrt(dot(self.axis1, self.axis1));
        const scale = @sqrt(dot(self.center, self.center));
        if (length < 1e-6 * @max(scale, 1.0)) {
            const wanted = 0.5 * @max(scale, 1.0);
            const random_length = @sqrt(dot(self.random_a, self.random_a));
            for (self.axis1, self.random_a) |*a, r| a.* = r * wanted / random_length;
            length = wanted;
        }

        // Second axis: random, made perpendicular to the first and equally long.
        const along = dot(self.random_b, self.axis1) / (length * length);
        for (self.axis2, self.random_b, self.axis1) |*a, r, first| a.* = r - along * first;
        const second_length = @sqrt(dot(self.axis2, self.axis2));
        for (self.axis2) |*a| a.* *= length / @max(second_length, 1e-12);

        self.next_row = 0;
        self.computing = true;
        self.stale = false;
    }

    pub fn coordinateU(column: usize) f32 {
        return u_min + (u_max - u_min) * @as(f32, @floatFromInt(column)) / (resolution - 1);
    }

    /// Row 0 is the top of the picture, where v is largest.
    pub fn coordinateV(row: usize) f32 {
        return v_max - (v_max - v_min) * @as(f32, @floatFromInt(row)) / (resolution - 1);
    }

    /// The mean loss over `points` with the weights at (u, v) of the slice
    /// being computed.
    fn lossAt(self: *LossSurface, points: *const Points, u: f32, v: f32) f32 {
        for (self.probe, self.center, self.axis1, self.axis2) |*p, center, a1, a2| p.* = center + u * a1 + v * a2;
        self.scratch.setParameters(self.probe);
        var total: f32 = 0;
        for (&points.positions, points.labels) |*input, label| {
            self.scratch.forward(input, 0.0, .Inference);
            total += self.scratch.cost(label);
        }
        return total / points_mod.point_count;
    }

    /// Computes up to `rows` more rows of the slice, starting a new one from
    /// the current weights of `net` when needed. Returns true when a slice
    /// has just been completed and `values` has changed.
    pub fn advance(self: *LossSurface, net: *const Network, points: *const Points, learning_rate: f32, rows: usize) bool {
        if (!self.computing) {
            if (!self.stale and self.have_values) return false;
            self.begin(net);
            self.predictStep(points, learning_rate);
        }
        var remaining = rows;
        while (remaining > 0 and self.next_row < resolution) : (remaining -= 1) {
            const v = coordinateV(self.next_row);
            for (0..resolution) |column| {
                self.pending[self.next_row * resolution + column] = self.lossAt(points, coordinateU(column), v);
            }
            self.next_row += 1;
        }
        if (self.next_row < resolution) return false;

        // Finished: show it.
        std.mem.swap([]f32, &self.values, &self.pending);
        std.mem.swap([]f32, &self.shown_center, &self.center);
        std.mem.swap([]f32, &self.shown_axis1, &self.axis1);
        std.mem.swap([]f32, &self.shown_axis2, &self.axis2);
        self.step = self.pending_step;
        self.have_values = true;
        self.computing = false;
        return true;
    }

    /// Where a set of weights falls on the slice currently shown.
    fn project(self: *const LossSurface, weights: []const f32) [2]f32 {
        var along1: f64 = 0;
        var along2: f64 = 0;
        for (weights, self.shown_center, self.shown_axis1, self.shown_axis2) |w, center, a1, a2| {
            const offset: f64 = w - center;
            along1 += offset * a1;
            along2 += offset * a2;
        }
        const length_squared: f64 = dot(self.shown_axis1, self.shown_axis1);
        return .{ @floatCast(along1 / length_squared), @floatCast(along2 / length_squared) };
    }

    /// The (u, v) position of the i-th recorded point of the training path.
    pub fn pathPoint(self: *const LossSurface, i: usize) [2]f32 {
        return self.project(self.history[i * self.parameter_count ..][0..self.parameter_count]);
    }

    /// The (u, v) position of the starting weights.
    pub fn startPoint(self: *const LossSurface) [2]f32 {
        return self.project(self.start);
    }

    /// The smallest and largest loss on the slice shown.
    pub fn range(self: *const LossSurface) struct { min: f32, max: f32 } {
        var low = self.values[0];
        var high = self.values[0];
        for (self.values) |value| {
            low = @min(low, value);
            high = @max(high, value);
        }
        return .{ .min = low, .max = high };
    }
};

const testing = std.testing;
const classifier_2d = @import("classifier_2d.zig");

const test_learning_rate: f32 = 0.03;

fn complete(surface: *LossSurface, session: *classifier_2d.Session) void {
    while (!surface.advance(&session.net, &session.points, test_learning_rate, 4)) {}
}

test "the slice contains the starting and the current weights" {
    var session = try classifier_2d.Session.init(testing.allocator, .xor, &.{.{ .size = 8, .activation = .tanh }}, 4, 9);
    defer session.deinit();
    var surface = try LossSurface.init(testing.allocator, &session.net, 1);
    defer surface.deinit();
    const initial_loss = session.loss;

    // Before training, start and current weights coincide at the center.
    complete(&surface, &session);
    try testing.expectApproxEqAbs(initial_loss, surface.values[center_row * resolution + center_column], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.0), surface.startPoint()[0], 1e-4);
    try testing.expect(!surface.advance(&session.net, &session.points, test_learning_rate, 4));

    for (0..150) |_| {
        session.trainEpoch(0.03);
        surface.record(&session.net);
    }
    session.evaluate();
    complete(&surface, &session);

    // The current weights are at (0, 0) and the start at (-1, 0), with the
    // losses the session measured there.
    const at_center = surface.values[center_row * resolution + center_column];
    const at_start = surface.values[center_row * resolution + start_column];
    try testing.expectApproxEqAbs(session.loss, at_center, 1e-4);
    try testing.expectApproxEqAbs(initial_loss, at_start, 1e-4);
    try testing.expect(at_center < at_start);

    const start = surface.startPoint();
    try testing.expectApproxEqAbs(@as(f32, -1.0), start[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 0.0), start[1], 1e-3);

    // The path runs from the start to the current weights.
    try testing.expect(surface.history_len > 2);
    const first = surface.pathPoint(0);
    const last = surface.pathPoint(surface.history_len - 1);
    try testing.expectApproxEqAbs(@as(f32, -1.0), first[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 0.0), last[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 0.0), last[1], 1e-3);

    const bounds = surface.range();
    try testing.expect(bounds.min <= at_center and bounds.max >= at_start);
}

test "the predicted step matches what an epoch of training does" {
    var session = try classifier_2d.Session.init(testing.allocator, .circles, &.{.{ .size = 8, .activation = .tanh }}, 4, 9);
    defer session.deinit();
    var surface = try LossSurface.init(testing.allocator, &session.net, 1);
    defer surface.deinit();

    // Train a little, so that the slice has a direction of travel.
    for (0..20) |_| {
        session.trainEpoch(0.01);
        surface.record(&session.net);
    }
    const learning_rate: f32 = 0.001;
    while (!surface.advance(&session.net, &session.points, learning_rate, 8)) {}
    const predicted = surface.step;
    try testing.expect(predicted.length > 0);
    try testing.expect(predicted.in_plane > 0 and predicted.in_plane <= 1);
    // Early in training the weights keep moving the way they came.
    try testing.expect(predicted.u > 0);

    // One real epoch at the same small learning rate.
    const count = session.net.parameterCount();
    const before = try testing.allocator.alloc(f32, count);
    defer testing.allocator.free(before);
    const after = try testing.allocator.alloc(f32, count);
    defer testing.allocator.free(after);
    session.net.getParameters(before);
    session.trainEpoch(learning_rate);
    session.net.getParameters(after);

    var moved: f64 = 0;
    var along1: f64 = 0;
    for (before, after, surface.shown_axis1) |b, a, axis| {
        const delta: f64 = a - b;
        moved += delta * delta;
        along1 += delta * axis;
    }
    const actual_length: f32 = @floatCast(@sqrt(moved));
    const actual_u: f32 = @floatCast(along1 / LossSurface.dot(surface.shown_axis1, surface.shown_axis1));
    // First-order agreement: within a few percent at this learning rate.
    try testing.expectApproxEqRel(actual_length, predicted.length, 0.05);
    try testing.expectApproxEqRel(actual_u, predicted.u, 0.05);
}

test "the path is thinned when it gets long" {
    var session = try classifier_2d.Session.init(testing.allocator, .xor, &.{.{ .size = 4, .activation = .tanh }}, 4, 9);
    defer session.deinit();
    var surface = try LossSurface.init(testing.allocator, &session.net, 1);
    defer surface.deinit();

    for (0..1000) |_| surface.record(&session.net);
    try testing.expect(surface.history_len <= max_history);
    try testing.expect(surface.history_len >= max_history / 2);
    try testing.expect(surface.history_stride > 1);

    surface.reset(&session.net);
    try testing.expectEqual(@as(usize, 1), surface.history_len);
    try testing.expectEqual(@as(usize, 1), surface.history_stride);
}
