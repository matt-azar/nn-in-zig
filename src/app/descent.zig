//! A loss that depends on two numbers, drawn as a surface with a path across
//! it.
//!
//! The surface is either the whole loss surface of a model with exactly two
//! weights, on which gradient descent is run step by step, or a plane through
//! the weight space of a real network (see weight_plane.zig). There the two
//! numbers say where on the plane the weights are, and the path is the
//! recorded training of the network, replayed one recording per step.
const std = @import("std");
const WeightPlane = @import("weight_plane.zig").WeightPlane;

/// The models with two weights.
pub const ModelKind = enum {
    /// Fit a line y = w1 * x + w2 to points with x around zero. The loss is
    /// a bowl.
    bowl,
    /// The same line fit to points with x between 0.5 and 2.5. The loss is a
    /// long narrow valley, because the two weights now trade off against
    /// each other.
    ravine,
    /// Fit y = w2 * tanh(w1 * x): a network with one hidden neuron and no
    /// biases. The loss has a saddle at the origin and two equal minima.
    saddle,

    pub fn label(self: ModelKind) []const u8 {
        return switch (self) {
            .bowl => "Bowl",
            .ravine => "Ravine",
            .saddle => "Saddle",
        };
    }

    /// The model being fitted, for display.
    pub fn formula(self: ModelKind) []const u8 {
        return switch (self) {
            .bowl, .ravine => "y = w1 · x + w2",
            .saddle => "y = w2 · tanh(w1 · x)",
        };
    }
};

pub const model_kinds = [_]ModelKind{ .bowl, .ravine, .saddle };

pub const sample_count = 24;

/// A model with two weights, the data it is fitted to, and the part of
/// weight space that is shown.
pub const Model = struct {
    kind: ModelKind,
    xs: [sample_count]f32,
    ys: [sample_count]f32,
    /// The middle of the region shown, and half its extent, per weight.
    center: [2]f32,
    half_range: [2]f32,
    /// Where descent starts unless the user picks another place.
    start: [2]f32,
    /// A learning rate that shows the problem well.
    default_rate: f32,

    pub fn init(kind: ModelKind) Model {
        // The data is fixed, so that the surface is the same every time.
        var prng = std.Random.DefaultPrng.init(0x5eed + @as(u64, @backingInt(kind)));
        const random = prng.random();
        var model: Model = switch (kind) {
            .bowl => .{
                .kind = kind,
                .xs = undefined,
                .ys = undefined,
                .center = .{ 1.0, 0.0 },
                .half_range = .{ 3.0, 3.0 },
                .start = .{ -1.4, 2.4 },
                .default_rate = 0.1,
            },
            .ravine => .{
                .kind = kind,
                .xs = undefined,
                .ys = undefined,
                .center = .{ 1.2, 0.4 },
                .half_range = .{ 2.0, 3.0 },
                .start = .{ 0.75, 2.7 },
                .default_rate = 0.25,
            },
            .saddle => .{
                .kind = kind,
                .xs = undefined,
                .ys = undefined,
                .center = .{ 0.0, 0.0 },
                .half_range = .{ 3.0, 3.0 },
                .start = .{ 0.6, -0.25 },
                .default_rate = 0.1,
            },
        };
        for (&model.xs, &model.ys, 0..) |*x, *y, i| {
            const t = @as(f32, @floatFromInt(i)) / (sample_count - 1);
            const noise = random.floatNorm(f32) * 0.1;
            switch (kind) {
                .bowl => {
                    x.* = -1.0 + 2.0 * t;
                    y.* = 1.2 * x.* + 0.4 + noise;
                },
                .ravine => {
                    x.* = 0.5 + 2.0 * t;
                    y.* = 1.2 * x.* + 0.4 + noise;
                },
                .saddle => {
                    x.* = -2.0 + 4.0 * t;
                    y.* = 1.2 * std.math.tanh(1.5 * x.*) + noise * 0.5;
                },
            }
        }
        return model;
    }

    /// What the model with weights `w` predicts for the input `x`.
    pub fn predict(self: *const Model, w: [2]f32, x: f32) f32 {
        return switch (self.kind) {
            .bowl, .ravine => w[0] * x + w[1],
            .saddle => w[1] * std.math.tanh(w[0] * x),
        };
    }

    /// The mean squared error of the model with weights `w`.
    pub fn loss(self: *const Model, w: [2]f32) f32 {
        var total: f32 = 0;
        for (self.xs, self.ys) |x, y| {
            const residual = self.predict(w, x) - y;
            total += residual * residual;
        }
        return total / sample_count;
    }

    /// The gradient of `loss`: its derivative with respect to each weight.
    pub fn gradient(self: *const Model, w: [2]f32) [2]f32 {
        var g: [2]f32 = .{ 0, 0 };
        for (self.xs, self.ys) |x, y| {
            switch (self.kind) {
                .bowl, .ravine => {
                    const residual = w[0] * x + w[1] - y;
                    g[0] += 2.0 * residual * x;
                    g[1] += 2.0 * residual;
                },
                .saddle => {
                    const hidden = std.math.tanh(w[0] * x);
                    const residual = w[1] * hidden - y;
                    g[0] += 2.0 * residual * w[1] * (1.0 - hidden * hidden) * x;
                    g[1] += 2.0 * residual * hidden;
                },
            }
        }
        return .{ g[0] / sample_count, g[1] / sample_count };
    }
};

/// What is drawn: a loss that depends on two numbers.
pub const Surface = union(enum) {
    /// The loss of a model with two weights.
    model: Model,
    /// The loss of a network whose weights are a point of a plane, with the
    /// recorded training of that network.
    plane: *WeightPlane,

    pub fn loss(self: Surface, w: [2]f32) f32 {
        return switch (self) {
            .model => |*model| model.loss(w),
            .plane => |plane| plane.loss(w),
        };
    }

    /// The middle of the region shown, and half its extent, per coordinate.
    pub fn center(self: Surface) [2]f32 {
        return switch (self) {
            .model => |model| model.center,
            .plane => |plane| plane.center,
        };
    }

    /// Where the path starts: on a model, unless another place is chosen.
    pub fn start(self: Surface) [2]f32 {
        return switch (self) {
            .model => |model| model.start,
            .plane => |plane| plane.places[0],
        };
    }

    pub fn halfRange(self: Surface) [2]f32 {
        return switch (self) {
            .model => |model| model.half_range,
            .plane => |plane| .{ plane.half_range, plane.half_range },
        };
    }
};

/// Grid points per side of the sampled surface.
pub const grid = 41;
const max_path = 2048;

/// How the model or network is doing at one place of the path.
pub const Evaluation = struct {
    loss: f32,
    /// The size of the gradient of the loss: with respect to the two weights
    /// of a model, or all the weights of a network.
    gradient_size: f32,
    /// For a model: the gradient itself.
    gradient: [2]f32 = .{ 0, 0 },
    /// For a network: the share of its data it classifies correctly.
    accuracy: ?f32 = null,
    /// For a network: the loss at the point of the plane nearest to its
    /// weights, which is the height of the surface under it. `loss` is that
    /// of the weights it really had.
    plane_loss: ?f32 = null,
};

/// A path across a surface: gradient descent on a model, or the recorded
/// training of a network.
pub const Descent = struct {
    surface: Surface,
    /// Where the path starts.
    start: [2]f32,
    /// The current weights. For a network: the point of the plane nearest
    /// to the weights of the recording `steps`.
    w: [2]f32,
    /// How the model or network is doing there.
    now: Evaluation,
    steps: u32,
    /// The weights went outside any reasonable range: the learning rate is
    /// too large for this surface.
    diverged: bool,

    /// Where the weights have been, oldest first, including the start and
    /// the current position.
    path: [max_path][2]f32,
    path_len: usize,
    /// Only every `path_stride`-th step is kept once the path is long.
    path_stride: u32,

    /// The loss at each grid point, row by row. Row 0 is the largest second
    /// coordinate (the top of a map); column 0 the smallest first coordinate.
    /// Only the first `rows_sampled` rows are filled in.
    losses: [grid * grid]f32,
    rows_sampled: usize,
    /// Once all rows are sampled: the height of the surface at each grid
    /// point, from 0 to 1, and the smallest and largest loss on the grid.
    heights: [grid * grid]f32,
    loss_min: f32,
    loss_max: f32,
    /// Added to losses before taking their logarithm for the height.
    loss_floor: f32,

    /// A path on `surface` from where it starts by default. The surface
    /// itself still has to be sampled, with `sampleRows`, before its heights
    /// can be used.
    pub fn init(surface: Surface) Descent {
        var descent: Descent = .{
            .surface = surface,
            .start = surface.start(),
            .w = undefined,
            .now = undefined,
            .steps = 0,
            .diverged = false,
            .path = undefined,
            .path_len = 0,
            .path_stride = 1,
            .losses = undefined,
            .rows_sampled = 0,
            .heights = undefined,
            .loss_min = 0,
            .loss_max = 0,
            .loss_floor = 1,
        };
        descent.restart();
        return descent;
    }

    /// Descent on a two-weight model from its default start, fully sampled.
    pub fn initModel(kind: ModelKind) Descent {
        const model = Model.init(kind);
        var descent = init(.{ .model = model });
        descent.sampleRows(grid);
        return descent;
    }

    /// Whether the whole surface has been sampled.
    pub fn ready(self: *const Descent) bool {
        return self.rows_sampled == grid;
    }

    /// Computes the loss on up to `count` more rows of the grid. Sampling a
    /// network's surface takes a while, so it is done a few rows at a time.
    pub fn sampleRows(self: *Descent, count: usize) void {
        if (self.ready()) return;
        const last: usize = @min(self.rows_sampled + count, grid);
        for (self.rows_sampled..last) |row| {
            const v = 1.0 - 2.0 * @as(f32, @floatFromInt(row)) / (grid - 1);
            for (0..grid) |column| {
                const u = -1.0 + 2.0 * @as(f32, @floatFromInt(column)) / (grid - 1);
                self.losses[row * grid + column] = self.surface.loss(self.fromUnit(.{ u, v }));
            }
        }
        self.rows_sampled = last;
        if (!self.ready()) return;

        self.loss_min = std.math.inf(f32);
        self.loss_max = 0;
        for (self.losses) |value| {
            if (!std.math.isFinite(value)) continue;
            self.loss_min = @min(self.loss_min, value);
            self.loss_max = @max(self.loss_max, value);
        }
        // Heights are compressed, or the steep edges would dwarf the valley
        // floors where everything of interest happens.
        const share: f32 = switch (self.surface) {
            .model => 0.04,
            .plane => 0.02,
        };
        self.loss_floor = @max(self.loss_max * share, 1e-6);
        for (self.losses, &self.heights) |value, *h| h.* = self.heightOfLoss(value);
    }

    /// The height, from 0 to 1, at which a loss is drawn: the lowest loss
    /// on the grid at 0, the highest at 1, on a logarithmic scale between.
    pub fn heightOfLoss(self: *const Descent, value: f32) f32 {
        if (!std.math.isFinite(value)) return 1.0;
        const bottom = self.loss_min + self.loss_floor;
        const top = @log((self.loss_max + self.loss_floor) / bottom);
        if (!(top > 0)) return 0.0;
        return std.math.clamp(@log((@max(value, 0.0) + self.loss_floor) / bottom) / top, 0.0, 1.0);
    }

    /// The height of the surface as it is drawn above the weights `w`:
    /// between grid points it is interpolated, and outside the region shown
    /// it is that of the nearest edge. The surface must be `ready`.
    pub fn heightAt(self: *const Descent, w: [2]f32) f32 {
        const unit = self.toUnit(w);
        const cells: f32 = grid - 1;
        const gx = std.math.clamp((unit[0] + 1.0) * 0.5 * cells, 0.0, cells);
        const gy = std.math.clamp((1.0 - unit[1]) * 0.5 * cells, 0.0, cells);
        if (!std.math.isFinite(gx) or !std.math.isFinite(gy)) return 1.0;
        const column: usize = @min(@as(usize, @intFromFloat(gx)), grid - 2);
        const row: usize = @min(@as(usize, @intFromFloat(gy)), grid - 2);
        const fx = gx - @as(f32, @floatFromInt(column));
        const fy = gy - @as(f32, @floatFromInt(row));
        const upper = self.heights[row * grid + column] * (1.0 - fx) + self.heights[row * grid + column + 1] * fx;
        const lower = self.heights[(row + 1) * grid + column] * (1.0 - fx) + self.heights[(row + 1) * grid + column + 1] * fx;
        return upper * (1.0 - fy) + lower * fy;
    }

    /// Weights to coordinates from -1 to 1 across the region shown.
    pub fn toUnit(self: *const Descent, w: [2]f32) [2]f32 {
        const center = self.surface.center();
        const half_range = self.surface.halfRange();
        return .{ (w[0] - center[0]) / half_range[0], (w[1] - center[1]) / half_range[1] };
    }

    pub fn fromUnit(self: *const Descent, unit: [2]f32) [2]f32 {
        const center = self.surface.center();
        const half_range = self.surface.halfRange();
        return .{ center[0] + unit[0] * half_range[0], center[1] + unit[1] * half_range[1] };
    }

    /// How the model or network is doing at the current place.
    fn evaluate(self: *const Descent) Evaluation {
        switch (self.surface) {
            .model => |*model| {
                const gradient = model.gradient(self.w);
                return .{
                    .loss = model.loss(self.w),
                    .gradient_size = @sqrt(gradient[0] * gradient[0] + gradient[1] * gradient[1]),
                    .gradient = gradient,
                };
            },
            .plane => |plane| {
                const result = plane.evaluateRecording(self.steps);
                return .{
                    .loss = result.loss,
                    .gradient_size = result.gradient_size,
                    .accuracy = result.accuracy,
                    .plane_loss = plane.loss(self.w),
                };
            },
        }
    }

    /// Starts over from `start`.
    pub fn restart(self: *Descent) void {
        self.w = self.start;
        self.steps = 0;
        self.diverged = false;
        self.path[0] = self.start;
        self.path_len = 1;
        self.path_stride = 1;
        self.now = self.evaluate();
    }

    /// Starts descent on a model over from the weights `start`. (The
    /// training of a network was recorded, and starts where it started.)
    pub fn restartFrom(self: *Descent, start: [2]f32) void {
        std.debug.assert(self.surface == .model);
        self.start = start;
        self.restart();
    }

    /// Whether the path has come to its end, which only a recorded training
    /// has.
    pub fn finished(self: *const Descent) bool {
        return switch (self.surface) {
            .model => false,
            .plane => |plane| self.steps + 1 >= plane.run.count,
        };
    }

    /// Where the next step leads, or null if there is none. On a model it is
    /// a step of gradient descent with this learning rate, to
    /// w - rate * gradient. For a network it is the next recording of its
    /// training, which had its own learning rate.
    pub fn next(self: *const Descent, learning_rate: f32) ?[2]f32 {
        if (self.diverged or self.finished()) return null;
        switch (self.surface) {
            .model => {
                const g = self.now.gradient;
                return .{ self.w[0] - learning_rate * g[0], self.w[1] - learning_rate * g[1] };
            },
            .plane => |plane| return plane.places[self.steps + 1],
        }
    }

    /// Takes one step: see `next`.
    pub fn step(self: *Descent, learning_rate: f32) void {
        const next_weights = self.next(learning_rate) orelse return;
        self.steps += 1;

        const unit = self.toUnit(next_weights);
        const far = 50.0;
        if (!std.math.isFinite(unit[0]) or !std.math.isFinite(unit[1]) or @abs(unit[0]) > far or @abs(unit[1]) > far) {
            self.diverged = true;
            return;
        }
        self.w = next_weights;
        self.now = self.evaluate();
        if (!std.math.isFinite(self.now.loss)) {
            self.diverged = true;
            return;
        }

        if (self.steps % self.path_stride != 0) {
            // Between kept points, the end of the path follows the weights.
            self.path[self.path_len - 1] = self.w;
            return;
        }
        if (self.path_len == max_path) {
            // Full: keep every other point and record half as often.
            var kept: usize = 0;
            var i: usize = 0;
            while (i < self.path_len) : (i += 2) {
                self.path[kept] = self.path[i];
                kept += 1;
            }
            self.path_len = kept;
            self.path_stride *= 2;
        }
        self.path[self.path_len] = self.w;
        self.path_len += 1;
    }
};

const testing = std.testing;

test "the gradient matches a numerical derivative" {
    for (model_kinds) |kind| {
        const model = Model.init(kind);
        const points = [_][2]f32{ model.start, model.center, .{ 0.7, -1.3 }, .{ -2.0, 0.5 } };
        for (points) |w| {
            const analytic = model.gradient(w);
            const h = 1e-3;
            for (0..2) |axis| {
                var plus = w;
                var minus = w;
                plus[axis] += h;
                minus[axis] -= h;
                const numeric = (model.loss(plus) - model.loss(minus)) / (2.0 * h);
                try testing.expectApproxEqAbs(numeric, analytic[axis], 2e-2 * @max(1.0, @abs(numeric)));
            }
        }
    }
}

test "descent reduces the loss and reaches the minimum of the bowl" {
    var descent = Descent.initModel(.bowl);
    const rate = descent.surface.model.default_rate;
    const initial = descent.now.loss;
    for (0..300) |_| descent.step(rate);
    try testing.expect(!descent.diverged);
    try testing.expectEqual(@as(u32, 300), descent.steps);
    try testing.expect(descent.now.loss < initial * 0.05);
    try testing.expectEqual(descent.surface.loss(descent.w), descent.now.loss);
    // The data was generated from y = 1.2 x + 0.4.
    try testing.expectApproxEqAbs(@as(f32, 1.2), descent.w[0], 0.15);
    try testing.expectApproxEqAbs(@as(f32, 0.4), descent.w[1], 0.15);
    try testing.expect(@abs(descent.now.gradient[0]) < 1e-3 and @abs(descent.now.gradient[1]) < 1e-3);
    try testing.expect(descent.now.gradient_size < 2e-3);
    try testing.expect(!descent.finished());
    try testing.expectApproxEqAbs(@as(f32, 0.88), descent.surface.model.predict(descent.w, 0.4), 0.15);
}

test "every model converges at its default rate and diverges at a large one" {
    for (model_kinds) |kind| {
        var descent = Descent.initModel(kind);
        const rate = descent.surface.model.default_rate;
        const initial = descent.now.loss;
        for (0..3000) |_| descent.step(rate);
        errdefer std.debug.print("{s}: loss {d} from {d}\n", .{ kind.label(), descent.now.loss, initial });
        try testing.expect(!descent.diverged);
        try testing.expect(descent.now.loss < initial * 0.1);

        var wild = Descent.initModel(kind);
        for (0..3000) |_| wild.step(8.0);
        try testing.expect(wild.diverged or wild.now.loss > descent.now.loss);
    }
}

test "the saddle model has two minima, and the start decides which is found" {
    var right = Descent.initModel(.saddle);
    right.restartFrom(.{ 0.3, 2.5 });
    var left = Descent.initModel(.saddle);
    left.restartFrom(.{ -0.3, -2.5 });
    for (0..3000) |_| {
        right.step(0.1);
        left.step(0.1);
    }
    try testing.expect(right.w[0] > 0.5 and right.w[1] > 0.5);
    try testing.expect(left.w[0] < -0.5 and left.w[1] < -0.5);
    try testing.expectApproxEqAbs(right.now.loss, left.now.loss, 1e-3);
    // The origin is a stationary point that is not a minimum.
    const saddle = &right.surface.model;
    for (saddle.gradient(.{ 0, 0 })) |slope| try testing.expectApproxEqAbs(@as(f32, 0), slope, 1e-6);
    try testing.expect(saddle.loss(.{ 0, 0 }) > right.now.loss);
}

test "heights run from 0 to 1 and follow the loss" {
    for (model_kinds) |kind| {
        var descent = Descent.initModel(kind);
        try testing.expect(descent.ready());
        var low: f32 = 1;
        var high: f32 = 0;
        for (descent.heights) |h| {
            low = @min(low, h);
            high = @max(high, h);
        }
        try testing.expectApproxEqAbs(@as(f32, 0.0), low, 1e-5);
        try testing.expectApproxEqAbs(@as(f32, 1.0), high, 1e-5);

        // At a grid point the interpolated height is that of the grid.
        const corner = descent.fromUnit(.{ -1, 1 });
        try testing.expectApproxEqAbs(descent.heights[0], descent.heightAt(corner), 1e-5);
        try testing.expectApproxEqAbs(descent.heightOfLoss(descent.surface.loss(corner)), descent.heightAt(corner), 1e-4);

        const before = descent.heightAt(descent.w);
        for (0..200) |_| descent.step(descent.surface.model.default_rate);
        try testing.expect(descent.heightAt(descent.w) < before);
    }
}

test "the surface can be sampled a few rows at a time" {
    const model = Model.init(.ravine);
    var descent = Descent.init(.{ .model = model });
    try testing.expect(!descent.ready());
    descent.sampleRows(10);
    try testing.expectEqual(@as(usize, 10), descent.rows_sampled);
    try testing.expect(!descent.ready());
    descent.sampleRows(1000);
    try testing.expect(descent.ready());
    const whole = Descent.initModel(.ravine);
    try testing.expectEqualSlices(f32, &whole.heights, &descent.heights);
}

test "the path records the route and stays bounded" {
    var descent = Descent.initModel(.bowl);
    const start = descent.surface.model.start;
    try testing.expectEqual(@as(usize, 1), descent.path_len);
    for (0..10) |_| descent.step(0.05);
    try testing.expectEqual(@as(usize, 11), descent.path_len);
    try testing.expectEqual(start, descent.path[0]);
    try testing.expectEqual(descent.w, descent.path[descent.path_len - 1]);

    for (0..20000) |_| descent.step(0.001);
    try testing.expect(descent.path_len <= max_path);
    try testing.expectEqual(descent.w, descent.path[descent.path_len - 1]);

    descent.restartFrom(.{ 0, 0 });
    try testing.expectEqual(@as(usize, 1), descent.path_len);
    try testing.expectEqual(@as(u32, 0), descent.steps);
}

test "the recorded training of a network is replayed across its plane" {
    const weight_plane = @import("weight_plane.zig");
    const points_mod = @import("data").points;
    const nn = @import("nn");
    const points = points_mod.Points.generate(.circles, 3);
    const samples = weight_plane.pointSamples(&points);
    const hidden = [_]nn.LayerSpec{.{ .size = 8, .activation = .tanh }};
    const recipe: weight_plane.Recipe = .{
        .input_shape = .flat(2),
        .hidden = &hidden,
        .classes = 2,
        .epochs = 60,
        .record_interval = points_mod.point_count,
        .learning_rate = 0.03,
    };

    var plane = made: {
        var training = try weight_plane.Training.init(testing.allocator, samples, samples, recipe, 11);
        errdefer training.deinit();
        while (!training.done()) training.advance(5000);
        break :made try training.intoPlane();
    };
    defer plane.deinit();

    var descent = Descent.init(.{ .plane = &plane });
    while (!descent.ready()) descent.sampleRows(7);
    try testing.expect(descent.loss_max > descent.loss_min);

    // It starts at the weights training started from, which are on the
    // plane: there the surface is as high as the loss of the network.
    const initial = descent.now;
    try testing.expectEqual(plane.places[0], descent.w);
    try testing.expectApproxEqAbs(initial.loss, initial.plane_loss.?, 1e-4);
    try testing.expectEqual(plane.places[1], descent.next(0).?);

    // The learning rate given to a step makes no difference.
    const recordings = plane.run.count;
    for (1..recordings) |i| {
        try testing.expect(!descent.finished());
        descent.step(if (i % 2 == 0) 0.0 else 100.0);
        try testing.expectEqual(plane.places[i], descent.w);
    }
    try testing.expect(descent.finished());
    try testing.expect(!descent.diverged);
    try testing.expectEqual(recordings, descent.path_len);
    try testing.expectEqual(@as(?[2]f32, null), descent.next(1.0));
    descent.step(1.0);
    try testing.expectEqual(@as(u32, @intCast(recordings - 1)), descent.steps);

    // It ends at the trained network, which is on the plane too.
    try testing.expectEqual([2]f32{ 0, 0 }, descent.w);
    try testing.expectApproxEqAbs(descent.now.loss, descent.now.plane_loss.?, 1e-4);
    try testing.expect(descent.now.loss < initial.loss);
    try testing.expect(descent.now.accuracy.? > initial.accuracy.?);
    try testing.expect(descent.heightAt(descent.w) < descent.heightAt(descent.start));

    descent.restart();
    try testing.expectEqual(@as(u32, 0), descent.steps);
    try testing.expectEqual(plane.places[0], descent.w);
    try testing.expectEqual(initial.loss, descent.now.loss);
}
