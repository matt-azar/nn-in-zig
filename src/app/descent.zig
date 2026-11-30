//! Gradient descent on models with exactly two weights.
//!
//! With two weights the loss is a function of two numbers, so it can be
//! drawn completely, as a surface, and the path gradient descent takes lies
//! exactly on that surface. (For a real network the same picture can only be
//! a slice through a space of many more dimensions.)
const std = @import("std");

/// The problems on offer.
pub const Kind = enum {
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

    pub fn label(self: Kind) []const u8 {
        return switch (self) {
            .bowl => "Bowl",
            .ravine => "Ravine",
            .saddle => "Saddle",
        };
    }

    /// The model being fitted, for display.
    pub fn formula(self: Kind) []const u8 {
        return switch (self) {
            .bowl, .ravine => "y = w1 · x + w2",
            .saddle => "y = w2 · tanh(w1 · x)",
        };
    }
};

pub const kinds = [_]Kind{ .bowl, .ravine, .saddle };

pub const sample_count = 24;

/// A model with two weights, the data it is fitted to, and the part of
/// weight space that is shown.
pub const Problem = struct {
    kind: Kind,
    xs: [sample_count]f32,
    ys: [sample_count]f32,
    /// The middle of the region shown, and half its extent, per weight.
    center: [2]f32,
    half_range: [2]f32,
    /// Where descent starts unless the user picks another place.
    start: [2]f32,
    /// A learning rate that shows the problem well.
    default_rate: f32,

    pub fn init(kind: Kind) Problem {
        // The data is fixed, so that the surface is the same every time.
        var prng = std.Random.DefaultPrng.init(0x5eed + @as(u64, @backingInt(kind)));
        const random = prng.random();
        var problem: Problem = switch (kind) {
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
        for (&problem.xs, &problem.ys, 0..) |*x, *y, i| {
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
        return problem;
    }

    /// The mean squared error of the model with weights `w`.
    pub fn loss(self: *const Problem, w: [2]f32) f32 {
        var total: f32 = 0;
        for (self.xs, self.ys) |x, y| {
            const prediction = switch (self.kind) {
                .bowl, .ravine => w[0] * x + w[1],
                .saddle => w[1] * std.math.tanh(w[0] * x),
            };
            const residual = prediction - y;
            total += residual * residual;
        }
        return total / sample_count;
    }

    /// The gradient of `loss`: its derivative with respect to each weight.
    pub fn gradient(self: *const Problem, w: [2]f32) [2]f32 {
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

    /// Weights to coordinates from -1 to 1 across the region shown.
    pub fn toUnit(self: *const Problem, w: [2]f32) [2]f32 {
        return .{
            (w[0] - self.center[0]) / self.half_range[0],
            (w[1] - self.center[1]) / self.half_range[1],
        };
    }

    pub fn fromUnit(self: *const Problem, unit: [2]f32) [2]f32 {
        return .{
            self.center[0] + unit[0] * self.half_range[0],
            self.center[1] + unit[1] * self.half_range[1],
        };
    }
};

/// Grid points per side of the sampled surface.
pub const grid = 41;
const max_path = 2048;

/// A run of gradient descent on a problem, with the surface it runs on.
pub const Descent = struct {
    problem: Problem,
    /// The current weights.
    w: [2]f32,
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

    /// The height of the surface at each grid point, from 0 to 1, row by row.
    /// Row 0 is the largest w2 (the top of a map); column 0 the smallest w1.
    heights: [grid * grid]f32,
    /// The largest loss on the grid, and the scale used to compress heights.
    loss_max: f32,
    loss_scale: f32,

    pub fn init(kind: Kind) Descent {
        var descent: Descent = .{
            .problem = Problem.init(kind),
            .w = undefined,
            .steps = 0,
            .diverged = false,
            .path = undefined,
            .path_len = 0,
            .path_stride = 1,
            .heights = undefined,
            .loss_max = 0,
            .loss_scale = 1,
        };
        descent.sampleSurface();
        descent.restart(descent.problem.start);
        return descent;
    }

    fn sampleSurface(self: *Descent) void {
        var losses: [grid * grid]f32 = undefined;
        self.loss_max = 0;
        for (0..grid) |row| {
            const v = 1.0 - 2.0 * @as(f32, @floatFromInt(row)) / (grid - 1);
            for (0..grid) |column| {
                const u = -1.0 + 2.0 * @as(f32, @floatFromInt(column)) / (grid - 1);
                const value = self.problem.loss(self.problem.fromUnit(.{ u, v }));
                losses[row * grid + column] = value;
                self.loss_max = @max(self.loss_max, value);
            }
        }
        // Heights are compressed, or the steep edges would dwarf the valley
        // floor where everything of interest happens.
        self.loss_scale = @max(self.loss_max * 0.04, 1e-6);
        for (losses, &self.heights) |value, *h| h.* = self.heightOfLoss(value);
    }

    /// The height, from 0 to 1, at which a loss is drawn.
    pub fn heightOfLoss(self: *const Descent, value: f32) f32 {
        const top = @log(1.0 + self.loss_max / self.loss_scale);
        return std.math.clamp(@log(1.0 + @max(value, 0.0) / self.loss_scale) / top, 0.0, 1.0);
    }

    /// The height of the surface above the weights `w`.
    pub fn heightAt(self: *const Descent, w: [2]f32) f32 {
        return self.heightOfLoss(self.problem.loss(w));
    }

    pub fn currentLoss(self: *const Descent) f32 {
        return self.problem.loss(self.w);
    }

    /// Starts over from the weights `start`.
    pub fn restart(self: *Descent, start: [2]f32) void {
        self.w = start;
        self.steps = 0;
        self.diverged = false;
        self.path[0] = start;
        self.path_len = 1;
        self.path_stride = 1;
    }

    /// Where one step with this learning rate would take the weights:
    /// w - rate * gradient.
    pub fn nextWeights(self: *const Descent, learning_rate: f32) [2]f32 {
        const g = self.problem.gradient(self.w);
        return .{ self.w[0] - learning_rate * g[0], self.w[1] - learning_rate * g[1] };
    }

    /// Takes one step of gradient descent.
    pub fn step(self: *Descent, learning_rate: f32) void {
        if (self.diverged) return;
        self.w = self.nextWeights(learning_rate);
        self.steps += 1;

        const unit = self.problem.toUnit(self.w);
        const far = 50.0;
        if (!std.math.isFinite(unit[0]) or !std.math.isFinite(unit[1]) or @abs(unit[0]) > far or @abs(unit[1]) > far) {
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
    for (kinds) |kind| {
        const problem = Problem.init(kind);
        const points = [_][2]f32{ problem.start, problem.center, .{ 0.7, -1.3 }, .{ -2.0, 0.5 } };
        for (points) |w| {
            const analytic = problem.gradient(w);
            const h = 1e-3;
            for (0..2) |axis| {
                var plus = w;
                var minus = w;
                plus[axis] += h;
                minus[axis] -= h;
                const numeric = (problem.loss(plus) - problem.loss(minus)) / (2.0 * h);
                try testing.expectApproxEqAbs(numeric, analytic[axis], 2e-2 * @max(1.0, @abs(numeric)));
            }
        }
    }
}

test "descent reduces the loss and reaches the minimum of the bowl" {
    var descent = Descent.init(.bowl);
    const initial = descent.currentLoss();
    for (0..300) |_| descent.step(descent.problem.default_rate);
    try testing.expect(!descent.diverged);
    try testing.expectEqual(@as(u32, 300), descent.steps);
    try testing.expect(descent.currentLoss() < initial * 0.05);
    // The data was generated from y = 1.2 x + 0.4.
    try testing.expectApproxEqAbs(@as(f32, 1.2), descent.w[0], 0.15);
    try testing.expectApproxEqAbs(@as(f32, 0.4), descent.w[1], 0.15);
    const g = descent.problem.gradient(descent.w);
    try testing.expect(@abs(g[0]) < 1e-3 and @abs(g[1]) < 1e-3);
}

test "every problem converges at its default rate and diverges at a large one" {
    for (kinds) |kind| {
        var descent = Descent.init(kind);
        const initial = descent.currentLoss();
        for (0..3000) |_| descent.step(descent.problem.default_rate);
        errdefer std.debug.print("{s}: loss {d} from {d}\n", .{ kind.label(), descent.currentLoss(), initial });
        try testing.expect(!descent.diverged);
        try testing.expect(descent.currentLoss() < initial * 0.1);

        var wild = Descent.init(kind);
        for (0..3000) |_| wild.step(8.0);
        try testing.expect(wild.diverged or wild.currentLoss() > descent.currentLoss());
    }
}

test "the saddle problem has two minima, and the start decides which is found" {
    var right = Descent.init(.saddle);
    right.restart(.{ 0.3, 2.5 });
    var left = Descent.init(.saddle);
    left.restart(.{ -0.3, -2.5 });
    for (0..3000) |_| {
        right.step(0.1);
        left.step(0.1);
    }
    try testing.expect(right.w[0] > 0.5 and right.w[1] > 0.5);
    try testing.expect(left.w[0] < -0.5 and left.w[1] < -0.5);
    try testing.expectApproxEqAbs(right.currentLoss(), left.currentLoss(), 1e-3);
    // The origin is a stationary point that is not a minimum.
    const at_origin = right.problem.gradient(.{ 0, 0 });
    try testing.expectApproxEqAbs(@as(f32, 0), at_origin[0], 1e-6);
    try testing.expect(right.problem.loss(.{ 0, 0 }) > right.currentLoss());
}

test "heights run from 0 to 1 and follow the loss" {
    for (kinds) |kind| {
        var descent = Descent.init(kind);
        var low: f32 = 1;
        var high: f32 = 0;
        for (descent.heights) |h| {
            low = @min(low, h);
            high = @max(high, h);
        }
        try testing.expect(low >= 0 and low < 0.3);
        try testing.expectApproxEqAbs(@as(f32, 1.0), high, 1e-5);

        const before = descent.heightAt(descent.w);
        for (0..200) |_| descent.step(descent.problem.default_rate);
        try testing.expect(descent.heightAt(descent.w) < before);
    }
}

test "the path records the route and stays bounded" {
    var descent = Descent.init(.bowl);
    try testing.expectEqual(@as(usize, 1), descent.path_len);
    for (0..10) |_| descent.step(0.05);
    try testing.expectEqual(@as(usize, 11), descent.path_len);
    try testing.expectEqual(descent.problem.start, descent.path[0]);
    try testing.expectEqual(descent.w, descent.path[descent.path_len - 1]);

    for (0..20000) |_| descent.step(0.001);
    try testing.expect(descent.path_len <= max_path);
    try testing.expectEqual(descent.w, descent.path[descent.path_len - 1]);

    descent.restart(.{ 0, 0 });
    try testing.expectEqual(@as(usize, 1), descent.path_len);
    try testing.expectEqual(@as(u32, 0), descent.steps);
}
