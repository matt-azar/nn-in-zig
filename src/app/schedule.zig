//! Learning rate schedules: how the learning rate changes during training.
//!
//! Time is counted in whatever the training at hand repeats: epochs when a
//! network is trained on a dataset, steps for gradient descent on a surface.
const std = @import("std");

/// A rule for the learning rate. The payload is the one number the rule takes.
pub const Schedule = union(enum) {
    /// The rate stays what it was at the start.
    constant,
    /// The rate is multiplied by this factor after every unit of time.
    exponential: f32,
    /// The rate at time t is the starting rate divided by (1 + k t); this is k.
    inverse_time: f32,
    /// The rate follows half a cosine wave, from the starting rate down to 0,
    /// over this much time, and then starts over. A run of that length ends
    /// just as the rate reaches 0.
    cosine: f32,
    /// The rate is multiplied by this factor whenever the loss stops falling.
    plateau: f32,

    pub const Kind = std.meta.Tag(Schedule);

    /// What training on the MNIST images did before the schedule could be
    /// chosen.
    pub const default: Schedule = .{ .exponential = 0.9 };

    pub const max_inverse_time_k = 100.0;
    pub const max_cosine_period = 100_000.0;

    /// Whether the number of the schedule is one it can work with.
    pub fn valid(self: Schedule) bool {
        return switch (self) {
            .constant => true,
            .exponential => |factor| factor > 0.0 and factor <= 1.0,
            .inverse_time => |k| k >= 0.0 and k <= max_inverse_time_k,
            .cosine => |period| period >= 1.0 and period <= max_cosine_period,
            .plateau => |factor| factor > 0.0 and factor < 1.0,
        };
    }
};

/// For `plateau`: an average of the loss counts as an improvement if it is
/// below this share of the lowest one so far.
pub const plateau_improvement = 0.99;
/// The rate is lowered after this many averages in a row without improvement.
pub const plateau_patience = 2;

/// The learning rate of one training run: follows a schedule from a starting
/// rate. For `plateau` it also has to be told the losses as they come.
pub const Rate = struct {
    schedule: Schedule,
    /// The starting rate. It may be changed during the run; the schedule
    /// then carries on from the new one.
    initial: f32,
    /// The time at which the schedule started.
    origin: f32,
    /// For `plateau`: the number of reported losses that are averaged, each
    /// average then being compared with the lowest one so far.
    plateau_window: u32,

    // State of `plateau`.
    /// What the starting rate has been multiplied by so far.
    scale: f32 = 1.0,
    lowest_average: f64 = std.math.inf(f64),
    averages_without_improvement: u32 = 0,
    window_loss: f64 = 0.0,
    window_count: u32 = 0,

    /// A rate that follows `schedule` from the time `origin` on.
    pub fn init(schedule: Schedule, initial: f32, origin: f32, plateau_window: u32) Rate {
        std.debug.assert(schedule.valid());
        std.debug.assert(plateau_window >= 1);
        return .{ .schedule = schedule, .initial = initial, .origin = origin, .plateau_window = plateau_window };
    }

    /// Brings the rate in line with settings that may have changed during
    /// the run. A new starting rate is taken over as it is; a new schedule
    /// starts from the time `now`.
    pub fn follow(self: *Rate, schedule: Schedule, initial: f32, now: f32) void {
        if (std.meta.eql(schedule, self.schedule)) {
            self.initial = initial;
        } else {
            self.* = .init(schedule, initial, now, self.plateau_window);
        }
    }

    /// The learning rate to use at `time`.
    pub fn at(self: *const Rate, time: f32) f32 {
        const elapsed = @max(time - self.origin, 0.0);
        const whole = @floor(elapsed);
        return switch (self.schedule) {
            .constant => self.initial,
            .exponential => |factor| self.initial * std.math.pow(f32, factor, whole),
            .inverse_time => |k| self.initial / (1.0 + k * whole),
            .cosine => |period| self.initial * 0.5 * (1.0 + @cos(std.math.pi * @mod(elapsed, period) / period)),
            .plateau => self.initial * self.scale,
        };
    }

    /// Reports a loss: of one training sample, one epoch or one step,
    /// whichever the run reports. Only `plateau` uses it.
    pub fn observe(self: *Rate, loss: f64) void {
        const factor = switch (self.schedule) {
            .plateau => |factor| factor,
            else => return,
        };
        self.window_loss += loss;
        self.window_count += 1;
        if (self.window_count < self.plateau_window) return;

        const average = self.window_loss / @as(f64, @floatFromInt(self.plateau_window));
        self.window_loss = 0.0;
        self.window_count = 0;
        if (average < self.lowest_average * plateau_improvement) {
            self.averages_without_improvement = 0;
        } else {
            self.averages_without_improvement += 1;
            if (self.averages_without_improvement >= plateau_patience) {
                self.scale *= factor;
                self.averages_without_improvement = 0;
            }
        }
        self.lowest_average = @min(self.lowest_average, average);
    }
};

/// The number of decimals that shows three significant digits of `value`,
/// for displaying a learning rate.
pub fn significantDecimals(value: f32) usize {
    if (!(value > 0.0) or !std.math.isFinite(value)) return 0;
    const magnitude = @floor(@log10(value));
    return @intFromFloat(std.math.clamp(2.0 - magnitude, 0.0, 12.0));
}

// ---- tests ----

const testing = std.testing;

test "a constant rate does not change" {
    const rate: Rate = .init(.constant, 0.5, 0, 1);
    try testing.expectEqual(@as(f32, 0.5), rate.at(0));
    try testing.expectEqual(@as(f32, 0.5), rate.at(3.999));
}

test "an exponential rate is multiplied by the factor once per unit of time" {
    const rate: Rate = .init(.{ .exponential = 0.5 }, 0.8, 0, 1);
    try testing.expectApproxEqAbs(@as(f32, 0.8), rate.at(0), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.8), rate.at(0.999), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.4), rate.at(1), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.1), rate.at(3.5), 1e-6);
}

test "an inverse time rate divides by 1 + k t" {
    const rate: Rate = .init(.{ .inverse_time = 0.5 }, 0.6, 0, 1);
    try testing.expectApproxEqAbs(@as(f32, 0.6), rate.at(0), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.4), rate.at(1), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.3), rate.at(2), 1e-6);
}

test "a cosine rate falls from the starting rate to zero, then starts over" {
    const rate: Rate = .init(.{ .cosine = 4 }, 0.2, 0, 1);
    try testing.expectApproxEqAbs(@as(f32, 0.2), rate.at(0), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.1), rate.at(2), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.0), rate.at(3.999), 1e-6);
    // It falls slowly at first, then quickly, then slowly again.
    const early = rate.at(0) - rate.at(0.5);
    const middle = rate.at(1.75) - rate.at(2.25);
    try testing.expect(middle > 3.0 * early);

    try testing.expectApproxEqAbs(@as(f32, 0.2), rate.at(4), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.1), rate.at(6), 1e-6);
}

test "a plateau rate is lowered only when the loss stops falling" {
    const window = 50;
    var rate: Rate = .init(.{ .plateau = 0.5 }, 0.4, 0, window);

    // A loss that keeps falling leaves the rate alone.
    var loss: f64 = 1.0;
    for (0..6) |_| {
        for (0..window) |_| rate.observe(loss);
        loss *= 0.9;
    }
    try testing.expectEqual(@as(f32, 0.4), rate.at(0));

    // One average that is no better is tolerated.
    for (0..window) |_| rate.observe(loss * 2.0);
    try testing.expectEqual(@as(f32, 0.4), rate.at(0));

    // A second in a row lowers the rate, once.
    for (0..window) |_| rate.observe(loss * 2.0);
    try testing.expectApproxEqAbs(@as(f32, 0.2), rate.at(0), 1e-6);
    for (0..window) |_| rate.observe(loss * 2.0);
    try testing.expectApproxEqAbs(@as(f32, 0.2), rate.at(0), 1e-6);
    for (0..window) |_| rate.observe(loss * 2.0);
    try testing.expectApproxEqAbs(@as(f32, 0.1), rate.at(0), 1e-6);
}

test "a changed schedule starts when it is chosen, a changed rate carries on" {
    var rate: Rate = .init(.{ .exponential = 0.5 }, 0.8, 0, 1);
    try testing.expectApproxEqAbs(@as(f32, 0.2), rate.at(2), 1e-6);

    // The same schedule with a new starting rate: the decay so far stands.
    rate.follow(.{ .exponential = 0.5 }, 0.4, 2);
    try testing.expectApproxEqAbs(@as(f32, 0.1), rate.at(2), 1e-6);

    // Another schedule: time starts over.
    rate.follow(.{ .exponential = 0.1 }, 0.4, 2);
    try testing.expectApproxEqAbs(@as(f32, 0.4), rate.at(2), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.04), rate.at(3), 1e-6);
}

test "only sensible schedule numbers are valid" {
    try testing.expect(Schedule.default.valid());
    try testing.expect((Schedule{ .exponential = 1.0 }).valid());
    try testing.expect(!(Schedule{ .exponential = 0.0 }).valid());
    try testing.expect(!(Schedule{ .exponential = 1.5 }).valid());
    try testing.expect((Schedule{ .inverse_time = 0.0 }).valid());
    try testing.expect(!(Schedule{ .inverse_time = 1000.0 }).valid());
    try testing.expect((Schedule{ .cosine = 5.0 }).valid());
    try testing.expect(!(Schedule{ .cosine = 0.0 }).valid());
    try testing.expect(!(Schedule{ .plateau = 1.0 }).valid());
    try testing.expect(!(Schedule{ .plateau = std.math.nan(f32) }).valid());
}
