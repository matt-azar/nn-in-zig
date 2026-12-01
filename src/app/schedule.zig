//! Learning rate schedules: how the learning rate changes over a training run.
const std = @import("std");

/// A rule for the learning rate. The payload is the one number the rule takes.
pub const Schedule = union(enum) {
    /// The rate stays what it was at the start.
    constant,
    /// The rate is multiplied by this factor after every epoch.
    exponential: f32,
    /// The rate at epoch e is the starting rate divided by (1 + k e); this is k.
    inverse_time: f32,
    /// The rate follows half a cosine wave, from the starting rate down to 0
    /// at the end of the run.
    cosine,
    /// The rate is multiplied by this factor whenever the loss stops falling.
    plateau: f32,

    pub const Kind = std.meta.Tag(Schedule);

    /// What the program did before the schedule could be chosen.
    pub const default: Schedule = .{ .exponential = 0.9 };

    pub const max_inverse_time_k = 100.0;

    /// Whether the number of the schedule is one it can work with.
    pub fn valid(self: Schedule) bool {
        return switch (self) {
            .constant, .cosine => true,
            .exponential => |factor| factor > 0.0 and factor <= 1.0,
            .inverse_time => |k| k >= 0.0 and k <= max_inverse_time_k,
            .plateau => |factor| factor > 0.0 and factor < 1.0,
        };
    }
};

/// For `plateau`: the loss is averaged over this many training samples at a
/// time, and each average is compared with the lowest one so far. Averages
/// over fewer samples are too noisy: with 10,000, a network that was still
/// learning had its rate halved a dozen times in eight epochs.
pub const plateau_window = 20_000;
/// An average counts as an improvement if it is below this share of the
/// lowest one so far.
pub const plateau_improvement = 0.99;
/// The rate is lowered after this many averages in a row without improvement.
pub const plateau_patience = 2;

/// Where a training run is.
pub const Position = struct {
    /// Zero-based index of the epoch in progress.
    epoch: u32,
    /// Number of epochs in the run.
    epochs: u32,
    /// Samples processed so far in this epoch.
    sample: usize,
    samples_per_epoch: usize,

    /// The share of the run that is complete, in [0, 1].
    fn fraction(self: Position) f32 {
        const per_epoch: f32 = @floatFromInt(@max(self.samples_per_epoch, 1));
        const total = per_epoch * @as(f32, @floatFromInt(@max(self.epochs, 1)));
        const done = per_epoch * @as(f32, @floatFromInt(self.epoch)) + @as(f32, @floatFromInt(self.sample));
        return @min(done / total, 1.0);
    }
};

/// The learning rate of one training run: follows a schedule from a starting
/// rate. For `plateau` it also has to be told the loss of every sample.
pub const Rate = struct {
    schedule: Schedule,
    initial: f32,

    // State of `plateau`.
    /// What the starting rate has been multiplied by so far.
    scale: f32 = 1.0,
    lowest_average: f64 = std.math.inf(f64),
    averages_without_improvement: u32 = 0,
    window_loss: f64 = 0.0,
    window_samples: u32 = 0,

    pub fn init(schedule: Schedule, initial: f32) Rate {
        std.debug.assert(schedule.valid());
        return .{ .schedule = schedule, .initial = initial };
    }

    /// The learning rate to use at `position`.
    pub fn at(self: *const Rate, position: Position) f32 {
        const epoch: f32 = @floatFromInt(position.epoch);
        return switch (self.schedule) {
            .constant => self.initial,
            .exponential => |factor| self.initial * std.math.pow(f32, factor, epoch),
            .inverse_time => |k| self.initial / (1.0 + k * epoch),
            .cosine => self.initial * 0.5 * (1.0 + @cos(std.math.pi * position.fraction())),
            .plateau => self.initial * self.scale,
        };
    }

    /// Reports the loss of one training sample. Only `plateau` uses it.
    pub fn observe(self: *Rate, loss: f64) void {
        const factor = switch (self.schedule) {
            .plateau => |factor| factor,
            else => return,
        };
        self.window_loss += loss;
        self.window_samples += 1;
        if (self.window_samples < plateau_window) return;

        const average = self.window_loss / plateau_window;
        self.window_loss = 0.0;
        self.window_samples = 0;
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

// ---- tests ----

const testing = std.testing;

fn testPosition(epoch: u32, sample: usize) Position {
    return .{ .epoch = epoch, .epochs = 4, .sample = sample, .samples_per_epoch = 1000 };
}

test "a constant rate does not change" {
    const rate: Rate = .init(.constant, 0.5);
    try testing.expectEqual(@as(f32, 0.5), rate.at(testPosition(0, 0)));
    try testing.expectEqual(@as(f32, 0.5), rate.at(testPosition(3, 999)));
}

test "an exponential rate is multiplied by the factor once per epoch" {
    const rate: Rate = .init(.{ .exponential = 0.5 }, 0.8);
    try testing.expectApproxEqAbs(@as(f32, 0.8), rate.at(testPosition(0, 0)), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.8), rate.at(testPosition(0, 999)), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.4), rate.at(testPosition(1, 0)), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.1), rate.at(testPosition(3, 500)), 1e-6);
}

test "an inverse time rate divides by 1 + k e" {
    const rate: Rate = .init(.{ .inverse_time = 0.5 }, 0.6);
    try testing.expectApproxEqAbs(@as(f32, 0.6), rate.at(testPosition(0, 0)), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.4), rate.at(testPosition(1, 0)), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.3), rate.at(testPosition(2, 0)), 1e-6);
}

test "a cosine rate falls from the starting rate to zero" {
    const rate: Rate = .init(.cosine, 0.2);
    try testing.expectApproxEqAbs(@as(f32, 0.2), rate.at(testPosition(0, 0)), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.1), rate.at(testPosition(2, 0)), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.0), rate.at(testPosition(3, 1000)), 1e-6);
    // It falls slowly at first, then quickly, then slowly again.
    const early = rate.at(testPosition(0, 0)) - rate.at(testPosition(0, 500));
    const middle = rate.at(testPosition(1, 750)) - rate.at(testPosition(2, 250));
    try testing.expect(middle > 3.0 * early);
}

test "a plateau rate is lowered only when the loss stops falling" {
    var rate: Rate = .init(.{ .plateau = 0.5 }, 0.4);
    const anywhere = testPosition(0, 0);

    // A loss that keeps falling leaves the rate alone.
    var loss: f64 = 1.0;
    for (0..6) |_| {
        for (0..plateau_window) |_| rate.observe(loss);
        loss *= 0.9;
    }
    try testing.expectEqual(@as(f32, 0.4), rate.at(anywhere));

    // One average that is no better is tolerated.
    for (0..plateau_window) |_| rate.observe(loss * 2.0);
    try testing.expectEqual(@as(f32, 0.4), rate.at(anywhere));

    // A second in a row lowers the rate, once.
    for (0..plateau_window) |_| rate.observe(loss * 2.0);
    try testing.expectApproxEqAbs(@as(f32, 0.2), rate.at(anywhere), 1e-6);
    for (0..plateau_window) |_| rate.observe(loss * 2.0);
    try testing.expectApproxEqAbs(@as(f32, 0.2), rate.at(anywhere), 1e-6);
    for (0..plateau_window) |_| rate.observe(loss * 2.0);
    try testing.expectApproxEqAbs(@as(f32, 0.1), rate.at(anywhere), 1e-6);
}

test "only sensible schedule numbers are valid" {
    try testing.expect(Schedule.default.valid());
    try testing.expect((Schedule{ .exponential = 1.0 }).valid());
    try testing.expect(!(Schedule{ .exponential = 0.0 }).valid());
    try testing.expect(!(Schedule{ .exponential = 1.5 }).valid());
    try testing.expect((Schedule{ .inverse_time = 0.0 }).valid());
    try testing.expect(!(Schedule{ .inverse_time = 1000.0 }).valid());
    try testing.expect(!(Schedule{ .plateau = 1.0 }).valid());
    try testing.expect(!(Schedule{ .plateau = std.math.nan(f32) }).valid());
}
