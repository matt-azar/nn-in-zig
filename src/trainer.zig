//! Runs training, evaluation and model loading on a background thread so that
//! the user interface stays responsive, and exposes progress to the UI thread.
const std = @import("std");
const Io = std.Io;
const nn = @import("nn.zig");
const Network = nn.Network;
const mnist_loader = @import("mnist_loader.zig");

const Atomic = std.atomic.Value;

pub const Dataset = struct {
    train_images: mnist_loader.Images,
    train_labels: []const u8,
    test_images: mnist_loader.Images,
    test_labels: []const u8,
};

pub const max_epochs = 100;
/// The learning rate is multiplied by this after every epoch.
pub const learning_rate_decay = 0.9;
/// One point of the loss curve is recorded per this many training samples.
pub const samples_per_loss_point = 1000;
pub const max_loss_points = 8192;

// https://en.wikipedia.org/wiki/Dilution_(neural_networks)
// So far, applying dropout has only decreased accuracy.
// Presumably this is because the model/task is too simple for dropout to be beneficial.
const dropout_rate: f64 = 0.0;

pub const Kind = enum { train, load };
pub const Status = enum(u8) { idle, running, succeeded, failed, cancelled };
pub const Phase = enum(u8) { loading, training, evaluating, saving };

pub const Trainer = struct {
    io: Io,
    /// Directory and file name the model is saved to and loaded from.
    dir: Io.Dir,
    model_file: []const u8,
    data: Dataset,

    /// The network being trained or loaded. Only valid for the UI thread to
    /// read after `poll` has returned `.succeeded`.
    net: Network,
    kind: Kind,
    thread: ?std.Thread,

    status: Atomic(Status),
    phase: Atomic(Phase),
    cancel_requested: Atomic(bool),

    /// Total number of epochs of the current training run.
    epochs: u32,
    /// Zero-based index of the epoch in progress.
    epoch: Atomic(u32),
    /// Number of samples processed in the epoch in progress.
    sample: Atomic(u32),

    /// Average training loss of each completed block of
    /// `samples_per_loss_point` samples. Entries below `loss_count` are valid.
    loss_points: [max_loss_points]Atomic(f32),
    loss_count: Atomic(u32),

    /// Results; valid after `poll` has returned.
    accuracy: f64,
    err: ?anyerror,

    pub fn init(self: *Trainer, io: Io, dir: Io.Dir, model_file: []const u8, data: Dataset) void {
        self.* = .{
            .io = io,
            .dir = dir,
            .model_file = model_file,
            .data = data,
            .net = Network.init(0),
            .kind = .train,
            .thread = null,
            .status = .init(.idle),
            .phase = .init(.loading),
            .cancel_requested = .init(false),
            .epochs = 0,
            .epoch = .init(0),
            .sample = .init(0),
            .loss_points = @splat(.init(0)),
            .loss_count = .init(0),
            .accuracy = 0,
            .err = null,
        };
    }

    pub fn isRunning(self: *const Trainer) bool {
        return self.thread != null;
    }

    /// Starts training a new model in the background. When it succeeds, the
    /// model has also been evaluated on the test set and saved.
    pub fn startTraining(self: *Trainer, epochs: u32, learning_rate: f64, seed: u64) !void {
        std.debug.assert(self.thread == null);
        std.debug.assert(epochs >= 1 and epochs <= max_epochs);
        self.reset(.train);
        self.epochs = epochs;
        self.phase.store(.training, .release);
        self.loss_count.store(0, .release);
        self.thread = try std.Thread.spawn(.{}, trainMain, .{ self, learning_rate, seed });
    }

    /// Starts loading the saved model in the background. When it succeeds,
    /// the model has also been evaluated on the test set.
    pub fn startLoading(self: *Trainer) !void {
        std.debug.assert(self.thread == null);
        self.reset(.load);
        self.phase.store(.loading, .release);
        self.thread = try std.Thread.spawn(.{}, loadMain, .{self});
    }

    fn reset(self: *Trainer, kind: Kind) void {
        self.kind = kind;
        self.err = null;
        self.accuracy = 0;
        self.cancel_requested.store(false, .release);
        self.epoch.store(0, .release);
        self.sample.store(0, .release);
        self.status.store(.running, .release);
    }

    /// Asks the background work to stop as soon as possible.
    pub fn requestCancel(self: *Trainer) void {
        self.cancel_requested.store(true, .release);
    }

    /// Returns null while nothing has finished. Returns the final status
    /// exactly once after the background work ends.
    pub fn poll(self: *Trainer) ?Status {
        const thread = self.thread orelse return null;
        const status = self.status.load(.acquire);
        if (status == .running) return null;
        thread.join();
        self.thread = null;
        return status;
    }

    /// Blocks until the background work ends and returns its final status.
    pub fn wait(self: *Trainer) Status {
        const thread = self.thread orelse return self.status.load(.acquire);
        thread.join();
        self.thread = null;
        return self.status.load(.acquire);
    }

    /// Fraction of the training run that is complete, in [0, 1].
    pub fn trainingProgress(self: *const Trainer) f32 {
        const per_epoch: f32 = @floatFromInt(@max(self.data.train_images.count, 1));
        const total = per_epoch * @as(f32, @floatFromInt(@max(self.epochs, 1)));
        const done = per_epoch * @as(f32, @floatFromInt(self.epoch.load(.acquire))) +
            @as(f32, @floatFromInt(self.sample.load(.acquire)));
        return @min(done / total, 1.0);
    }

    /// Number of loss points a complete training run produces.
    pub fn expectedLossPoints(self: *const Trainer) u32 {
        const n = self.data.train_images.count;
        const per_epoch = (n + samples_per_loss_point - 1) / samples_per_loss_point;
        return @intCast(@min(per_epoch * self.epochs, max_loss_points));
    }

    fn cancelled(self: *const Trainer) bool {
        return self.cancel_requested.load(.acquire);
    }

    fn finish(self: *Trainer, status: Status) void {
        self.status.store(status, .release);
    }

    fn fail(self: *Trainer, err: anyerror) void {
        self.err = err;
        self.finish(.failed);
    }

    fn trainMain(self: *Trainer, initial_learning_rate: f64, seed: u64) void {
        self.train(initial_learning_rate, seed) catch |err| return self.fail(err);
    }

    fn train(self: *Trainer, initial_learning_rate: f64, seed: u64) !void {
        const images = self.data.train_images;
        const labels = self.data.train_labels;

        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();

        self.net = Network.init(random.int(u64));
        self.net.initializeWeights();
        self.net.initializeBiases();

        // Order in which the training samples are visited; reshuffled every epoch.
        const order = try std.heap.page_allocator.alloc(u32, images.count);
        defer std.heap.page_allocator.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);

        var learning_rate = initial_learning_rate;
        var input: [Network.image_size]f64 = undefined;

        for (0..self.epochs) |epoch| {
            self.epoch.store(@intCast(epoch), .release);
            self.sample.store(0, .release);
            random.shuffle(u32, order);

            var block_loss: f64 = 0.0;
            var block_samples: usize = 0;
            for (order, 0..) |sample, i| {
                nn.normalize(images.get(sample), &input);
                self.net.forward(&input, dropout_rate, .Training);
                block_loss += self.net.cost(labels[sample]);
                block_samples += 1;
                self.net.backpropagate(&input, labels[sample], learning_rate);

                if (block_samples == samples_per_loss_point or i == order.len - 1) {
                    self.recordLoss(block_loss / @as(f64, @floatFromInt(block_samples)));
                    block_loss = 0.0;
                    block_samples = 0;
                    self.sample.store(@intCast(i + 1), .release);
                    if (self.cancelled()) return self.finish(.cancelled);
                }
            }
            learning_rate *= learning_rate_decay;
        }

        self.phase.store(.evaluating, .release);
        self.accuracy = self.evaluate() orelse return self.finish(.cancelled);

        self.phase.store(.saving, .release);
        try self.net.saveToDir(self.dir, self.io, self.model_file);
        self.finish(.succeeded);
    }

    fn recordLoss(self: *Trainer, loss: f64) void {
        const index = self.loss_count.load(.acquire);
        if (index >= max_loss_points) return;
        self.loss_points[index].store(@floatCast(loss), .release);
        self.loss_count.store(index + 1, .release);
    }

    fn loadMain(self: *Trainer) void {
        self.net.loadFromDir(self.dir, self.io, self.model_file) catch |err| return self.fail(err);
        self.phase.store(.evaluating, .release);
        self.accuracy = self.evaluate() orelse return self.finish(.cancelled);
        self.finish(.succeeded);
    }

    /// Returns the accuracy on the test set in percent, or null if cancelled.
    fn evaluate(self: *Trainer) ?f64 {
        const images = self.data.test_images;
        const labels = self.data.test_labels;
        if (images.count == 0) return 0.0;

        var input: [Network.image_size]f64 = undefined;
        var correct: usize = 0;
        for (0..images.count) |i| {
            if (i % 1000 == 0 and self.cancelled()) return null;
            nn.normalize(images.get(i), &input);
            self.net.forward(&input, dropout_rate, .Inference);
            if (self.net.predict() == labels[i]) correct += 1;
        }
        return 100.0 * @as(f64, @floatFromInt(correct)) / @as(f64, @floatFromInt(images.count));
    }
};

//  .     .   .      o       .          .       *  . .     .
//    .  *  |     .    .==============  .     .   .     * .    .
//        --o--         | unit tests |     *    |      ..    .
//     *    |       *  .==============   .    --*--  .     *  .
//  .     .    .    .   . . .      .        .   |   .    .  .

// Run with `zig build test` from the project root so that `raw/` is found.

const testing = std.testing;

const TestData = struct {
    train_images: mnist_loader.Images,
    train_labels: []u8,
    test_images: mnist_loader.Images,
    test_labels: []u8,

    fn load() !TestData {
        const allocator = testing.allocator;
        const train_images = try mnist_loader.loadImages(allocator, testing.io, "raw/train-images-idx3-ubyte");
        errdefer train_images.deinit(allocator);
        const train_labels = try mnist_loader.loadLabels(allocator, testing.io, "raw/train-labels-idx1-ubyte");
        errdefer allocator.free(train_labels);
        const test_images = try mnist_loader.loadImages(allocator, testing.io, "raw/t10k-images-idx3-ubyte");
        errdefer test_images.deinit(allocator);
        const test_labels = try mnist_loader.loadLabels(allocator, testing.io, "raw/t10k-labels-idx1-ubyte");
        return .{
            .train_images = train_images,
            .train_labels = train_labels,
            .test_images = test_images,
            .test_labels = test_labels,
        };
    }

    fn deinit(self: TestData) void {
        const allocator = testing.allocator;
        self.train_images.deinit(allocator);
        allocator.free(self.train_labels);
        self.test_images.deinit(allocator);
        allocator.free(self.test_labels);
    }

    /// A view of the first `train_count` training and `test_count` test samples.
    fn subset(self: TestData, train_count: usize, test_count: usize) Dataset {
        const image_size = mnist_loader.image_size;
        return .{
            .train_images = .{ .data = self.train_images.data[0 .. train_count * image_size], .count = train_count },
            .train_labels = self.train_labels[0..train_count],
            .test_images = .{ .data = self.test_images.data[0 .. test_count * image_size], .count = test_count },
            .test_labels = self.test_labels[0..test_count],
        };
    }
};

test "train in the background, then load the saved model" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.io, tmp.dir, "model.bin", data.subset(5000, 1000));

    try trainer.startTraining(2, 1.6e-3, 7);
    try testing.expect(trainer.isRunning());
    try testing.expectEqual(Status.succeeded, trainer.wait());
    try testing.expect(!trainer.isRunning());

    // 5 loss points per epoch, and the loss went down.
    try testing.expectEqual(@as(u32, 10), trainer.expectedLossPoints());
    try testing.expectEqual(@as(u32, 10), trainer.loss_count.load(.acquire));
    try testing.expect(trainer.loss_points[9].load(.acquire) < trainer.loss_points[0].load(.acquire));
    try testing.expectEqual(@as(f32, 1.0), trainer.trainingProgress());

    // Far better than the 10% of random guessing.
    const trained_accuracy = trainer.accuracy;
    try testing.expect(trained_accuracy > 70.0);

    try trainer.startLoading();
    try testing.expectEqual(Status.succeeded, trainer.wait());
    try testing.expectEqual(trained_accuracy, trainer.accuracy);
}

test "loading a missing model fails" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.io, tmp.dir, "model.bin", data.subset(1000, 1000));

    try trainer.startLoading();
    try testing.expectEqual(Status.failed, trainer.wait());
    try testing.expectEqual(@as(?anyerror, error.FileNotFound), trainer.err);
}

test "training can be cancelled and saves nothing" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.io, tmp.dir, "model.bin", data.subset(60000, 1000));

    try trainer.startTraining(max_epochs, 1.6e-3, 7);
    trainer.requestCancel();
    try testing.expectEqual(Status.cancelled, trainer.wait());
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, "model.bin", .{}));
}
