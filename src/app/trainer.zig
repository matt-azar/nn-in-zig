//! Runs training, evaluation and model loading on a background thread so that
//! the user interface stays responsive, and exposes progress to the UI thread.
const std = @import("std");
const Io = std.Io;
const nn = @import("nn");
const Network = nn.Network;
const mnist_loader = @import("data").mnist;
const schedule_mod = @import("schedule.zig");
pub const Schedule = schedule_mod.Schedule;

const Atomic = std.atomic.Value;

pub const Dataset = struct {
    train_images: mnist_loader.Images,
    train_labels: []const u8,
    test_images: mnist_loader.Images,
    test_labels: []const u8,
};

pub const input_size = mnist_loader.image_size;
pub const input_shape: nn.Shape = .{ .channels = 1, .height = mnist_loader.image_rows, .width = mnist_loader.image_cols };
pub const output_size = mnist_loader.num_classes;

pub const max_epochs = 100;
/// For the plateau schedule: the loss is averaged over this many training
/// samples at a time. Averages over fewer samples are too noisy: with
/// 10,000, a network that was still learning had its rate halved a dozen
/// times in eight epochs.
pub const plateau_window = 20_000;
/// One point of the loss curve is recorded per this many training samples.
pub const samples_per_loss_point = 1000;
pub const max_loss_points = 8192;

// https://en.wikipedia.org/wiki/Dilution_(neural_networks)
// So far, applying dropout has only decreased accuracy.
// Presumably this is because the model/task is too simple for dropout to be beneficial.
const dropout_rate: f32 = 0.0;

/// What the network is trained to do.
pub const Task = enum {
    /// Name the digit in an image. Softmax output, one per digit.
    classify,
    /// Reproduce the input image at the output. Sigmoid output, one per pixel.
    autoencode,
};

pub const Kind = enum { train, load };
pub const Status = enum(u8) { idle, running, succeeded, failed, cancelled };
pub const Phase = enum(u8) { loading, training, evaluating, saving };

/// What to train.
pub const Settings = struct {
    hidden: []const nn.LayerSpec,
    epochs: u32,
    /// The learning rate at the start of training.
    learning_rate: f32,
    /// How the learning rate changes during training, with time counted in
    /// epochs.
    schedule: Schedule = .default,
    seed: u64,
};

/// Lets the UI thread look at the parameters of a network while another
/// thread is training it, without the two ever touching the same memory at
/// the same time: the UI asks for a copy, the training thread makes it at its
/// next convenient point, and does not touch it again until asked again.
pub const Snapshot = struct {
    net: ?Network = null,
    requested: Atomic(bool) = .init(false),
    ready: Atomic(bool) = .init(false),

    /// UI thread, while no training thread is running: allocates a copy
    /// with the architecture of `source`.
    pub fn prepare(self: *Snapshot, allocator: std.mem.Allocator, source: *const Network) !void {
        self.deinit();
        self.net = try source.clone(allocator);
    }

    pub fn deinit(self: *Snapshot) void {
        if (self.net) |*net| net.deinit();
        self.* = .{};
    }

    /// Training thread: copies the parameters if a copy has been asked for.
    pub fn publishIfRequested(self: *Snapshot, source: *const Network) void {
        if (!self.requested.load(.acquire)) return;
        if (self.net) |*net| net.copyParametersFrom(source);
        self.requested.store(false, .release);
        self.ready.store(true, .release);
    }

    /// UI thread: returns the copy if a fresh one is ready. The UI must call
    /// `release` when it has finished reading it.
    pub fn peek(self: *Snapshot) ?*const Network {
        if (!self.ready.load(.acquire)) return null;
        return if (self.net) |*net| net else null;
    }

    /// UI thread: gives the copy back and asks for the next one.
    pub fn release(self: *Snapshot) void {
        self.ready.store(false, .release);
        self.requested.store(true, .release);
    }
};

pub const Trainer = struct {
    allocator: std.mem.Allocator,
    io: Io,
    /// Directory and file name the model is saved to and loaded from.
    dir: Io.Dir,
    model_file: []const u8,
    /// A model in the old text format, imported when `model_file` does not exist.
    legacy_model_file: ?[]const u8,
    data: Dataset,
    task: Task,

    /// The network being trained or loaded. The UI thread takes it with
    /// `takeNetwork` after `poll` has returned `.succeeded`.
    net: ?Network,
    /// A copy of the parameters for the UI thread to look at during training.
    snapshot: Snapshot,
    kind: Kind,
    thread: ?std.Thread,

    status: Atomic(Status),
    phase: Atomic(Phase),
    cancel_requested: Atomic(bool),

    /// Total number of epochs of the current training run.
    epochs: u32,
    /// The learning rate at the start of the current training run.
    learning_rate: f32,
    schedule: Schedule,
    /// The learning rate in use now, or last used.
    current_rate: Atomic(f32),
    /// Zero-based index of the epoch in progress.
    epoch: Atomic(u32),
    /// Number of samples processed in the epoch in progress.
    sample: Atomic(u32),

    /// Average training loss of each completed block of
    /// `samples_per_loss_point` samples. Entries below `loss_count` are valid.
    loss_points: [max_loss_points]Atomic(f32),
    loss_count: Atomic(u32),

    /// Results; valid after `poll` has returned. For `classify`, the
    /// accuracy on the test set in percent. For `autoencode`, the mean loss
    /// per pixel on the test set.
    accuracy: f64,
    test_loss: f64,
    err: ?anyerror,
    /// Whether the loaded model came from `legacy_model_file`.
    loaded_legacy: bool,

    pub fn init(
        self: *Trainer,
        allocator: std.mem.Allocator,
        io: Io,
        dir: Io.Dir,
        model_file: []const u8,
        legacy_model_file: ?[]const u8,
        data: Dataset,
        task: Task,
    ) void {
        self.* = .{
            .allocator = allocator,
            .io = io,
            .dir = dir,
            .model_file = model_file,
            .legacy_model_file = legacy_model_file,
            .data = data,
            .task = task,
            .net = null,
            .snapshot = .{},
            .kind = .train,
            .thread = null,
            .status = .init(.idle),
            .phase = .init(.loading),
            .cancel_requested = .init(false),
            .epochs = 0,
            .learning_rate = 0,
            .schedule = .default,
            .current_rate = .init(0),
            .epoch = .init(0),
            .sample = .init(0),
            .loss_points = @splat(.init(0)),
            .loss_count = .init(0),
            .accuracy = 0,
            .test_loss = 0,
            .err = null,
            .loaded_legacy = false,
        };
    }

    /// Stops any background work and frees the networks.
    pub fn deinit(self: *Trainer) void {
        self.requestCancel();
        _ = self.wait();
        if (self.net) |*net| net.deinit();
        self.net = null;
        self.snapshot.deinit();
    }

    pub fn isRunning(self: *const Trainer) bool {
        return self.thread != null;
    }

    pub fn isTraining(self: *const Trainer) bool {
        return self.thread != null and self.kind == .train;
    }

    /// Starts training a new model in the background. When it succeeds, the
    /// model has also been evaluated on the test set and saved.
    pub fn startTraining(self: *Trainer, settings: Settings) !void {
        std.debug.assert(self.thread == null);
        std.debug.assert(settings.epochs >= 1 and settings.epochs <= max_epochs);
        std.debug.assert(settings.schedule.valid());

        var net = try Network.initConfig(self.allocator, .{
            .input_shape = input_shape,
            .hidden = settings.hidden,
            .output_size = self.outputSize(),
            .output_kind = self.outputKind(),
            .seed = settings.seed,
        });
        errdefer net.deinit();
        net.initializeParameters();
        try self.snapshot.prepare(self.allocator, &net);
        self.snapshot.requested.store(true, .release);
        if (self.net) |*old| old.deinit();
        self.net = net;

        self.reset(.train);
        self.epochs = settings.epochs;
        self.learning_rate = settings.learning_rate;
        self.schedule = settings.schedule;
        self.current_rate.store(settings.learning_rate, .release);
        self.phase.store(.training, .release);
        self.loss_count.store(0, .release);
        self.thread = std.Thread.spawn(.{}, trainMain, .{ self, settings.seed }) catch |err| {
            self.status.store(.idle, .release);
            return err;
        };
    }

    /// Starts loading the saved model in the background. When it succeeds,
    /// the model has also been evaluated on the test set.
    pub fn startLoading(self: *Trainer) !void {
        std.debug.assert(self.thread == null);
        if (self.net) |*old| old.deinit();
        self.net = null;
        self.snapshot.deinit();

        self.reset(.load);
        self.phase.store(.loading, .release);
        // The loss curve of an earlier run says nothing about a loaded model.
        self.loss_count.store(0, .release);
        self.thread = std.Thread.spawn(.{}, loadMain, .{self}) catch |err| {
            self.status.store(.idle, .release);
            return err;
        };
    }

    fn outputSize(self: *const Trainer) usize {
        return switch (self.task) {
            .classify => output_size,
            .autoencode => input_size,
        };
    }

    fn outputKind(self: *const Trainer) nn.OutputKind {
        return switch (self.task) {
            .classify => .softmax,
            .autoencode => .sigmoid,
        };
    }

    fn reset(self: *Trainer, kind: Kind) void {
        self.kind = kind;
        self.err = null;
        self.accuracy = 0;
        self.test_loss = 0;
        self.loaded_legacy = false;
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

    /// Hands the trained or loaded network to the caller, who then owns it.
    /// Only valid after the background work has succeeded.
    pub fn takeNetwork(self: *Trainer) ?Network {
        std.debug.assert(self.thread == null);
        const net = self.net;
        self.net = null;
        return net;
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

    fn trainMain(self: *Trainer, seed: u64) void {
        self.train(seed) catch |err| return self.fail(err);
    }

    fn train(self: *Trainer, seed: u64) !void {
        const images = self.data.train_images;
        const labels = self.data.train_labels;
        const net = &self.net.?;

        var prng = std.Random.DefaultPrng.init(seed ^ 0x9e3779b97f4a7c15);
        const random = prng.random();

        // Order in which the training samples are visited; reshuffled every epoch.
        const order = try self.allocator.alloc(u32, images.count);
        defer self.allocator.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);

        var rate: schedule_mod.Rate = .init(self.schedule, self.learning_rate, 0, plateau_window);
        const samples_per_epoch: f32 = @floatFromInt(order.len);
        var input: [input_size]f32 = undefined;

        for (0..self.epochs) |epoch| {
            self.epoch.store(@intCast(epoch), .release);
            self.sample.store(0, .release);
            random.shuffle(u32, order);

            var block_loss: f64 = 0.0;
            var block_samples: usize = 0;
            for (order, 0..) |sample, i| {
                const learning_rate = rate.at(@as(f32, @floatFromInt(epoch)) + @as(f32, @floatFromInt(i)) / samples_per_epoch);
                nn.normalize(images.get(sample), &input);
                net.forward(&input, dropout_rate, .Training);
                const loss = switch (self.task) {
                    .classify => net.cost(labels[sample]),
                    // The target is the input itself. The loss is reported per pixel.
                    .autoencode => net.costTarget(&input) / input_size,
                };
                switch (self.task) {
                    .classify => net.backpropagate(&input, labels[sample], learning_rate),
                    .autoencode => net.backpropagateTarget(&input, &input, learning_rate),
                }
                rate.observe(loss);
                block_loss += loss;
                block_samples += 1;

                if (block_samples == samples_per_loss_point or i == order.len - 1) {
                    self.recordLoss(block_loss / @as(f64, @floatFromInt(block_samples)));
                    block_loss = 0.0;
                    block_samples = 0;
                    self.sample.store(@intCast(i + 1), .release);
                    self.current_rate.store(learning_rate, .release);
                    self.snapshot.publishIfRequested(net);
                    if (self.cancelled()) return self.finish(.cancelled);
                }
            }
        }

        self.phase.store(.evaluating, .release);
        if (!self.evaluate(net)) return self.finish(.cancelled);

        self.phase.store(.saving, .release);
        try net.saveToDir(self.dir, self.io, self.model_file);
        self.finish(.succeeded);
    }

    fn recordLoss(self: *Trainer, loss: f64) void {
        const index = self.loss_count.load(.acquire);
        if (index >= max_loss_points) return;
        self.loss_points[index].store(@floatCast(loss), .release);
        self.loss_count.store(index + 1, .release);
    }

    fn loadMain(self: *Trainer) void {
        self.load() catch |err| return self.fail(err);
    }

    fn load(self: *Trainer) !void {
        self.net = Network.loadFromDir(self.allocator, self.dir, self.io, self.model_file) catch |err| blk: {
            // Fall back to a model saved by an older version of the program.
            const legacy = self.legacy_model_file orelse return err;
            if (err != error.FileNotFound) return err;
            const imported = try Network.loadLegacyText(self.allocator, self.dir, self.io, legacy);
            self.loaded_legacy = true;
            break :blk imported;
        };
        const net = &self.net.?;
        if (net.input_size != input_size or net.outputSize() != self.outputSize()) return error.ModelDoesNotFitData;
        if (net.output_kind != self.outputKind()) return error.ModelDoesNotFitData;

        self.phase.store(.evaluating, .release);
        if (!self.evaluate(net)) return self.finish(.cancelled);
        self.finish(.succeeded);
    }

    /// Measures the network on the test set, filling in `accuracy` or
    /// `test_loss`. Returns false if cancelled.
    fn evaluate(self: *Trainer, net: *Network) bool {
        const images = self.data.test_images;
        const labels = self.data.test_labels;
        if (images.count == 0) return true;

        var input: [input_size]f32 = undefined;
        var correct: usize = 0;
        var loss: f64 = 0;
        for (0..images.count) |i| {
            if (i % 1000 == 0 and self.cancelled()) return false;
            nn.normalize(images.get(i), &input);
            net.forward(&input, dropout_rate, .Inference);
            switch (self.task) {
                .classify => if (net.predict() == labels[i]) {
                    correct += 1;
                },
                .autoencode => loss += net.costTarget(&input) / input_size,
            }
        }
        const count: f64 = @floatFromInt(images.count);
        self.accuracy = 100.0 * @as(f64, @floatFromInt(correct)) / count;
        self.test_loss = loss / count;
        return true;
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

const test_hidden = [_]nn.LayerSpec{ .{ .size = 32 }, .{ .size = 64 } };

test "train in the background, then load the saved model" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.allocator, testing.io, tmp.dir, "model", null, data.subset(5000, 1000), .classify);
    defer trainer.deinit();

    try trainer.startTraining(.{ .hidden = &test_hidden, .epochs = 2, .learning_rate = 1.6e-3, .seed = 7 });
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

    // The snapshot was requested at the start, so a copy was published.
    const snapshot = trainer.snapshot.peek() orelse return error.TestExpectedSnapshot;
    try testing.expect(snapshot.sameArchitecture(&trainer.net.?));
    trainer.snapshot.release();

    var trained = trainer.takeNetwork().?;
    defer trained.deinit();
    try testing.expectEqual(@as(usize, 3), trained.layers.len);

    try trainer.startLoading();
    try testing.expectEqual(Status.succeeded, trainer.wait());
    try testing.expectEqual(trained_accuracy, trainer.accuracy);
    try testing.expect(!trainer.loaded_legacy);
    try testing.expect(trainer.net.?.sameArchitecture(&trained));
}

test "a different architecture trains and is restored from the file" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.allocator, testing.io, tmp.dir, "model", null, data.subset(3000, 500), .classify);
    defer trainer.deinit();

    const hidden = [_]nn.LayerSpec{.{ .size = 20, .activation = .tanh }};
    try trainer.startTraining(.{ .hidden = &hidden, .epochs = 2, .learning_rate = 0.01, .seed = 3 });
    try testing.expectEqual(Status.succeeded, trainer.wait());
    try testing.expect(trainer.accuracy > 60.0);

    try trainer.startLoading();
    try testing.expectEqual(Status.succeeded, trainer.wait());
    const net = &trainer.net.?;
    try testing.expectEqual(@as(usize, 2), net.layers.len);
    try testing.expectEqual(@as(usize, 20), net.layers[0].outputs);
    try testing.expectEqual(nn.Activation.tanh, net.layers[0].activation);
}

test "a convolutional network trains and is restored from the file" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.allocator, testing.io, tmp.dir, "model", null, data.subset(3000, 500), .classify);
    defer trainer.deinit();

    var specs: [nn.max_hidden_layers]nn.LayerSpec = undefined;
    const hidden = try nn.parseHiddenLayers("c4, p, 16", .relu, 1024, &specs);
    try trainer.startTraining(.{ .hidden = hidden, .epochs = 2, .learning_rate = 0.005, .seed = 3 });
    try testing.expectEqual(Status.succeeded, trainer.wait());
    try testing.expect(trainer.accuracy > 70.0);

    try trainer.startLoading();
    try testing.expectEqual(Status.succeeded, trainer.wait());
    try testing.expect(trainer.net.?.matchesSpecs(hidden));

    // Dense layers cannot be followed by convolution.
    const invalid = try nn.parseHiddenLayers("16, c4", .relu, 1024, &specs);
    try testing.expectError(
        error.InvalidArchitecture,
        trainer.startTraining(.{ .hidden = invalid, .epochs = 1, .learning_rate = 0.005, .seed = 3 }),
    );
    try testing.expect(!trainer.isRunning());
}

test "an autoencoder trains, saves and loads" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.allocator, testing.io, tmp.dir, "model", null, data.subset(3000, 500), .autoencode);
    defer trainer.deinit();

    const hidden = [_]nn.LayerSpec{ .{ .size = 32 }, .{ .size = 2, .activation = .tanh }, .{ .size = 32 } };
    try trainer.startTraining(.{ .hidden = &hidden, .epochs = 2, .learning_rate = 0.002, .seed = 3 });
    try testing.expectEqual(Status.succeeded, trainer.wait());

    // The output is an image, and the loss per pixel went down.
    try testing.expectEqual(@as(usize, input_size), trainer.net.?.outputSize());
    try testing.expectEqual(nn.OutputKind.sigmoid, trainer.net.?.output_kind);
    const count = trainer.loss_count.load(.acquire);
    try testing.expect(trainer.loss_points[count - 1].load(.acquire) < trainer.loss_points[0].load(.acquire));
    const trained_loss = trainer.test_loss;
    try testing.expect(trained_loss > 0.0 and trained_loss < 0.4);

    try trainer.startLoading();
    try testing.expectEqual(Status.succeeded, trainer.wait());
    try testing.expectEqual(trained_loss, trainer.test_loss);

    // A classifier refuses to load an autoencoder's file.
    const classifier = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(classifier);
    classifier.init(testing.allocator, testing.io, tmp.dir, "model", null, data.subset(1000, 500), .classify);
    defer classifier.deinit();
    try classifier.startLoading();
    try testing.expectEqual(Status.failed, classifier.wait());
    try testing.expectEqual(@as(?anyerror, error.ModelDoesNotFitData), classifier.err);
}

test "loading a missing model fails" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.allocator, testing.io, tmp.dir, "model", "old_model", data.subset(1000, 1000), .classify);
    defer trainer.deinit();

    try trainer.startLoading();
    try testing.expectEqual(Status.failed, trainer.wait());
    try testing.expectEqual(@as(?anyerror, error.FileNotFound), trainer.err);
}

test "the old text model is imported when there is no new one" {
    const data = try TestData.load();
    defer data.deinit();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.allocator, testing.io, Io.Dir.cwd(), "no-such-model-file", "mnist_model.bin", data.subset(1000, 2000), .classify);
    defer trainer.deinit();

    try trainer.startLoading();
    try testing.expectEqual(Status.succeeded, trainer.wait());
    try testing.expect(trainer.loaded_legacy);
    try testing.expect(trainer.accuracy > 95.0);
}

test "training follows the learning rate schedule" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.allocator, testing.io, tmp.dir, "model", null, data.subset(3000, 500), .classify);
    defer trainer.deinit();

    const rate: f32 = 1.6e-3;
    const cases = [_]struct { schedule: Schedule, final_rate: f32 }{
        .{ .schedule = .constant, .final_rate = rate },
        .{ .schedule = .{ .exponential = 0.5 }, .final_rate = rate * 0.25 },
        .{ .schedule = .{ .inverse_time = 1.5 }, .final_rate = rate / 4.0 },
        .{ .schedule = .{ .cosine = 3 }, .final_rate = 0.0 },
    };
    for (cases) |case| {
        try trainer.startTraining(.{
            .hidden = &test_hidden,
            .epochs = 3,
            .learning_rate = rate,
            .schedule = case.schedule,
            .seed = 5,
        });
        try testing.expectEqual(Status.succeeded, trainer.wait());
        try testing.expectApproxEqAbs(case.final_rate, trainer.current_rate.load(.acquire), 1e-6);
    }
}

test "the plateau schedule lowers the rate when the loss does not fall" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    // Two averages per epoch.
    trainer.init(testing.allocator, testing.io, tmp.dir, "model", null, data.subset(2 * plateau_window, 500), .classify);
    defer trainer.deinit();

    // With a rate so small that the weights barely move, the loss stays
    // where it is.
    const tiny_rate: f32 = 1e-9;
    try trainer.startTraining(.{
        .hidden = &test_hidden,
        .epochs = 3,
        .learning_rate = tiny_rate,
        .schedule = .{ .plateau = 0.5 },
        .seed = 5,
    });
    try testing.expectEqual(Status.succeeded, trainer.wait());
    try testing.expect(trainer.current_rate.load(.acquire) <= tiny_rate * 0.5);
}

test "training can be cancelled and saves nothing" {
    const data = try TestData.load();
    defer data.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const trainer = try testing.allocator.create(Trainer);
    defer testing.allocator.destroy(trainer);
    trainer.init(testing.allocator, testing.io, tmp.dir, "model", null, data.subset(60000, 1000), .classify);
    defer trainer.deinit();

    try trainer.startTraining(.{ .hidden = &test_hidden, .epochs = max_epochs, .learning_rate = 1.6e-3, .seed = 7 });
    trainer.requestCancel();
    try testing.expectEqual(Status.cancelled, trainer.wait());
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, "model", .{}));
}
