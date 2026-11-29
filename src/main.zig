const std = @import("std");
const Io = std.Io;
const nn = @import("nn.zig");
const Network = nn.Network;
const mnist_loader = @import("mnist_loader.zig");
const preprocess = @import("preprocess.zig");
const gui = @import("gui_options.zig");

const model_file = "mnist_model.bin";
const train_image_file = "raw/train-images-idx3-ubyte";
const train_label_file = "raw/train-labels-idx1-ubyte";
const test_image_file = "raw/t10k-images-idx3-ubyte";
const test_label_file = "raw/t10k-labels-idx1-ubyte";

const default_epochs = 10;
const default_learning_rate = 1.6e-3;
/// The learning rate is multiplied by this after every epoch.
const learning_rate_decay = 0.9;

// https://en.wikipedia.org/wiki/Dilution_(neural_networks)
// So far, applying dropout has only decreased accuracy.
// Presumably this is because the model/task is too simple for dropout to be beneficial.
const dropout_rate: f64 = 0.0;

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var stdout_buffer: [1024]u8 = undefined;
    var stdout_writer = Io.File.stdout().writer(io, &stdout_buffer);
    const stdout = &stdout_writer.interface;
    defer stdout.flush() catch {};

    // The dataset is loaded once and reused for every run.
    const train_images = try loadImagesOrExplain(allocator, io, train_image_file);
    defer train_images.deinit(allocator);
    const train_labels = try loadLabelsOrExplain(allocator, io, train_label_file);
    defer allocator.free(train_labels);
    const test_images = try loadImagesOrExplain(allocator, io, test_image_file);
    defer test_images.deinit(allocator);
    const test_labels = try loadLabelsOrExplain(allocator, io, test_label_file);
    defer allocator.free(test_labels);

    if (train_images.count != train_labels.len or test_images.count != test_labels.len) {
        std.log.err("Mismatch between the number of images and labels.", .{});
        return error.DatasetMismatch;
    }

    // Order in which the training samples are visited; reshuffled every epoch.
    const order = try allocator.alloc(usize, train_images.count);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = i;
    var seed: u64 = undefined;
    io.random(std.mem.asBytes(&seed));
    var seed_prng = std.Random.DefaultPrng.init(seed);
    var shuffle_prng = std.Random.DefaultPrng.init(seed_prng.random().int(u64));

    var input: [Network.image_size]f64 = undefined;

    // Loop the entire program flow, returning to GUI after each run
    while (true) {
        try stdout.flush();
        var opts: gui.GuiOptions = gui.getUserOptions() catch |err| {
            switch (err) {
                error.FontNotFound => std.log.err(
                    "No usable TrueType font was found. Set the NN_FONT environment variable to the path of a .ttf file.",
                    .{},
                ),
                error.GuiFailed => std.log.err("The GUI could not be started. Is a display available?", .{}),
            }
            return err;
        };
        if (opts.confirmed == 0) {
            try stdout.print("GUI canceled or closed, exiting.\n", .{});
            break;
        }

        const epochs: usize = if (opts.epochs > 0) @intCast(opts.epochs) else default_epochs;
        var learning_rate: f64 = if (opts.learning_rate > 0.0) opts.learning_rate else default_learning_rate;

        var net = Network.init(seed_prng.random().int(u64));
        if (opts.load_model == 1) {
            net.load(io, model_file) catch |err| {
                std.log.err("Could not load the model from '{s}': {s}. Train a new model first.", .{ model_file, @errorName(err) });
                continue;
            };
            try stdout.print("Successfully loaded network from {s}\n", .{model_file});
        } else {
            net.initializeWeights();
            net.initializeBiases();
            try stdout.print("Training samples: {}\nTesting samples: {}\n\n", .{ train_images.count, test_images.count });
            try stdout.print("Running {} epochs with initial learning rate {d:.6}...\n", .{ epochs, learning_rate });
            try stdout.flush();
            for (0..epochs) |epoch| {
                shuffle_prng.random().shuffle(usize, order);
                var epoch_loss: f64 = 0.0;
                for (order, 0..) |sample, i| {
                    nn.normalize(train_images.get(sample), &input);
                    net.forward(&input, dropout_rate, .Training);
                    epoch_loss += net.cost(train_labels[sample]);
                    net.backpropagate(&input, train_labels[sample], learning_rate);
                    if ((i + 1) % 1000 == 0 or i == order.len - 1) {
                        try stdout.print("Epoch {}: Sample {}/{}\r", .{ epoch + 1, i + 1, order.len });
                        try stdout.flush();
                    }
                }
                epoch_loss /= @as(f64, @floatFromInt(order.len));
                try stdout.print("\n\t Loss: {d:.4}\n", .{epoch_loss});
                try stdout.print("\t Learning rate: {d:.6}\n", .{learning_rate});

                learning_rate *= learning_rate_decay;
            }
            try net.save(io, model_file);
            try stdout.print("Successfully saved network to {s}\n", .{model_file});
        }

        // Testing loop
        var correct: usize = 0;
        for (0..test_images.count) |i| {
            nn.normalize(test_images.get(i), &input);
            net.forward(&input, dropout_rate, .Inference);
            if (net.predict() == test_labels[i]) {
                correct += 1;
            }
        }
        const accuracy = 100.0 * @as(f64, @floatFromInt(correct)) / @as(f64, @floatFromInt(test_images.count));
        try stdout.print("\nTest Accuracy: {d:.2}%\n", .{accuracy});

        // User drawing and classification
        if (opts.draw_digit == 1) {
            // MNIST digits are centered by their center of mass.
            preprocess.centerByMass(&opts.digit_image);
            nn.normalize(&opts.digit_image, &input);
            net.forward(&input, dropout_rate, .Inference);
            const prediction = net.predict();
            try stdout.print("Predicted digit: {} (confidence {d:.1}%)\n", .{ prediction, 100.0 * net.output[prediction] });
        }
    }
}

fn explainMissingFile(file_name: []const u8, err: anyerror) void {
    std.log.err(
        "Could not load '{s}': {s}. Run the program from the project root (e.g. with `zig build run`).",
        .{ file_name, @errorName(err) },
    );
}

fn loadImagesOrExplain(allocator: std.mem.Allocator, io: Io, file_name: []const u8) !mnist_loader.Images {
    return mnist_loader.loadImages(allocator, io, file_name) catch |err| {
        explainMissingFile(file_name, err);
        return err;
    };
}

fn loadLabelsOrExplain(allocator: std.mem.Allocator, io: Io, file_name: []const u8) ![]u8 {
    return mnist_loader.loadLabels(allocator, io, file_name) catch |err| {
        explainMissingFile(file_name, err);
        return err;
    };
}
