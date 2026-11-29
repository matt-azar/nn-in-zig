const std = @import("std");
const mnist_loader = @import("mnist_loader.zig");

/// Neural network with two hidden layers.
/// Equipped with methods for initialization, stochastic gradient descent,
/// backpropagation, softmax, cost,
/// and saving/loading parameters to/from a file.
pub const Network = struct {
    pub const image_size = 784;
    pub const hidden_size1 = 32;
    pub const hidden_size2 = 64;
    pub const output_size = 10;

    weights1: [image_size * hidden_size1]f64,
    weights2: [hidden_size1 * hidden_size2]f64,
    weights3: [hidden_size2 * output_size]f64,
    biases1: [hidden_size1]f64,
    biases2: [hidden_size2]f64,
    biases3: [output_size]f64,
    hidden1: [hidden_size1]f64,
    hidden2: [hidden_size2]f64,
    output: [output_size]f64,
    /// Dropout masks from the most recent forward pass. Each entry is 0 for a
    /// dropped neuron and 1 / (1 - dropout_rate) for a kept one.
    mask1: [hidden_size1]f64,
    mask2: [hidden_size2]f64,
    /// Random number generator used for initialization and dropout.
    prng: std.Random.DefaultPrng,

    /// Returns a network with all weights and biases set to zero and a
    /// randomly seeded random number generator.
    pub fn init() Network {
        return initSeeded(std.crypto.random.int(u64));
    }

    /// Like `init`, but with a fixed seed so that runs are reproducible.
    pub fn initSeeded(seed: u64) Network {
        return .{
            .weights1 = [_]f64{0} ** (image_size * hidden_size1),
            .weights2 = [_]f64{0} ** (hidden_size1 * hidden_size2),
            .weights3 = [_]f64{0} ** (hidden_size2 * output_size),
            .biases1 = [_]f64{0} ** hidden_size1,
            .biases2 = [_]f64{0} ** hidden_size2,
            .biases3 = [_]f64{0} ** output_size,
            .hidden1 = [_]f64{0} ** hidden_size1,
            .hidden2 = [_]f64{0} ** hidden_size2,
            .output = [_]f64{0} ** output_size,
            .mask1 = [_]f64{1} ** hidden_size1,
            .mask2 = [_]f64{1} ** hidden_size2,
            .prng = std.Random.DefaultPrng.init(seed),
        };
    }

    /// Initialize weights using He (Kaiming) uniform initialization,
    /// which suits ReLU activations: U(-limit, limit), limit = sqrt(6 / fan_in).
    pub fn initializeWeights(self: *Network) void {
        const limit1 = std.math.sqrt(6.0 / @as(f64, Network.image_size));
        const limit2 = std.math.sqrt(6.0 / @as(f64, Network.hidden_size1));
        const limit3 = std.math.sqrt(6.0 / @as(f64, Network.hidden_size2));

        const random = self.prng.random();

        for (self.weights1[0..]) |*w| {
            w.* = random.float(f64) * (2.0 * limit1) - limit1;
        }

        for (self.weights2[0..]) |*w| {
            w.* = random.float(f64) * (2.0 * limit2) - limit2;
        }

        for (self.weights3[0..]) |*w| {
            w.* = random.float(f64) * (2.0 * limit3) - limit3;
        }
    }

    /// Initialize biases to a random value in [0, 0.01].
    pub fn initializeBiases(self: *Network) void {
        const random = self.prng.random();

        for (self.biases1[0..]) |*b| {
            b.* = random.float(f64) / 100;
        }

        for (self.biases2[0..]) |*b| {
            b.* = random.float(f64) / 100;
        }

        for (self.biases3[0..]) |*b| {
            b.* = random.float(f64) / 100;
        }
    }

    /// Softmax activation function.
    pub fn softmax(self: *Network) void {
        var max = self.output[0];
        for (self.output[1..]) |x| {
            if (x > max) max = x;
        }

        var sum: f64 = 0.0;

        for (self.output[0..]) |*x| {
            x.* = std.math.exp(x.* - max);
            sum += x.*;
        }

        for (self.output[0..]) |*x| {
            x.* /= sum;
        }
    }

    /// Compute the loss using the cross-entropy cost function.
    pub fn cost(self: *const Network, target_label: u8) f64 {
        const epsilon = 1e-9; // Small value to prevent log(0)
        return -@log(self.output[target_label] + epsilon);
    }

    /// The phase of the neural network, either training or inference.
    /// In training phase, dropout is applied to the hidden layers.
    /// https://en.wikipedia.org/wiki/Dilution_(neural_networks)
    pub const Phase = enum { Training, Inference };

    /// Fills `mask` for one layer. Uses "inverted" dropout: kept activations
    /// are scaled by 1 / (1 - dropout_rate) so that their expected value is
    /// the same during training and inference.
    fn fillDropoutMask(self: *Network, mask: []f64, dropout_rate: f64, phase: Phase) void {
        if (phase == .Inference or dropout_rate <= 0.0) {
            @memset(mask, 1.0);
            return;
        }
        const random = self.prng.random();
        const keep_scale = 1.0 / (1.0 - dropout_rate);
        for (mask) |*m| {
            m.* = if (random.float(f64) >= dropout_rate) keep_scale else 0.0;
        }
    }

    /// Run a forward pass, leaving the class probabilities in `output`.
    /// `dropout_rate` must be in [0, 1) and only has an effect in the
    /// training phase.
    pub fn forward(self: *Network, input: *const [image_size]f64, dropout_rate: f64, phase: Phase) void {
        std.debug.assert(dropout_rate >= 0.0 and dropout_rate < 1.0);
        self.fillDropoutMask(&self.mask1, dropout_rate, phase);
        self.fillDropoutMask(&self.mask2, dropout_rate, phase);

        // First hidden layer
        for (0..Network.hidden_size1) |i| {
            var sum: f64 = self.biases1[i];
            for (0..Network.image_size) |j| {
                sum += input[j] * self.weights1[i * Network.image_size + j];
            }
            self.hidden1[i] = relu(sum) * self.mask1[i];
        }

        // Second hidden layer
        for (0..Network.hidden_size2) |i| {
            var sum: f64 = self.biases2[i];
            for (0..Network.hidden_size1) |j| {
                sum += self.hidden1[j] * self.weights2[i * Network.hidden_size1 + j];
            }
            self.hidden2[i] = relu(sum) * self.mask2[i];
        }

        // Output layer
        for (0..Network.output_size) |i| {
            var sum: f64 = self.biases3[i];
            for (0..Network.hidden_size2) |j| {
                sum += self.hidden2[j] * self.weights3[i * Network.hidden_size2 + j];
            }
            self.output[i] = sum;
        }

        self.softmax();
    }

    /// Compute the gradient of the cost function and use it to update the weights and biases.
    /// Must be called right after `forward` with the same input.
    pub fn backpropagate(
        self: *Network,
        input: *const [image_size]f64,
        target_label: u8,
        learning_rate: f64,
    ) void {
        var output_delta = [_]f64{0} ** Network.output_size;
        var hidden2_delta = [_]f64{0} ** Network.hidden_size2;
        var hidden1_delta = [_]f64{0} ** Network.hidden_size1;

        // Output layer deltas. For softmax with cross-entropy this is simply
        // (target - output).
        for (0..Network.output_size) |i| {
            const target: f64 = if (i == target_label) 1.0 else 0.0;
            output_delta[i] = target - self.output[i];
            self.biases3[i] += learning_rate * output_delta[i];
        }

        // Hidden layer 2 deltas
        for (0..Network.hidden_size2) |i| {
            var sum: f64 = 0.0;
            for (0..Network.output_size) |j| {
                sum += output_delta[j] * self.weights3[j * Network.hidden_size2 + i];
            }
            hidden2_delta[i] = sum * reluDerivative(self.hidden2[i]) * self.mask2[i];
            self.biases2[i] += learning_rate * hidden2_delta[i];
        }

        // Hidden layer 1 deltas
        for (0..Network.hidden_size1) |i| {
            var sum: f64 = 0.0;
            for (0..Network.hidden_size2) |j| {
                sum += hidden2_delta[j] * self.weights2[j * Network.hidden_size1 + i];
            }
            hidden1_delta[i] = sum * reluDerivative(self.hidden1[i]) * self.mask1[i];
            self.biases1[i] += learning_rate * hidden1_delta[i];
        }

        // Update weights
        for (0..Network.output_size) |i| {
            for (0..Network.hidden_size2) |j| {
                self.weights3[i * Network.hidden_size2 + j] += learning_rate * output_delta[i] * self.hidden2[j];
            }
        }

        for (0..Network.hidden_size2) |i| {
            for (0..Network.hidden_size1) |j| {
                self.weights2[i * Network.hidden_size1 + j] += learning_rate * hidden2_delta[i] * self.hidden1[j];
            }
        }

        for (0..Network.hidden_size1) |i| {
            for (0..Network.image_size) |j| {
                self.weights1[i * Network.image_size + j] += learning_rate * hidden1_delta[i] * input[j];
            }
        }
    }

    /// Return the index of the greatest value in the output layer.
    pub fn predict(self: *const Network) usize {
        var max_index: usize = 0;
        var max_value: f64 = self.output[0];

        for (1..Network.output_size) |i| {
            if (self.output[i] > max_value) {
                max_value = self.output[i];
                max_index = i;
            }
        }
        return max_index;
    }

    /// Save the network's parameters to a file in your current working directory.
    pub fn save(self: *const Network, file_name: []const u8) !void {
        return self.saveToDir(std.fs.cwd(), file_name);
    }

    /// Save the network's parameters to a file in `dir`.
    /// The format is one decimal number per line: weights1, weights2,
    /// weights3, biases1, biases2, biases3.
    pub fn saveToDir(self: *const Network, dir: std.fs.Dir, file_name: []const u8) !void {
        const file = try dir.createFile(file_name, .{ .truncate = true });
        defer file.close();
        var buffered = std.io.bufferedWriter(file.writer());
        const writer = buffered.writer();

        const arrays = [_][]const f64{
            &self.weights1, &self.weights2, &self.weights3,
            &self.biases1,  &self.biases2,  &self.biases3,
        };
        for (arrays) |array| {
            for (array) |value| {
                // Scientific notation is the shortest form that round-trips
                // exactly and has a bounded length.
                try writer.print("{e}\n", .{value});
            }
        }
        try buffered.flush();
    }

    /// Load the network's parameters from a file in your current working directory.
    pub fn load(self: *Network, file_name: []const u8) !void {
        return self.loadFromDir(std.fs.cwd(), file_name);
    }

    /// Load the network's parameters from a file in `dir`.
    pub fn loadFromDir(self: *Network, dir: std.fs.Dir, file_name: []const u8) !void {
        const file = try dir.openFile(file_name, .{});
        defer file.close();
        var buffered = std.io.bufferedReader(file.reader());
        const reader = buffered.reader();
        var buffer: [64]u8 = undefined;

        const arrays = [_][]f64{
            &self.weights1, &self.weights2, &self.weights3,
            &self.biases1,  &self.biases2,  &self.biases3,
        };
        for (arrays) |array| {
            for (array) |*value| {
                const line = try reader.readUntilDelimiterOrEof(&buffer, '\n') orelse {
                    return error.UnexpectedEndOfFile;
                };
                value.* = try std.fmt.parseFloat(f64, std.mem.trimRight(u8, line, "\r"));
            }
        }
    }
};

/// ReLU activation function.
/// ReLU(x) = max(0, x).
pub fn relu(x: f64) f64 {
    return if (x > 0.0) x else 0.0;
}

/// Derivative of the ReLU activation function.
/// (d/dx)ReLU(x) = { 1, x > 0
///                 { 0, x <= 0
pub fn reluDerivative(x: f64) f64 {
    return if (x > 0.0) 1.0 else 0.0;
}

/// Convert 8-bit pixels to network inputs in [0, 1].
pub fn normalize(pixels: *const [Network.image_size]u8, out: *[Network.image_size]f64) void {
    for (pixels, out) |pixel, *value| {
        value.* = @as(f64, @floatFromInt(pixel)) / 255.0;
    }
}

//  .     .   .      o       .          .       *  . .     .
//    .  *  |     .    .==============  .     .   .     * .    .
//        --o--         | unit tests |     *    |      ..    .
//     *    |       *  .==============   .    --*--  .     *  .
//  .     .    .    .   . . .      .        .   |   .    .  .

// Run with `zig build test` from the project root so that `raw/` is found.

const testing = std.testing;

test "weights and biases are initialized within their limits" {
    var net = Network.initSeeded(1);
    net.initializeWeights();
    net.initializeBiases();

    const limit1 = std.math.sqrt(6.0 / @as(f64, Network.image_size));
    var any_nonzero = false;
    for (net.weights1) |w| {
        try testing.expect(@abs(w) <= limit1);
        if (w != 0) any_nonzero = true;
    }
    try testing.expect(any_nonzero);
    for (net.biases1) |b| try testing.expect(b >= 0 and b <= 0.01);
}

test "forward pass produces a probability distribution" {
    var net = Network.initSeeded(2);
    net.initializeWeights();
    net.initializeBiases();

    const input = [_]f64{0.5} ** Network.image_size;
    net.forward(&input, 0.0, .Inference);

    var sum: f64 = 0;
    for (net.output) |p| {
        try testing.expect(p >= 0 and p <= 1);
        sum += p;
    }
    try testing.expectApproxEqAbs(@as(f64, 1.0), sum, 1e-9);
}

test "dropout masks differ between passes and are disabled for inference" {
    var net = Network.initSeeded(3);
    net.initializeWeights();
    const input = [_]f64{0.5} ** Network.image_size;

    net.forward(&input, 0.5, .Training);
    const first = net.mask2;
    for (first) |m| try testing.expect(m == 0.0 or m == 2.0);
    net.forward(&input, 0.5, .Training);
    try testing.expect(!std.mem.eql(f64, &first, &net.mask2));

    net.forward(&input, 0.5, .Inference);
    for (net.mask2) |m| try testing.expectEqual(@as(f64, 1.0), m);
}

test "save and load round-trip" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var net = Network.initSeeded(4);
    net.initializeWeights();
    net.initializeBiases();
    try net.saveToDir(tmp.dir, "model.bin");

    var loaded = Network.initSeeded(5);
    try loaded.loadFromDir(tmp.dir, "model.bin");

    try testing.expectEqualSlices(f64, &net.weights1, &loaded.weights1);
    try testing.expectEqualSlices(f64, &net.weights2, &loaded.weights2);
    try testing.expectEqualSlices(f64, &net.weights3, &loaded.weights3);
    try testing.expectEqualSlices(f64, &net.biases1, &loaded.biases1);
    try testing.expectEqualSlices(f64, &net.biases2, &loaded.biases2);
    try testing.expectEqualSlices(f64, &net.biases3, &loaded.biases3);
}

test "training reduces the loss" {
    const allocator = testing.allocator;

    const images = try mnist_loader.loadImages(allocator, "raw/train-images-idx3-ubyte");
    defer images.deinit(allocator);
    const labels = try mnist_loader.loadLabels(allocator, "raw/train-labels-idx1-ubyte");
    defer allocator.free(labels);

    var net = Network.initSeeded(6);
    net.initializeWeights();
    net.initializeBiases();

    const samples = 4000;
    const window = 1000;
    var first_loss: f64 = 0.0;
    var last_loss: f64 = 0.0;
    var input: [Network.image_size]f64 = undefined;
    for (0..samples) |i| {
        normalize(images.get(i), &input);
        net.forward(&input, 0.0, .Training);
        if (i < window) first_loss += net.cost(labels[i]);
        if (i >= samples - window) last_loss += net.cost(labels[i]);
        net.backpropagate(&input, labels[i], 1.6e-3);
    }

    try testing.expect(std.math.isFinite(last_loss));
    try testing.expect(last_loss < first_loss * 0.6);
}
