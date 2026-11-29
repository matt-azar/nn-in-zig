//! A fully connected neural network with a configurable number of layers,
//! trained by stochastic gradient descent on a softmax / cross-entropy loss.
const std = @import("std");
const Io = std.Io;

/// Activation function of a hidden layer.
pub const Activation = enum(u8) {
    relu = 0,
    leaky_relu = 1,
    sigmoid = 2,
    tanh = 3,

    pub const leaky_slope = 0.01;

    pub fn label(self: Activation) []const u8 {
        return switch (self) {
            .relu => "ReLU",
            .leaky_relu => "Leaky ReLU",
            .sigmoid => "Sigmoid",
            .tanh => "Tanh",
        };
    }

    pub fn next(self: Activation) Activation {
        return switch (self) {
            .relu => .leaky_relu,
            .leaky_relu => .sigmoid,
            .sigmoid => .tanh,
            .tanh => .relu,
        };
    }
};

/// Size and activation of one hidden layer.
pub const LayerSpec = struct {
    size: u32,
    activation: Activation = .relu,
};

pub const max_hidden_layers = 8;
pub const max_layer_size = 4096;

/// The phase of the neural network, either training or inference.
/// In training phase, dropout is applied to the hidden layers.
/// https://en.wikipedia.org/wiki/Dilution_(neural_networks)
pub const Phase = enum { Training, Inference };

/// The network used by the application.
pub const Network = NetworkOf(f32);

/// Returns a network type that computes with the given floating point type.
/// The application uses `f32` for speed; the gradient checks in the tests
/// use `f64` for precision.
pub fn NetworkOf(comptime Float: type) type {
    return struct {
        const Self = @This();

        pub const Layer = struct {
            inputs: usize,
            outputs: usize,
            /// Not used by the output layer, which is always softmax.
            activation: Activation,
            /// Row-major: the weights into output neuron `i` are
            /// `weights[i * inputs ..][0..inputs]`.
            weights: []Float,
            biases: []Float,
            /// Outputs of the layer from the most recent forward pass.
            activations: []Float,
            /// Derivative of each output with respect to its weighted input,
            /// including the dropout mask.
            derivative: []Float,
            /// Derivative of the loss with respect to each weighted input,
            /// from the most recent `computeGradients`.
            delta: []Float,

            pub fn row(self: *const Layer, neuron: usize) []Float {
                return self.weights[neuron * self.inputs ..][0..self.inputs];
            }
        };

        arena: std.heap.ArenaAllocator,
        input_size: usize,
        /// The hidden layers followed by the output layer.
        layers: []Layer,
        /// Random number generator used for initialization and dropout.
        prng: std.Random.DefaultPrng,

        /// Creates a network with all weights and biases set to zero.
        /// `seed` seeds the random number generator used for initialization
        /// and dropout; a fixed seed makes runs reproducible.
        pub fn init(
            allocator: std.mem.Allocator,
            input_size: usize,
            hidden: []const LayerSpec,
            output_size: usize,
            seed: u64,
        ) !Self {
            if (input_size == 0 or input_size > 1 << 20) return error.InvalidArchitecture;
            if (output_size < 2 or output_size > max_layer_size) return error.InvalidArchitecture;
            if (hidden.len > max_hidden_layers) return error.InvalidArchitecture;
            for (hidden) |spec| {
                if (spec.size == 0 or spec.size > max_layer_size) return error.InvalidArchitecture;
            }

            var arena = std.heap.ArenaAllocator.init(allocator);
            errdefer arena.deinit();
            const a = arena.allocator();

            const layers = try a.alloc(Layer, hidden.len + 1);
            var inputs = input_size;
            for (layers, 0..) |*layer, i| {
                const is_output = i == hidden.len;
                const outputs: usize = if (is_output) output_size else hidden[i].size;
                layer.* = .{
                    .inputs = inputs,
                    .outputs = outputs,
                    .activation = if (is_output) .relu else hidden[i].activation,
                    .weights = try a.alloc(Float, inputs * outputs),
                    .biases = try a.alloc(Float, outputs),
                    .activations = try a.alloc(Float, outputs),
                    .derivative = try a.alloc(Float, outputs),
                    .delta = try a.alloc(Float, outputs),
                };
                @memset(layer.weights, 0);
                @memset(layer.biases, 0);
                @memset(layer.activations, 0);
                @memset(layer.derivative, 1);
                @memset(layer.delta, 0);
                inputs = outputs;
            }

            return .{
                .arena = arena,
                .input_size = input_size,
                .layers = layers,
                .prng = std.Random.DefaultPrng.init(seed),
            };
        }

        pub fn deinit(self: *Self) void {
            self.arena.deinit();
            self.* = undefined;
        }

        pub fn outputSize(self: *const Self) usize {
            return self.layers[self.layers.len - 1].outputs;
        }

        pub fn hiddenLayers(self: *const Self) []const Layer {
            return self.layers[0 .. self.layers.len - 1];
        }

        /// The class probabilities from the most recent forward pass.
        pub fn output(self: *const Self) []const Float {
            return self.layers[self.layers.len - 1].activations;
        }

        pub fn parameterCount(self: *const Self) usize {
            var count: usize = 0;
            for (self.layers) |layer| count += layer.weights.len + layer.biases.len;
            return count;
        }

        pub fn sameArchitecture(self: *const Self, other: *const Self) bool {
            if (self.input_size != other.input_size or self.layers.len != other.layers.len) return false;
            for (self.layers, other.layers, 0..) |a, b, i| {
                if (a.outputs != b.outputs) return false;
                if (i + 1 < self.layers.len and a.activation != b.activation) return false;
            }
            return true;
        }

        /// Copies the weights and biases of a network with the same architecture.
        pub fn copyParametersFrom(self: *Self, other: *const Self) void {
            std.debug.assert(self.sameArchitecture(other));
            for (self.layers, other.layers) |*dst, src| {
                @memcpy(dst.weights, src.weights);
                @memcpy(dst.biases, src.biases);
            }
        }

        /// Creates an independent copy with the same architecture and parameters.
        pub fn clone(self: *const Self, allocator: std.mem.Allocator) !Self {
            var specs: [max_hidden_layers]LayerSpec = undefined;
            const hidden = self.hiddenLayers();
            for (hidden, 0..) |layer, i| specs[i] = .{ .size = @intCast(layer.outputs), .activation = layer.activation };
            var copy = try Self.init(allocator, self.input_size, specs[0..hidden.len], self.outputSize(), 0);
            copy.copyParametersFrom(self);
            copy.prng = self.prng;
            return copy;
        }

        /// Writes the layer sizes, e.g. "784-32-64-10", into `buffer`.
        pub fn describe(self: *const Self, buffer: []u8) []const u8 {
            var writer: Io.Writer = .fixed(buffer);
            writer.print("{d}", .{self.input_size}) catch {};
            for (self.layers) |layer| writer.print("-{d}", .{layer.outputs}) catch {};
            return writer.buffered();
        }

        /// Initializes the weights uniformly in (-limit, limit) and the
        /// biases uniformly in [0, 0.01]. For ReLU-like layers and the output
        /// layer the limit is sqrt(6 / fan_in) (He initialization); for
        /// sigmoid and tanh layers it is sqrt(6 / (fan_in + fan_out)) (Xavier
        /// initialization).
        pub fn initializeParameters(self: *Self) void {
            const random = self.prng.random();
            for (self.layers, 0..) |*layer, i| {
                const is_output = i + 1 == self.layers.len;
                const fan_in: Float = @floatFromInt(layer.inputs);
                const fan_out: Float = @floatFromInt(layer.outputs);
                const saturating = !is_output and (layer.activation == .sigmoid or layer.activation == .tanh);
                const limit = if (saturating) @sqrt(6.0 / (fan_in + fan_out)) else @sqrt(6.0 / fan_in);
                for (layer.weights) |*w| w.* = random.float(Float) * (2.0 * limit) - limit;
                for (layer.biases) |*b| b.* = random.float(Float) / 100;
            }
        }

        /// Runs a forward pass, leaving the class probabilities in `output()`.
        /// `dropout_rate` must be in [0, 1) and only has an effect in the
        /// training phase.
        pub fn forward(self: *Self, input: []const Float, dropout_rate: Float, phase: Phase) void {
            std.debug.assert(input.len == self.input_size);
            std.debug.assert(dropout_rate >= 0.0 and dropout_rate < 1.0);
            const use_dropout = phase == .Training and dropout_rate > 0.0;
            // "Inverted" dropout: kept activations are scaled so that their
            // expected value is the same during training and inference.
            const keep_scale: Float = 1.0 / (1.0 - dropout_rate);
            const random = self.prng.random();

            var layer_input = input;
            for (self.layers, 0..) |*layer, index| {
                const is_output = index + 1 == self.layers.len;
                for (layer.activations, layer.derivative, layer.biases, 0..) |*activation, *derivative, bias, i| {
                    const z = bias + dot(layer.row(i), layer_input);
                    if (is_output) {
                        activation.* = z;
                        continue;
                    }
                    const a = activate(layer.activation, z);
                    const mask: Float = if (!use_dropout) 1.0 else if (random.float(Float) >= dropout_rate) keep_scale else 0.0;
                    activation.* = a * mask;
                    derivative.* = activationDerivative(layer.activation, a) * mask;
                }
                layer_input = layer.activations;
            }

            softmax(self.layers[self.layers.len - 1].activations);
        }

        /// The cross-entropy loss of the most recent forward pass.
        pub fn cost(self: *const Self, target_label: usize) Float {
            const epsilon = 1e-9; // Small value to prevent log(0)
            return -@log(self.output()[target_label] + epsilon);
        }

        /// Return the index of the greatest value in the output layer.
        pub fn predict(self: *const Self) usize {
            const out = self.output();
            var max_index: usize = 0;
            for (out, 0..) |value, i| {
                if (value > out[max_index]) max_index = i;
            }
            return max_index;
        }

        /// Computes the gradient of the loss by backpropagation, leaving
        /// dLoss/dz of every neuron in the `delta` of its layer.
        /// Must be called right after `forward`.
        pub fn computeGradients(self: *Self, target_label: usize) void {
            // For softmax with cross-entropy, dLoss/dz is simply (output - target).
            const last = &self.layers[self.layers.len - 1];
            for (last.delta, last.activations, 0..) |*delta, probability, i| {
                const target: Float = if (i == target_label) 1.0 else 0.0;
                delta.* = probability - target;
            }

            var index = self.layers.len - 1;
            while (index > 0) : (index -= 1) {
                const next = &self.layers[index];
                const layer = &self.layers[index - 1];
                @memset(layer.delta, 0);
                for (next.delta, 0..) |next_delta, i| axpy(layer.delta, next_delta, next.row(i));
                for (layer.delta, layer.derivative) |*delta, derivative| delta.* *= derivative;
            }
        }

        /// dLoss/dWeight for the weight from input `j` into neuron `i` of
        /// layer `layer_index`. Valid after `computeGradients`; `input` must
        /// be the input of the forward pass.
        pub fn weightGradient(self: *const Self, input: []const Float, layer_index: usize, i: usize, j: usize) Float {
            const layer_input = if (layer_index == 0) input else self.layers[layer_index - 1].activations;
            return self.layers[layer_index].delta[i] * layer_input[j];
        }

        /// Takes one gradient descent step using the gradients from
        /// `computeGradients`. `input` must be the input of the forward pass.
        pub fn applyGradients(self: *Self, input: []const Float, learning_rate: Float) void {
            var layer_input = input;
            for (self.layers) |*layer| {
                for (layer.delta, layer.biases, 0..) |delta, *bias, i| {
                    if (delta == 0) continue;
                    bias.* -= learning_rate * delta;
                    axpy(layer.row(i), -learning_rate * delta, layer_input);
                }
                layer_input = layer.activations;
            }
        }

        /// Computes the gradient of the loss and uses it to update the
        /// weights and biases. Must be called right after `forward` with the
        /// same input.
        pub fn backpropagate(self: *Self, input: []const Float, target_label: usize, learning_rate: Float) void {
            self.computeGradients(target_label);
            self.applyGradients(input, learning_rate);
        }

        // ---- saving and loading ----
        //
        // File format (all integers little-endian):
        //   magic            4 bytes  "NNZ1"
        //   float bits       u8       32 or 64
        //   input size       u32
        //   hidden layers    u32      number of hidden layers
        //   per hidden layer:  size u32, activation u8
        //   output size      u32
        //   per layer (hidden layers, then the output layer):
        //     weights (row-major), then biases, as little-endian floats

        const magic = "NNZ1";

        /// Saves the architecture and parameters to a file in `dir`.
        pub fn saveToDir(self: *const Self, dir: Io.Dir, io: Io, file_name: []const u8) !void {
            comptime std.debug.assert(@import("builtin").cpu.arch.endian() == .little);

            const file = try dir.createFile(io, file_name, .{ .truncate = true });
            defer file.close(io);
            var write_buffer: [4096]u8 = undefined;
            var file_writer = file.writer(io, &write_buffer);
            const writer = &file_writer.interface;

            try writer.writeAll(magic);
            try writer.writeByte(@bitSizeOf(Float));
            try writeU32(writer, @intCast(self.input_size));
            const hidden = self.hiddenLayers();
            try writeU32(writer, @intCast(hidden.len));
            for (hidden) |layer| {
                try writeU32(writer, @intCast(layer.outputs));
                try writer.writeByte(@backingInt(layer.activation));
            }
            try writeU32(writer, @intCast(self.outputSize()));
            for (self.layers) |layer| {
                try writer.writeAll(std.mem.sliceAsBytes(layer.weights));
                try writer.writeAll(std.mem.sliceAsBytes(layer.biases));
            }
            try writer.flush();
        }

        /// Loads a network saved by `saveToDir`. The architecture comes from
        /// the file. The caller owns the result.
        pub fn loadFromDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, file_name: []const u8) !Self {
            const file = try dir.openFile(io, file_name, .{});
            defer file.close(io);
            var read_buffer: [4096]u8 = undefined;
            var file_reader = file.reader(io, &read_buffer);
            const reader = &file_reader.interface;

            const file_magic = reader.takeArray(magic.len) catch return error.InvalidModelFile;
            if (!std.mem.eql(u8, file_magic, magic)) return error.InvalidModelFile;
            const float_bits = reader.takeByte() catch return error.InvalidModelFile;
            if (float_bits != @bitSizeOf(Float)) return error.UnsupportedFloatType;

            const input_size = try readU32(reader);
            const hidden_count = try readU32(reader);
            if (hidden_count > max_hidden_layers) return error.InvalidModelFile;
            var specs: [max_hidden_layers]LayerSpec = undefined;
            for (specs[0..hidden_count]) |*spec| {
                const size = try readU32(reader);
                const activation_byte = reader.takeByte() catch return error.InvalidModelFile;
                const activation = std.enums.fromInt(Activation, activation_byte) orelse return error.InvalidModelFile;
                spec.* = .{ .size = size, .activation = activation };
            }
            const output_size = try readU32(reader);

            var network = Self.init(allocator, input_size, specs[0..hidden_count], output_size, 0) catch |err| switch (err) {
                error.InvalidArchitecture => return error.InvalidModelFile,
                else => |e| return e,
            };
            errdefer network.deinit();
            for (network.layers) |layer| {
                reader.readSliceAll(std.mem.sliceAsBytes(layer.weights)) catch return error.InvalidModelFile;
                reader.readSliceAll(std.mem.sliceAsBytes(layer.biases)) catch return error.InvalidModelFile;
            }
            for (network.layers) |layer| {
                for (layer.weights) |w| if (!std.math.isFinite(w)) return error.InvalidModelFile;
                for (layer.biases) |b| if (!std.math.isFinite(b)) return error.InvalidModelFile;
            }
            return network;
        }

        /// Loads a model in the text format used by earlier versions of this
        /// program: one decimal number per line, for a 784-32-64-10 ReLU
        /// network, ordered weights1, weights2, weights3, biases1, biases2,
        /// biases3.
        pub fn loadLegacyText(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, file_name: []const u8) !Self {
            const file = try dir.openFile(io, file_name, .{});
            defer file.close(io);
            var read_buffer: [4096]u8 = undefined;
            var file_reader = file.reader(io, &read_buffer);
            const reader = &file_reader.interface;

            const hidden = [_]LayerSpec{ .{ .size = 32 }, .{ .size = 64 } };
            var network = try Self.init(allocator, 784, &hidden, 10, 0);
            errdefer network.deinit();

            const arrays = [_][]Float{
                network.layers[0].weights, network.layers[1].weights, network.layers[2].weights,
                network.layers[0].biases,  network.layers[1].biases,  network.layers[2].biases,
            };
            for (arrays) |array| {
                for (array) |*value| {
                    const line = (reader.takeDelimiter('\n') catch return error.InvalidModelFile) orelse
                        return error.InvalidModelFile;
                    value.* = std.fmt.parseFloat(Float, std.mem.trimEnd(u8, line, "\r")) catch
                        return error.InvalidModelFile;
                }
            }
            return network;
        }

        // ---- numeric helpers ----

        const vector_length = 8;
        const Vector = @Vector(vector_length, Float);

        /// Dot product, vectorized with two accumulators.
        fn dot(a: []const Float, b: []const Float) Float {
            std.debug.assert(a.len == b.len);
            var sum0: Vector = @splat(0);
            var sum1: Vector = @splat(0);
            var i: usize = 0;
            while (i + 2 * vector_length <= a.len) : (i += 2 * vector_length) {
                const a0: Vector = a[i..][0..vector_length].*;
                const b0: Vector = b[i..][0..vector_length].*;
                const a1: Vector = a[i + vector_length ..][0..vector_length].*;
                const b1: Vector = b[i + vector_length ..][0..vector_length].*;
                sum0 += a0 * b0;
                sum1 += a1 * b1;
            }
            var sum: Float = @reduce(.Add, sum0 + sum1);
            while (i < a.len) : (i += 1) sum += a[i] * b[i];
            return sum;
        }

        /// y += alpha * x
        fn axpy(y: []Float, alpha: Float, x: []const Float) void {
            std.debug.assert(y.len == x.len);
            const alphas: Vector = @splat(alpha);
            var i: usize = 0;
            while (i + vector_length <= y.len) : (i += vector_length) {
                const xv: Vector = x[i..][0..vector_length].*;
                const yv: Vector = y[i..][0..vector_length].*;
                y[i..][0..vector_length].* = yv + alphas * xv;
            }
            while (i < y.len) : (i += 1) y[i] += alpha * x[i];
        }

        fn activate(activation: Activation, z: Float) Float {
            return switch (activation) {
                .relu => if (z > 0.0) z else 0.0,
                .leaky_relu => if (z > 0.0) z else Activation.leaky_slope * z,
                .sigmoid => 1.0 / (1.0 + @exp(-z)),
                .tanh => std.math.tanh(z),
            };
        }

        /// Derivative of the activation function, expressed in terms of its
        /// output `a`.
        fn activationDerivative(activation: Activation, a: Float) Float {
            return switch (activation) {
                .relu => if (a > 0.0) 1.0 else 0.0,
                .leaky_relu => if (a > 0.0) 1.0 else Activation.leaky_slope,
                .sigmoid => a * (1.0 - a),
                .tanh => 1.0 - a * a,
            };
        }

        /// Replaces the values with their softmax, in place.
        fn softmax(values: []Float) void {
            var max = values[0];
            for (values[1..]) |x| {
                if (x > max) max = x;
            }
            var sum: Float = 0.0;
            for (values) |*x| {
                x.* = @exp(x.* - max);
                sum += x.*;
            }
            for (values) |*x| x.* /= sum;
        }
    };
}

fn writeU32(writer: *Io.Writer, value: u32) !void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, value, .little);
    try writer.writeAll(&bytes);
}

fn readU32(reader: *Io.Reader) !u32 {
    const bytes = reader.takeArray(4) catch return error.InvalidModelFile;
    return std.mem.readInt(u32, bytes, .little);
}

/// Parses a list of hidden layer sizes such as "32, 64" (separated by commas
/// or spaces; an empty list means no hidden layers) into `out`, giving every
/// layer the same activation.
pub fn parseHiddenLayers(
    text: []const u8,
    activation: Activation,
    max_size: u32,
    out: *[max_hidden_layers]LayerSpec,
) error{ TooManyLayers, InvalidLayerSize }![]LayerSpec {
    var count: usize = 0;
    var tokens = std.mem.tokenizeAny(u8, text, ", ");
    while (tokens.next()) |token| {
        if (count == out.len) return error.TooManyLayers;
        const size = std.fmt.parseInt(u32, token, 10) catch return error.InvalidLayerSize;
        if (size == 0 or size > max_size) return error.InvalidLayerSize;
        out[count] = .{ .size = size, .activation = activation };
        count += 1;
    }
    return out[0..count];
}

/// Convert 8-bit pixels to network inputs in [0, 1].
pub fn normalize(pixels: []const u8, out: []f32) void {
    for (pixels, out) |pixel, *value| {
        value.* = @as(f32, @floatFromInt(pixel)) / 255.0;
    }
}

//  .     .   .      o       .          .       *  . .     .
//    .  *  |     .    .==============  .     .   .     * .    .
//        --o--         | unit tests |     *    |      ..    .
//     *    |       *  .==============   .    --*--  .     *  .
//  .     .    .    .   . . .      .        .   |   .    .  .

// Run with `zig build test` from the project root so that `raw/` is found.

const testing = std.testing;
const mnist_loader = @import("mnist_loader.zig");

const mnist_hidden = [_]LayerSpec{ .{ .size = 32 }, .{ .size = 64 } };

test "hidden layer lists are parsed" {
    var buffer: [max_hidden_layers]LayerSpec = undefined;

    const two = try parseHiddenLayers("32, 64", .tanh, 1024, &buffer);
    try testing.expectEqual(@as(usize, 2), two.len);
    try testing.expectEqual(@as(u32, 32), two[0].size);
    try testing.expectEqual(@as(u32, 64), two[1].size);
    try testing.expectEqual(Activation.tanh, two[1].activation);

    try testing.expectEqual(@as(usize, 3), (try parseHiddenLayers(" 8 8,8 ", .relu, 1024, &buffer)).len);
    try testing.expectEqual(@as(usize, 0), (try parseHiddenLayers("", .relu, 1024, &buffer)).len);
    try testing.expectError(error.InvalidLayerSize, parseHiddenLayers("32, 0", .relu, 1024, &buffer));
    try testing.expectError(error.InvalidLayerSize, parseHiddenLayers("2000", .relu, 1024, &buffer));
    try testing.expectError(error.TooManyLayers, parseHiddenLayers("1,2,3,4,5,6,7,8,9", .relu, 1024, &buffer));
}

test "layers are sized and connected as specified" {
    const hidden = [_]LayerSpec{ .{ .size = 5, .activation = .tanh }, .{ .size = 7, .activation = .sigmoid }, .{ .size = 4 } };
    var net = try Network.init(testing.allocator, 12, &hidden, 3, 1);
    defer net.deinit();

    try testing.expectEqual(@as(usize, 4), net.layers.len);
    try testing.expectEqual(@as(usize, 12), net.layers[0].inputs);
    try testing.expectEqual(@as(usize, 5), net.layers[1].inputs);
    try testing.expectEqual(@as(usize, 7), net.layers[2].inputs);
    try testing.expectEqual(@as(usize, 4), net.layers[3].inputs);
    try testing.expectEqual(@as(usize, 3), net.outputSize());
    try testing.expectEqual(@as(usize, 12 * 5 + 5 + 5 * 7 + 7 + 7 * 4 + 4 + 4 * 3 + 3), net.parameterCount());

    var buffer: [64]u8 = undefined;
    try testing.expectEqualStrings("12-5-7-4-3", net.describe(&buffer));
}

test "a network with no hidden layers works" {
    var net = try Network.init(testing.allocator, 4, &.{}, 3, 1);
    defer net.deinit();
    net.initializeParameters();
    const input = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    for (0..200) |_| {
        net.forward(&input, 0.0, .Training);
        net.backpropagate(&input, 2, 0.1);
    }
    net.forward(&input, 0.0, .Inference);
    try testing.expectEqual(@as(usize, 2), net.predict());
}

test "invalid architectures are rejected" {
    try testing.expectError(error.InvalidArchitecture, Network.init(testing.allocator, 0, &.{}, 3, 1));
    try testing.expectError(error.InvalidArchitecture, Network.init(testing.allocator, 4, &.{}, 1, 1));
    try testing.expectError(error.InvalidArchitecture, Network.init(testing.allocator, 4, &.{.{ .size = 0 }}, 3, 1));
}

test "weights and biases are initialized within their limits" {
    var net = try Network.init(testing.allocator, 784, &mnist_hidden, 10, 1);
    defer net.deinit();
    net.initializeParameters();

    const limit = @sqrt(6.0 / 784.0);
    var any_nonzero = false;
    for (net.layers[0].weights) |w| {
        try testing.expect(@abs(w) <= limit);
        if (w != 0) any_nonzero = true;
    }
    try testing.expect(any_nonzero);
    for (net.layers[0].biases) |b| try testing.expect(b >= 0 and b <= 0.01);
}

test "forward pass produces a probability distribution" {
    var net = try Network.init(testing.allocator, 784, &mnist_hidden, 10, 2);
    defer net.deinit();
    net.initializeParameters();

    const input: [784]f32 = @splat(0.5);
    net.forward(&input, 0.0, .Inference);

    var sum: f32 = 0;
    for (net.output()) |p| {
        try testing.expect(p >= 0 and p <= 1);
        sum += p;
    }
    try testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
}

test "dropout differs between passes and is disabled for inference" {
    var net = try Network.init(testing.allocator, 784, &mnist_hidden, 10, 3);
    defer net.deinit();
    net.initializeParameters();
    const input: [784]f32 = @splat(0.5);
    const hidden = net.layers[1];
    const first = try testing.allocator.alloc(f32, hidden.outputs);
    defer testing.allocator.free(first);

    net.forward(&input, 0.5, .Training);
    @memcpy(first, hidden.derivative);
    var dropped: usize = 0;
    for (hidden.derivative, hidden.activations) |derivative, activation| {
        // Kept ReLU units have derivative 2 (the keep scale); dropped units have zero output.
        try testing.expect(derivative == 0.0 or derivative == 2.0);
        if (derivative == 0.0) {
            try testing.expectEqual(@as(f32, 0.0), activation);
            dropped += 1;
        }
    }
    try testing.expect(dropped > 0);
    net.forward(&input, 0.5, .Training);
    try testing.expect(!std.mem.eql(f32, first, hidden.derivative));

    net.forward(&input, 0.5, .Inference);
    for (hidden.derivative) |derivative| try testing.expect(derivative == 0.0 or derivative == 1.0);
}

/// Compares every gradient from backpropagation with a numerical estimate
/// (central differences) on a small double-precision network.
fn checkGradients(hidden: []const LayerSpec, seed: u64) !void {
    const Net = NetworkOf(f64);
    const input_size = 6;
    const output_size = 4;
    var net = try Net.init(testing.allocator, input_size, hidden, output_size, seed);
    defer net.deinit();
    net.initializeParameters();

    var prng = std.Random.DefaultPrng.init(seed +% 100);
    const random = prng.random();
    var input: [input_size]f64 = undefined;
    for (&input) |*x| x.* = random.float(f64) * 2.0 - 1.0;
    const label = random.uintLessThan(usize, output_size);

    net.forward(&input, 0.0, .Training);
    net.computeGradients(label);

    const step = 1e-6;
    var checked: usize = 0;
    for (net.layers, 0..) |layer, layer_index| {
        for (0..layer.outputs) |i| {
            // Weights.
            for (0..layer.inputs) |j| {
                const analytic = net.weightGradient(&input, layer_index, i, j);
                const weight = &layer.weights[i * layer.inputs + j];
                const original = weight.*;
                weight.* = original + step;
                net.forward(&input, 0.0, .Inference);
                const loss_plus = net.cost(label);
                weight.* = original - step;
                net.forward(&input, 0.0, .Inference);
                const loss_minus = net.cost(label);
                weight.* = original;
                const numeric = (loss_plus - loss_minus) / (2.0 * step);
                try testing.expectApproxEqAbs(numeric, analytic, 1e-6 + 1e-5 * @abs(numeric));
                checked += 1;
            }
            // Bias: its gradient is the delta itself.
            const analytic = layer.delta[i];
            const bias = &layer.biases[i];
            const original = bias.*;
            bias.* = original + step;
            net.forward(&input, 0.0, .Inference);
            const loss_plus = net.cost(label);
            bias.* = original - step;
            net.forward(&input, 0.0, .Inference);
            const loss_minus = net.cost(label);
            bias.* = original;
            const numeric = (loss_plus - loss_minus) / (2.0 * step);
            try testing.expectApproxEqAbs(numeric, analytic, 1e-6 + 1e-5 * @abs(numeric));
            checked += 1;
        }
    }
    try testing.expectEqual(net.parameterCount(), checked);
}

test "gradient check: every activation function" {
    for ([_]Activation{ .relu, .leaky_relu, .sigmoid, .tanh }) |activation| {
        const hidden = [_]LayerSpec{ .{ .size = 5, .activation = activation }, .{ .size = 7, .activation = activation } };
        try checkGradients(&hidden, 11);
        try checkGradients(&hidden, 12);
    }
}

test "gradient check: mixed activations, one layer, and no hidden layers" {
    const mixed = [_]LayerSpec{
        .{ .size = 8, .activation = .tanh },
        .{ .size = 6, .activation = .leaky_relu },
        .{ .size = 5, .activation = .sigmoid },
        .{ .size = 4, .activation = .relu },
    };
    try checkGradients(&mixed, 21);
    try checkGradients(&.{.{ .size = 9, .activation = .tanh }}, 22);
    try checkGradients(&.{}, 23);
}

test "a gradient step reduces the loss" {
    var net = try Network.init(testing.allocator, 6, &.{.{ .size = 8, .activation = .tanh }}, 3, 5);
    defer net.deinit();
    net.initializeParameters();
    const input = [_]f32{ 0.3, -0.2, 0.8, 0.1, -0.5, 0.9 };

    net.forward(&input, 0.0, .Training);
    const before = net.cost(1);
    net.backpropagate(&input, 1, 0.05);
    net.forward(&input, 0.0, .Inference);
    try testing.expect(net.cost(1) < before);
}

test "save and load round-trip keeps architecture and parameters" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const hidden = [_]LayerSpec{ .{ .size = 9, .activation = .tanh }, .{ .size = 5, .activation = .leaky_relu } };
    var net = try Network.init(testing.allocator, 20, &hidden, 4, 4);
    defer net.deinit();
    net.initializeParameters();
    try net.saveToDir(tmp.dir, testing.io, "model");

    var loaded = try Network.loadFromDir(testing.allocator, tmp.dir, testing.io, "model");
    defer loaded.deinit();

    try testing.expect(net.sameArchitecture(&loaded));
    try testing.expectEqual(Activation.tanh, loaded.layers[0].activation);
    try testing.expectEqual(Activation.leaky_relu, loaded.layers[1].activation);
    for (net.layers, loaded.layers) |a, b| {
        try testing.expectEqualSlices(f32, a.weights, b.weights);
        try testing.expectEqualSlices(f32, a.biases, b.biases);
    }

    var copy = try net.clone(testing.allocator);
    defer copy.deinit();
    try testing.expect(copy.sameArchitecture(&net));
    try testing.expectEqualSlices(f32, net.layers[2].weights, copy.layers[2].weights);
}

test "files that are not models are rejected" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(testing.io, .{ .sub_path = "text", .data = "0.5\n0.25\n" });
    try testing.expectError(error.InvalidModelFile, Network.loadFromDir(testing.allocator, tmp.dir, testing.io, "text"));

    // A valid header followed by too little data.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "short", .data = "NNZ1\x20\x04\x00\x00\x00\x00\x00\x00\x00\x03\x00\x00\x00abcd" });
    try testing.expectError(error.InvalidModelFile, Network.loadFromDir(testing.allocator, tmp.dir, testing.io, "short"));

    try testing.expectError(error.FileNotFound, Network.loadFromDir(testing.allocator, tmp.dir, testing.io, "missing"));
}

test "the legacy text model loads and classifies test digits" {
    const allocator = testing.allocator;
    var net = try Network.loadLegacyText(allocator, Io.Dir.cwd(), testing.io, "mnist_model.bin");
    defer net.deinit();

    const images = try mnist_loader.loadImages(allocator, testing.io, "raw/t10k-images-idx3-ubyte");
    defer images.deinit(allocator);
    const labels = try mnist_loader.loadLabels(allocator, testing.io, "raw/t10k-labels-idx1-ubyte");
    defer allocator.free(labels);

    var input: [784]f32 = undefined;
    var correct: usize = 0;
    const count = 2000;
    for (0..count) |i| {
        normalize(images.get(i), &input);
        net.forward(&input, 0.0, .Inference);
        if (net.predict() == labels[i]) correct += 1;
    }
    try testing.expect(correct > count * 95 / 100);
}

test "training reduces the loss" {
    const allocator = testing.allocator;

    const images = try mnist_loader.loadImages(allocator, testing.io, "raw/train-images-idx3-ubyte");
    defer images.deinit(allocator);
    const labels = try mnist_loader.loadLabels(allocator, testing.io, "raw/train-labels-idx1-ubyte");
    defer allocator.free(labels);

    var net = try Network.init(allocator, 784, &mnist_hidden, 10, 6);
    defer net.deinit();
    net.initializeParameters();

    const samples = 4000;
    const window = 1000;
    var first_loss: f32 = 0.0;
    var last_loss: f32 = 0.0;
    var input: [784]f32 = undefined;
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
