//! A fully connected neural network with a configurable number of layers,
//! trained by stochastic gradient descent on a softmax / cross-entropy loss.
const std = @import("std");
const Io = std.Io;
const model_file = @import("model_file.zig");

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

/// The kinds of hidden layer.
pub const LayerKind = enum(u8) {
    /// Fully connected: every output depends on every input.
    dense = 0,
    /// Convolution with a square kernel, stride 1 and no padding.
    conv = 1,
    /// Max pooling over non-overlapping square windows.
    max_pool = 2,
};

/// What the output layer computes and which loss it is trained with. In every
/// case the derivative of the loss with respect to the weighted input of an
/// output neuron is simply (output - target).
pub const OutputKind = enum(u8) {
    /// Softmax over the outputs, with cross-entropy loss: for choosing one
    /// class out of several.
    softmax = 0,
    /// An independent sigmoid per output, with binary cross-entropy loss:
    /// for targets between 0 and 1, such as the pixels of an image.
    sigmoid = 1,
    /// No activation, with half the squared error as loss: for arbitrary
    /// numeric targets.
    linear = 2,
};

/// Description of one hidden layer.
pub const LayerSpec = struct {
    kind: LayerKind = .dense,
    /// dense: number of neurons. conv: number of filters. max_pool: side of
    /// the pooling window.
    size: u32,
    /// Not used by max_pool.
    activation: Activation = .relu,
    /// conv only: side of the square kernel.
    kernel: u32 = 3,
};

/// The dimensions of the data flowing between layers. Values are stored
/// channel by channel, each channel row by row. Dense layers treat their
/// input as a flat list and produce a flat list (1 x 1 x n).
pub const Shape = struct {
    channels: usize,
    height: usize,
    width: usize,

    pub fn flat(n: usize) Shape {
        return .{ .channels = 1, .height = 1, .width = n };
    }

    pub fn size(self: Shape) usize {
        return self.channels * self.height * self.width;
    }

    pub fn eql(a: Shape, b: Shape) bool {
        return a.channels == b.channels and a.height == b.height and a.width == b.width;
    }
};
pub const max_hidden_layers = 8;
pub const max_layer_size = 4096;
pub const max_filters = 256;
pub const max_kernel = 9;
pub const max_pool_size = 8;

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
            kind: LayerKind,
            /// The description this layer was built from. For the output
            /// layer only `size` is meaningful.
            spec: LayerSpec,
            in_shape: Shape,
            out_shape: Shape,
            /// Number of input and output values (the sizes of the shapes).
            inputs: usize,
            outputs: usize,
            /// Not used by max_pool layers or by the output layer, which is
            /// always softmax.
            activation: Activation,
            /// conv: side of the kernel. max_pool: side of the window.
            kernel: usize,
            /// dense: row-major, the weights into output neuron `i` are
            /// `weights[i * inputs ..][0..inputs]`.
            /// conv: indexed [filter][input channel][kernel row][kernel column].
            /// max_pool: empty.
            weights: []Float,
            /// dense: one per neuron. conv: one per filter. max_pool: empty.
            biases: []Float,
            /// Outputs of the layer from the most recent forward pass.
            activations: []Float,
            /// Derivative of each output with respect to its weighted input,
            /// including the dropout mask. All ones for max_pool.
            derivative: []Float,
            /// Derivative of the loss with respect to each weighted input,
            /// from the most recent `computeGradients`.
            delta: []Float,
            /// max_pool only: which input each output was taken from.
            pool_index: []u32,

            /// dense only: the weights into one neuron.
            pub fn row(self: *const Layer, neuron: usize) []Float {
                std.debug.assert(self.kind == .dense);
                return self.weights[neuron * self.inputs ..][0..self.inputs];
            }

            /// conv only: the kernel of one filter for one input channel.
            pub fn kernelWeights(self: *const Layer, filter: usize, channel: usize) []Float {
                std.debug.assert(self.kind == .conv);
                const area = self.kernel * self.kernel;
                return self.weights[(filter * self.in_shape.channels + channel) * area ..][0..area];
            }
        };
        /// Everything needed to create a network.
        pub const Config = struct {
            input_shape: Shape,
            hidden: []const LayerSpec = &.{},
            output_size: usize,
            output_kind: OutputKind = .softmax,
            /// Seeds the random number generator used for initialization
            /// and dropout; a fixed seed makes runs reproducible.
            seed: u64 = 0,
        };

        arena: std.heap.ArenaAllocator,
        input_shape: Shape,
        /// Number of input values (the size of `input_shape`).
        input_size: usize,
        /// The hidden layers followed by the output layer.
        layers: []Layer,
        output_kind: OutputKind,
        /// Random number generator used for initialization and dropout.
        prng: std.Random.DefaultPrng,

        /// Creates a network with a flat input of `input_size` values and
        /// all weights and biases set to zero. `seed` seeds the random
        /// number generator used for initialization and dropout; a fixed
        /// seed makes runs reproducible.
        pub fn init(
            allocator: std.mem.Allocator,
            input_size: usize,
            hidden: []const LayerSpec,
            output_size: usize,
            seed: u64,
        ) !Self {
            return initShaped(allocator, Shape.flat(input_size), hidden, output_size, seed);
        }

        /// Like `init`, for an input with several channels, rows and columns,
        /// as needed by convolution and pooling layers.
        pub fn initShaped(
            allocator: std.mem.Allocator,
            input_shape: Shape,
            hidden: []const LayerSpec,
            output_size: usize,
            seed: u64,
        ) !Self {
            return initConfig(allocator, .{
                .input_shape = input_shape,
                .hidden = hidden,
                .output_size = output_size,
                .seed = seed,
            });
        }

        /// Creates a network from a full description, including the kind of
        /// output layer. `init` and `initShaped` create softmax classifiers.
        pub fn initConfig(allocator: std.mem.Allocator, config: Config) !Self {
            const input_shape = config.input_shape;
            const hidden = config.hidden;
            const output_size = config.output_size;
            if (input_shape.size() == 0 or input_shape.size() > 1 << 20) return error.InvalidArchitecture;
            const min_outputs: usize = if (config.output_kind == .softmax) 2 else 1;
            if (output_size < min_outputs or output_size > max_layer_size) return error.InvalidArchitecture;
            if (hidden.len > max_hidden_layers) return error.InvalidArchitecture;

            var arena = std.heap.ArenaAllocator.init(allocator);
            errdefer arena.deinit();
            const a = arena.allocator();

            const layers = try a.alloc(Layer, hidden.len + 1);
            var shape = input_shape;
            for (layers, 0..) |*layer, i| {
                const is_output = i == hidden.len;
                const spec: LayerSpec = if (is_output) .{ .size = @intCast(output_size) } else hidden[i];

                var weight_count: usize = 0;
                var bias_count: usize = 0;
                var kernel: usize = 0;
                var out_shape: Shape = undefined;
                switch (spec.kind) {
                    .dense => {
                        if (spec.size == 0 or spec.size > max_layer_size) return error.InvalidArchitecture;
                        out_shape = Shape.flat(spec.size);
                        weight_count = shape.size() * spec.size;
                        bias_count = spec.size;
                    },
                    .conv => {
                        kernel = spec.kernel;
                        if (spec.size == 0 or spec.size > max_filters) return error.InvalidArchitecture;
                        if (kernel == 0 or kernel > max_kernel) return error.InvalidArchitecture;
                        // Convolution needs rows and columns to slide over.
                        if (kernel > shape.height or kernel > shape.width) return error.InvalidArchitecture;
                        out_shape = .{
                            .channels = spec.size,
                            .height = shape.height - kernel + 1,
                            .width = shape.width - kernel + 1,
                        };
                        weight_count = spec.size * shape.channels * kernel * kernel;
                        bias_count = spec.size;
                    },
                    .max_pool => {
                        kernel = spec.size;
                        if (kernel < 2 or kernel > max_pool_size) return error.InvalidArchitecture;
                        if (kernel > shape.height or kernel > shape.width) return error.InvalidArchitecture;
                        out_shape = .{
                            .channels = shape.channels,
                            .height = shape.height / kernel,
                            .width = shape.width / kernel,
                        };
                    },
                }
                if (out_shape.size() > 1 << 20) return error.InvalidArchitecture;

                const outputs = out_shape.size();
                layer.* = .{
                    .kind = spec.kind,
                    .spec = spec,
                    .in_shape = shape,
                    .out_shape = out_shape,
                    .inputs = shape.size(),
                    .outputs = outputs,
                    .activation = spec.activation,
                    .kernel = kernel,
                    .weights = try a.alloc(Float, weight_count),
                    .biases = try a.alloc(Float, bias_count),
                    .activations = try a.alloc(Float, outputs),
                    .derivative = try a.alloc(Float, outputs),
                    .delta = try a.alloc(Float, outputs),
                    .pool_index = try a.alloc(u32, if (spec.kind == .max_pool) outputs else 0),
                };
                @memset(layer.weights, 0);
                @memset(layer.biases, 0);
                @memset(layer.activations, 0);
                @memset(layer.derivative, 1);
                @memset(layer.delta, 0);
                @memset(layer.pool_index, 0);
                shape = out_shape;
            }

            return .{
                .arena = arena,
                .input_shape = input_shape,
                .input_size = input_shape.size(),
                .layers = layers,
                .output_kind = config.output_kind,
                .prng = std.Random.DefaultPrng.init(config.seed),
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

        /// The outputs from the most recent forward pass: class probabilities
        /// for a softmax network.
        pub fn output(self: *const Self) []const Float {
            return self.layers[self.layers.len - 1].activations;
        }

        pub fn parameterCount(self: *const Self) usize {
            var count: usize = 0;
            for (self.layers) |layer| count += layer.weights.len + layer.biases.len;
            return count;
        }

        /// Copies every weight and bias into `out`, layer by layer (weights,
        /// then biases). `out` must hold `parameterCount()` values.
        pub fn getParameters(self: *const Self, out: []Float) void {
            std.debug.assert(out.len == self.parameterCount());
            var offset: usize = 0;
            for (self.layers) |layer| {
                @memcpy(out[offset..][0..layer.weights.len], layer.weights);
                offset += layer.weights.len;
                @memcpy(out[offset..][0..layer.biases.len], layer.biases);
                offset += layer.biases.len;
            }
        }

        /// Sets every weight and bias from `values`, in the order of `getParameters`.
        pub fn setParameters(self: *Self, values: []const Float) void {
            std.debug.assert(values.len == self.parameterCount());
            var offset: usize = 0;
            for (self.layers) |layer| {
                @memcpy(layer.weights, values[offset..][0..layer.weights.len]);
                offset += layer.weights.len;
                @memcpy(layer.biases, values[offset..][0..layer.biases.len]);
                offset += layer.biases.len;
            }
        }

        pub fn sameArchitecture(self: *const Self, other: *const Self) bool {
            if (!self.input_shape.eql(other.input_shape) or self.layers.len != other.layers.len) return false;
            if (self.output_kind != other.output_kind) return false;
            for (self.layers, other.layers, 0..) |a, b, i| {
                if (a.kind != b.kind or a.outputs != b.outputs or a.kernel != b.kernel) return false;
                if (a.weights.len != b.weights.len) return false;
                const has_activation = i + 1 < self.layers.len and a.kind != .max_pool;
                if (has_activation and a.activation != b.activation) return false;
            }
            return true;
        }

        /// Whether the hidden layers are exactly those described by `hidden`.
        pub fn matchesSpecs(self: *const Self, hidden: []const LayerSpec) bool {
            const layers = self.hiddenLayers();
            if (layers.len != hidden.len) return false;
            for (layers, hidden) |layer, spec| {
                if (layer.kind != spec.kind or layer.spec.size != spec.size) return false;
                if (layer.kind == .conv and layer.spec.kernel != spec.kernel) return false;
                if (layer.kind != .max_pool and layer.activation != spec.activation) return false;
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
            for (hidden, 0..) |layer, i| specs[i] = layer.spec;
            var copy = try Self.initConfig(allocator, .{
                .input_shape = self.input_shape,
                .hidden = specs[0..hidden.len],
                .output_size = self.outputSize(),
                .output_kind = self.output_kind,
            });
            copy.copyParametersFrom(self);
            copy.prng = self.prng;
            return copy;
        }

        /// The activation function of the first hidden layer that has one.
        pub fn firstActivation(self: *const Self) ?Activation {
            for (self.hiddenLayers()) |layer| {
                if (layer.kind != .max_pool) return layer.activation;
            }
            return null;
        }

        /// Writes a summary such as "784-32-64-10" into `buffer`. Convolution
        /// layers are written like "c8" (8 filters, 3x3 kernel) or "c8k5"
        /// (5x5 kernel) and pooling layers as "p", matching what
        /// `parseHiddenLayers` accepts.
        pub fn describe(self: *const Self, buffer: []u8) []const u8 {
            var writer: Io.Writer = .fixed(buffer);
            writer.print("{d}", .{self.input_size}) catch {};
            for (self.layers) |layer| switch (layer.kind) {
                .dense => writer.print("-{d}", .{layer.outputs}) catch {},
                .conv => if (layer.kernel == 3)
                    writer.print("-c{d}", .{layer.spec.size}) catch {}
                else
                    writer.print("-c{d}k{d}", .{ layer.spec.size, layer.kernel }) catch {},
                .max_pool => if (layer.kernel == 2)
                    writer.writeAll("-p") catch {}
                else
                    writer.print("-p{d}", .{layer.kernel}) catch {},
            };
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
                if (layer.kind == .max_pool) continue;
                const is_output = i + 1 == self.layers.len;
                const area: Float = @floatFromInt(layer.kernel * layer.kernel);
                const fan_in: Float = switch (layer.kind) {
                    .dense => @floatFromInt(layer.inputs),
                    .conv => @as(Float, @floatFromInt(layer.in_shape.channels)) * area,
                    .max_pool => unreachable,
                };
                const fan_out: Float = switch (layer.kind) {
                    .dense => @floatFromInt(layer.outputs),
                    .conv => @as(Float, @floatFromInt(layer.out_shape.channels)) * area,
                    .max_pool => unreachable,
                };
                const saturating = !is_output and (layer.activation == .sigmoid or layer.activation == .tanh);
                const limit = if (saturating) @sqrt(6.0 / (fan_in + fan_out)) else @sqrt(6.0 / fan_in);
                for (layer.weights) |*w| w.* = random.float(Float) * (2.0 * limit) - limit;
                for (layer.biases) |*b| b.* = random.float(Float) / 100;
            }
        }

        /// Runs a forward pass, leaving the result in `output()`.
        /// `dropout_rate` must be in [0, 1) and only has an effect in the
        /// training phase, on the dense hidden layers.
        pub fn forward(self: *Self, input: []const Float, dropout_rate: Float, phase: Phase) void {
            std.debug.assert(input.len == self.input_size);
            self.forwardRange(0, self.layers.len, input, dropout_rate, phase);
        }

        /// Runs only the layers `first` up to (not including) `end`, feeding
        /// `input` to layer `first`. Each layer's result is left in its
        /// `activations`. Useful for running half of a network, such as the
        /// encoder or the decoder of an autoencoder.
        pub fn forwardRange(
            self: *Self,
            first: usize,
            end: usize,
            input: []const Float,
            dropout_rate: Float,
            phase: Phase,
        ) void {
            std.debug.assert(first < end and end <= self.layers.len);
            std.debug.assert(input.len == self.layers[first].inputs);
            std.debug.assert(dropout_rate >= 0.0 and dropout_rate < 1.0);
            const use_dropout = phase == .Training and dropout_rate > 0.0;
            // "Inverted" dropout: kept activations are scaled so that their
            // expected value is the same during training and inference.
            const keep_scale: Float = 1.0 / (1.0 - dropout_rate);
            const random = self.prng.random();

            var layer_input = input;
            for (self.layers[first..end], first..) |*layer, index| {
                const is_output = index + 1 == self.layers.len;
                switch (layer.kind) {
                    .dense => for (layer.activations, layer.derivative, layer.biases, 0..) |*activation, *derivative, bias, i| {
                        const z = bias + dot(layer.row(i), layer_input);
                        if (is_output) {
                            activation.* = z;
                            continue;
                        }
                        const a = activate(layer.activation, z);
                        const mask: Float = if (!use_dropout) 1.0 else if (random.float(Float) >= dropout_rate) keep_scale else 0.0;
                        activation.* = a * mask;
                        derivative.* = activationDerivative(layer.activation, a) * mask;
                    },
                    .conv => forwardConv(layer, layer_input),
                    .max_pool => forwardPool(layer, layer_input),
                }
                layer_input = layer.activations;
            }

            if (end == self.layers.len) {
                const outputs = self.layers[self.layers.len - 1].activations;
                switch (self.output_kind) {
                    .softmax => softmax(outputs),
                    .sigmoid => for (outputs) |*value| {
                        value.* = 1.0 / (1.0 + @exp(-value.*));
                    },
                    .linear => {},
                }
            }
        }

        fn forwardConv(layer: *Layer, input: []const Float) void {
            const in = layer.in_shape;
            const out = layer.out_shape;
            const k = layer.kernel;
            const plane = out.height * out.width;

            for (0..out.channels) |filter| {
                const out_plane = layer.activations[filter * plane ..][0..plane];
                @memset(out_plane, layer.biases[filter]);
                for (0..in.channels) |channel| {
                    const kernel = layer.kernelWeights(filter, channel);
                    for (0..k) |ky| {
                        for (0..k) |kx| {
                            // Each kernel weight adds a shifted, scaled copy
                            // of the input channel to the output plane.
                            const weight = kernel[ky * k + kx];
                            for (0..out.height) |y| {
                                const in_row = input[(channel * in.height + y + ky) * in.width + kx ..][0..out.width];
                                axpy(out_plane[y * out.width ..][0..out.width], weight, in_row);
                            }
                        }
                    }
                }
            }
            for (layer.activations, layer.derivative) |*activation, *derivative| {
                const a = activate(layer.activation, activation.*);
                activation.* = a;
                derivative.* = activationDerivative(layer.activation, a);
            }
        }

        fn forwardPool(layer: *Layer, input: []const Float) void {
            const in = layer.in_shape;
            const out = layer.out_shape;
            const k = layer.kernel;

            var o: usize = 0;
            for (0..out.channels) |channel| {
                for (0..out.height) |y| {
                    for (0..out.width) |x| {
                        var best_index = (channel * in.height + y * k) * in.width + x * k;
                        var best = input[best_index];
                        for (0..k) |dy| {
                            for (0..k) |dx| {
                                const index = (channel * in.height + y * k + dy) * in.width + x * k + dx;
                                if (input[index] > best) {
                                    best = input[index];
                                    best_index = index;
                                }
                            }
                        }
                        layer.activations[o] = best;
                        layer.pool_index[o] = @intCast(best_index);
                        o += 1;
                    }
                }
            }
        }
        /// The cross-entropy loss of the most recent forward pass of a softmax
        /// network, for the correct class `target_label`.
        pub fn cost(self: *const Self, target_label: usize) Float {
            std.debug.assert(self.output_kind == .softmax);
            const epsilon = 1e-9; // Small value to prevent log(0)
            return -@log(self.output()[target_label] + epsilon);
        }

        /// The loss of the most recent forward pass against one target value
        /// per output, summed over the outputs: cross-entropy for softmax,
        /// binary cross-entropy for sigmoid, half the squared error for linear.
        pub fn costTarget(self: *const Self, target: []const Float) Float {
            const epsilon = 1e-9; // Small value to prevent log(0)
            var total: Float = 0;
            for (self.output(), target) |value, wanted| {
                total += switch (self.output_kind) {
                    .softmax => -wanted * @log(value + epsilon),
                    .sigmoid => -(wanted * @log(value + epsilon) + (1.0 - wanted) * @log(1.0 - value + epsilon)),
                    .linear => 0.5 * (value - wanted) * (value - wanted),
                };
            }
            return total;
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
            self.backpropagateDeltas();
        }

        /// Like `computeGradients`, with one target value per output instead
        /// of a class label.
        pub fn computeGradientsTarget(self: *Self, target: []const Float) void {
            // True for every kind of output layer; see `OutputKind`.
            const last = &self.layers[self.layers.len - 1];
            for (last.delta, last.activations, target) |*delta, value, wanted| delta.* = value - wanted;
            self.backpropagateDeltas();
        }

        /// Carries the deltas of the output layer back through the hidden layers.
        fn backpropagateDeltas(self: *Self) void {
            var index = self.layers.len - 1;
            while (index > 0) : (index -= 1) {
                const next = &self.layers[index];
                const layer = &self.layers[index - 1];
                @memset(layer.delta, 0);
                propagateBack(next, layer.delta);
                for (layer.delta, layer.derivative) |*delta, derivative| delta.* *= derivative;
            }
        }

        /// Adds, to `input_delta`, the derivative of the loss with respect to
        /// each input of `layer`, given the deltas of the layer itself.
        fn propagateBack(layer: *const Layer, input_delta: []Float) void {
            switch (layer.kind) {
                .dense => for (layer.delta, 0..) |delta, i| axpy(input_delta, delta, layer.row(i)),
                .conv => backwardConv(layer, input_delta),
                // Only the input that was the maximum affects the output.
                .max_pool => for (layer.delta, layer.pool_index) |delta, source| {
                    input_delta[source] += delta;
                },
            }
        }

        /// Like `computeGradients`, starting from a given derivative of some
        /// quantity with respect to the weighted input of each output neuron.
        /// For example, a delta of 1 for one output and 0 for the others
        /// yields the gradients of that output's weighted input (its "logit").
        pub fn computeGradientsFromDelta(self: *Self, output_delta: []const Float) void {
            @memcpy(self.layers[self.layers.len - 1].delta, output_delta);
            self.backpropagateDeltas();
        }

        /// Writes the derivative with respect to each input value into `out`:
        /// how the loss (or whatever the last `computeGradients...` call
        /// differentiated) changes when that input changes.
        pub fn inputGradient(self: *const Self, out: []Float) void {
            std.debug.assert(out.len == self.input_size);
            @memset(out, 0);
            propagateBack(&self.layers[0], out);
        }

        /// Adds the derivative of the loss with respect to each input of a
        /// convolution layer to `input_delta`.
        fn backwardConv(layer: *const Layer, input_delta: []Float) void {
            const in = layer.in_shape;
            const out = layer.out_shape;
            const k = layer.kernel;
            const plane = out.height * out.width;

            for (0..out.channels) |filter| {
                const delta_plane = layer.delta[filter * plane ..][0..plane];
                for (0..in.channels) |channel| {
                    const kernel = layer.kernelWeights(filter, channel);
                    for (0..k) |ky| {
                        for (0..k) |kx| {
                            const weight = kernel[ky * k + kx];
                            for (0..out.height) |y| {
                                const in_row = input_delta[(channel * in.height + y + ky) * in.width + kx ..][0..out.width];
                                axpy(in_row, weight, delta_plane[y * out.width ..][0..out.width]);
                            }
                        }
                    }
                }
            }
        }

        /// Takes one gradient descent step using the gradients from
        /// `computeGradients`. `input` must be the input of the forward pass.
        pub fn applyGradients(self: *Self, input: []const Float, learning_rate: Float) void {
            var layer_input = input;
            for (self.layers) |*layer| {
                switch (layer.kind) {
                    .dense => for (layer.delta, layer.biases, 0..) |delta, *bias, i| {
                        if (delta == 0) continue;
                        bias.* -= learning_rate * delta;
                        axpy(layer.row(i), -learning_rate * delta, layer_input);
                    },
                    .conv => applyConvGradients(layer, layer_input, learning_rate),
                    .max_pool => {},
                }
                layer_input = layer.activations;
            }
        }

        /// Adds the gradient of the loss with respect to every weight and
        /// bias to `out`, in the order of `getParameters`. Uses the
        /// gradients from `computeGradients`; `input` must be the input of
        /// the forward pass. Adding up over several inputs gives the
        /// gradient of their total loss.
        pub fn accumulateGradients(self: *const Self, input: []const Float, out: []Float) void {
            std.debug.assert(out.len == self.parameterCount());
            var offset: usize = 0;
            var layer_input = input;
            for (self.layers) |*layer| {
                const weights_out = out[offset..][0..layer.weights.len];
                offset += layer.weights.len;
                const biases_out = out[offset..][0..layer.biases.len];
                offset += layer.biases.len;
                switch (layer.kind) {
                    .dense => for (layer.delta, biases_out, 0..) |delta, *bias, i| {
                        if (delta == 0) continue;
                        bias.* += delta;
                        axpy(weights_out[i * layer.inputs ..][0..layer.inputs], delta, layer_input);
                    },
                    .conv => accumulateConvGradients(layer, layer_input, weights_out, biases_out),
                    .max_pool => {},
                }
                layer_input = layer.activations;
            }
        }

        fn accumulateConvGradients(layer: *const Layer, input: []const Float, weights_out: []Float, biases_out: []Float) void {
            const in = layer.in_shape;
            const out = layer.out_shape;
            const k = layer.kernel;
            const plane = out.height * out.width;

            for (0..out.channels) |filter| {
                const delta_plane = layer.delta[filter * plane ..][0..plane];
                for (delta_plane) |delta| biases_out[filter] += delta;

                for (0..in.channels) |channel| {
                    const kernel_out = weights_out[(filter * in.channels + channel) * k * k ..][0 .. k * k];
                    for (0..k) |ky| {
                        for (0..k) |kx| {
                            // As in `applyConvGradients`.
                            for (0..out.height) |y| {
                                const in_row = input[(channel * in.height + y + ky) * in.width + kx ..][0..out.width];
                                kernel_out[ky * k + kx] += dot(delta_plane[y * out.width ..][0..out.width], in_row);
                            }
                        }
                    }
                }
            }
        }

        fn applyConvGradients(layer: *Layer, input: []const Float, learning_rate: Float) void {
            const in = layer.in_shape;
            const out = layer.out_shape;
            const k = layer.kernel;
            const plane = out.height * out.width;

            for (0..out.channels) |filter| {
                const delta_plane = layer.delta[filter * plane ..][0..plane];
                var bias_gradient: Float = 0;
                for (delta_plane) |delta| bias_gradient += delta;
                layer.biases[filter] -= learning_rate * bias_gradient;

                for (0..in.channels) |channel| {
                    const kernel = layer.kernelWeights(filter, channel);
                    for (0..k) |ky| {
                        for (0..k) |kx| {
                            // A kernel weight is used at every output
                            // position, so its gradient sums over all of them.
                            var gradient: Float = 0;
                            for (0..out.height) |y| {
                                const in_row = input[(channel * in.height + y + ky) * in.width + kx ..][0..out.width];
                                gradient += dot(delta_plane[y * out.width ..][0..out.width], in_row);
                            }
                            kernel[ky * k + kx] -= learning_rate * gradient;
                        }
                    }
                }
            }
        }
        /// Computes the gradient of the loss and uses it to update the
        /// weights and biases. Must be called right after `forward` with the
        /// same input.
        pub fn backpropagate(self: *Self, input: []const Float, target_label: usize, learning_rate: Float) void {
            self.computeGradients(target_label);
            self.applyGradients(input, learning_rate);
        }

        /// Like `backpropagate`, with one target value per output instead of
        /// a class label.
        pub fn backpropagateTarget(self: *Self, input: []const Float, target: []const Float, learning_rate: Float) void {
            self.computeGradientsTarget(target);
            self.applyGradients(input, learning_rate);
        }

        // ---- saving and loading (see model_file.zig) ----

        /// Saves the architecture and parameters to a file in `dir`.
        pub fn saveToDir(self: *const Self, dir: Io.Dir, io: Io, file_name: []const u8) !void {
            return model_file.save(Float, self, dir, io, file_name);
        }

        /// Loads a network saved by `saveToDir`. The architecture comes from
        /// the file. The caller owns the result.
        pub fn loadFromDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, file_name: []const u8) !Self {
            return model_file.load(Float, allocator, dir, io, file_name);
        }

        /// Loads a model in the text format used by earlier versions of this
        /// program. The caller owns the result.
        pub fn loadLegacyText(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, file_name: []const u8) !Self {
            return model_file.loadLegacyText(Float, allocator, dir, io, file_name);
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

/// Parses a list of hidden layers separated by commas or spaces into `out`.
/// An empty list means no hidden layers. Each item is one of:
///   32        a dense layer of 32 neurons
///   c8        a convolution layer of 8 filters with a 3x3 kernel
///   c8k5      a convolution layer of 8 filters with a 5x5 kernel
///   p         2x2 max pooling (p3 for 3x3)
/// Every dense and convolution layer gets the same activation. Whether the
/// layers fit together is checked when the network is created.
pub fn parseHiddenLayers(
    text: []const u8,
    activation: Activation,
    max_size: u32,
    out: *[max_hidden_layers]LayerSpec,
) error{ TooManyLayers, InvalidLayerSize, InvalidLayer }![]LayerSpec {
    var count: usize = 0;
    var tokens = std.mem.tokenizeAny(u8, text, ", ");
    while (tokens.next()) |token| {
        if (count == out.len) return error.TooManyLayers;
        out[count] = switch (token[0]) {
            'c' => blk: {
                const split = std.mem.indexOfScalar(u8, token, 'k') orelse token.len;
                const filters = std.fmt.parseInt(u32, token[1..split], 10) catch return error.InvalidLayer;
                const kernel: u32 = if (split == token.len)
                    3
                else
                    std.fmt.parseInt(u32, token[split + 1 ..], 10) catch return error.InvalidLayer;
                if (filters == 0 or filters > max_filters) return error.InvalidLayerSize;
                if (kernel == 0 or kernel > max_kernel) return error.InvalidLayerSize;
                break :blk .{ .kind = .conv, .size = filters, .kernel = kernel, .activation = activation };
            },
            'p' => blk: {
                const window: u32 = if (token.len == 1)
                    2
                else
                    std.fmt.parseInt(u32, token[1..], 10) catch return error.InvalidLayer;
                if (window < 2 or window > max_pool_size) return error.InvalidLayerSize;
                break :blk .{ .kind = .max_pool, .size = window };
            },
            else => blk: {
                const size = std.fmt.parseInt(u32, token, 10) catch return error.InvalidLayer;
                if (size == 0 or size > max_size) return error.InvalidLayerSize;
                break :blk .{ .size = size, .activation = activation };
            },
        };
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

const testing = std.testing;

test {
    // Include the tests of the model file format.
    _ = model_file;
}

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
    const cnn = try parseHiddenLayers("c8, p, c16k5 p3, 64", .tanh, 1024, &buffer);
    try testing.expectEqual(@as(usize, 5), cnn.len);
    try testing.expectEqual(LayerKind.conv, cnn[0].kind);
    try testing.expectEqual(@as(u32, 8), cnn[0].size);
    try testing.expectEqual(@as(u32, 3), cnn[0].kernel);
    try testing.expectEqual(Activation.tanh, cnn[0].activation);
    try testing.expectEqual(LayerKind.max_pool, cnn[1].kind);
    try testing.expectEqual(@as(u32, 2), cnn[1].size);
    try testing.expectEqual(@as(u32, 16), cnn[2].size);
    try testing.expectEqual(@as(u32, 5), cnn[2].kernel);
    try testing.expectEqual(@as(u32, 3), cnn[3].size);
    try testing.expectEqual(LayerKind.dense, cnn[4].kind);

    try testing.expectError(error.InvalidLayer, parseHiddenLayers("32, x", .relu, 1024, &buffer));
    try testing.expectError(error.InvalidLayer, parseHiddenLayers("c", .relu, 1024, &buffer));
    try testing.expectError(error.InvalidLayer, parseHiddenLayers("c8k", .relu, 1024, &buffer));
    try testing.expectError(error.InvalidLayerSize, parseHiddenLayers("c0", .relu, 1024, &buffer));
    try testing.expectError(error.InvalidLayerSize, parseHiddenLayers("p1", .relu, 1024, &buffer));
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

test "convolution and pooling layers have the expected shapes" {
    var buffer: [max_hidden_layers]LayerSpec = undefined;
    const hidden = try parseHiddenLayers("c8, p, c16, p, 64", .relu, 1024, &buffer);
    var net = try Network.initShaped(testing.allocator, .{ .channels = 1, .height = 28, .width = 28 }, hidden, 10, 1);
    defer net.deinit();

    const expected = [_]Shape{
        .{ .channels = 8, .height = 26, .width = 26 },
        .{ .channels = 8, .height = 13, .width = 13 },
        .{ .channels = 16, .height = 11, .width = 11 },
        .{ .channels = 16, .height = 5, .width = 5 },
        Shape.flat(64),
        Shape.flat(10),
    };
    for (net.layers, expected) |layer, shape| try testing.expect(layer.out_shape.eql(shape));
    try testing.expectEqual(@as(usize, 8 * 9 + 8), net.layers[0].weights.len + net.layers[0].biases.len);
    try testing.expectEqual(@as(usize, 16 * 8 * 9 + 16), net.layers[2].weights.len + net.layers[2].biases.len);
    try testing.expectEqual(@as(usize, 400), net.layers[4].inputs);
    try testing.expect(net.matchesSpecs(hidden));

    var text: [64]u8 = undefined;
    try testing.expectEqualStrings("784-c8-p-c16-p-64-10", net.describe(&text));
}

test "a known convolution and pooling give the expected values" {
    // One 2x2 filter of ones over a 3x3 image sums each 2x2 block.
    const image: Shape = .{ .channels = 1, .height = 3, .width = 3 };
    const hidden = [_]LayerSpec{ .{ .kind = .conv, .size = 1, .kernel = 2 }, .{ .kind = .max_pool, .size = 2 } };
    var net = try Network.initShaped(testing.allocator, image, &hidden, 2, 1);
    defer net.deinit();
    @memset(net.layers[0].weights, 1.0);
    net.layers[0].biases[0] = 0.5;

    const input = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, -30 };
    net.forward(&input, 0.0, .Inference);
    try testing.expectEqualSlices(f32, &.{ 12.5, 16.5, 24.5, 0.0 }, net.layers[0].activations);
    // ReLU clipped the last block (5 + 6 + 8 - 30 + 0.5) to zero.
    try testing.expectEqualSlices(f32, &.{ 1, 1, 1, 0 }, net.layers[0].derivative);
    try testing.expectEqualSlices(f32, &.{24.5}, net.layers[1].activations);
    try testing.expectEqual(@as(u32, 2), net.layers[1].pool_index[0]);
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

    // Convolution and pooling need an image, and cannot follow a dense layer.
    const conv = [_]LayerSpec{.{ .kind = .conv, .size = 4 }};
    const pool = [_]LayerSpec{.{ .kind = .max_pool, .size = 2 }};
    const dense_then_conv = [_]LayerSpec{ .{ .size = 16 }, .{ .kind = .conv, .size = 4 } };
    const image: Shape = .{ .channels = 1, .height = 8, .width = 8 };
    try testing.expectError(error.InvalidArchitecture, Network.init(testing.allocator, 64, &conv, 3, 1));
    try testing.expectError(error.InvalidArchitecture, Network.init(testing.allocator, 64, &pool, 3, 1));
    try testing.expectError(error.InvalidArchitecture, Network.initShaped(testing.allocator, image, &dense_then_conv, 3, 1));
    // A 9x9 kernel does not fit in an 8x8 image.
    const too_big = [_]LayerSpec{.{ .kind = .conv, .size = 4, .kernel = 9 }};
    try testing.expectError(error.InvalidArchitecture, Network.initShaped(testing.allocator, image, &too_big, 3, 1));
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
/// (central differences) on a small double-precision network. The analytic
/// gradient is read off an actual gradient descent step with learning rate 1,
/// so the update code is checked too.
fn checkGradients(input_shape: Shape, hidden: []const LayerSpec, seed: u64) !void {
    try checkGradientsFor(.softmax, input_shape, hidden, seed);
}

fn checkGradientsFor(output_kind: OutputKind, input_shape: Shape, hidden: []const LayerSpec, seed: u64) !void {
    const Net = NetworkOf(f64);
    const output_size = 4;
    var net = try Net.initConfig(testing.allocator, .{
        .input_shape = input_shape,
        .hidden = hidden,
        .output_size = output_size,
        .output_kind = output_kind,
        .seed = seed,
    });
    defer net.deinit();
    net.initializeParameters();

    var prng = std.Random.DefaultPrng.init(seed +% 100);
    const random = prng.random();
    const input = try testing.allocator.alloc(f64, input_shape.size());
    defer testing.allocator.free(input);
    for (input) |*x| x.* = random.float(f64) * 2.0 - 1.0;
    const label = random.uintLessThan(usize, output_size);
    // Softmax networks are checked against a class label, the others
    // against one target value per output.
    var target: [output_size]f64 = undefined;
    for (&target) |*t| t.* = if (output_kind == .sigmoid) random.float(f64) else random.float(f64) * 4.0 - 2.0;

    // One step with learning rate 1 changes each parameter by minus its gradient.
    var stepped = try net.clone(testing.allocator);
    defer stepped.deinit();
    stepped.forward(input, 0.0, .Training);
    if (output_kind == .softmax) {
        stepped.backpropagate(input, label, 1.0);
    } else {
        stepped.backpropagateTarget(input, &target, 1.0);
    }

    const step = 1e-6;
    var checked: usize = 0;
    for (net.layers, stepped.layers) |layer, stepped_layer| {
        const groups = [_]struct { values: []f64, after: []const f64 }{
            .{ .values = layer.weights, .after = stepped_layer.weights },
            .{ .values = layer.biases, .after = stepped_layer.biases },
        };
        for (groups) |group| {
            for (group.values, group.after) |*value, after| {
                const original = value.*;
                const analytic = original - after;

                value.* = original + step;
                net.forward(input, 0.0, .Inference);
                const loss_plus = if (output_kind == .softmax) net.cost(label) else net.costTarget(&target);
                value.* = original - step;
                net.forward(input, 0.0, .Inference);
                const loss_minus = if (output_kind == .softmax) net.cost(label) else net.costTarget(&target);
                value.* = original;

                const numeric = (loss_plus - loss_minus) / (2.0 * step);
                try testing.expectApproxEqAbs(numeric, analytic, 1e-6 + 1e-5 * @abs(numeric));
                checked += 1;
            }
        }
    }
    try testing.expectEqual(net.parameterCount(), checked);
    try testing.expect(checked > 0);
}
test "gradient check: every activation function" {
    for ([_]Activation{ .relu, .leaky_relu, .sigmoid, .tanh }) |activation| {
        const hidden = [_]LayerSpec{ .{ .size = 5, .activation = activation }, .{ .size = 7, .activation = activation } };
        try checkGradients(Shape.flat(6), &hidden, 11);
        try checkGradients(Shape.flat(6), &hidden, 12);
    }
}

test "gradient check: mixed activations, one layer, and no hidden layers" {
    const mixed = [_]LayerSpec{
        .{ .size = 8, .activation = .tanh },
        .{ .size = 6, .activation = .leaky_relu },
        .{ .size = 5, .activation = .sigmoid },
        .{ .size = 4, .activation = .relu },
    };
    try checkGradients(Shape.flat(6), &mixed, 21);
    try checkGradients(Shape.flat(6), &.{.{ .size = 9, .activation = .tanh }}, 22);
    try checkGradients(Shape.flat(6), &.{}, 23);
}

test "gradient check: convolution and pooling" {
    const image: Shape = .{ .channels = 2, .height = 7, .width = 6 };
    for ([_]Activation{ .relu, .leaky_relu, .sigmoid, .tanh }) |activation| {
        // Convolution straight into the output layer.
        try checkGradients(image, &.{.{ .kind = .conv, .size = 3, .activation = activation }}, 31);
        // Two convolutions, so that gradients pass back through one.
        try checkGradients(image, &.{
            .{ .kind = .conv, .size = 3, .kernel = 2, .activation = activation },
            .{ .kind = .conv, .size = 4, .activation = activation },
            .{ .size = 5, .activation = activation },
        }, 32);
        // Convolution, pooling, convolution, dense.
        try checkGradients(image, &.{
            .{ .kind = .conv, .size = 4, .kernel = 2, .activation = activation },
            .{ .kind = .max_pool, .size = 2 },
            .{ .kind = .conv, .size = 3, .kernel = 2, .activation = activation },
            .{ .size = 6, .activation = activation },
        }, 33);
    }
    // Pooling directly on the input, and a 1x1 kernel.
    try checkGradients(image, &.{ .{ .kind = .max_pool, .size = 2 }, .{ .kind = .conv, .size = 3, .kernel = 1, .activation = .tanh } }, 34);
}
test "gradient check: sigmoid and linear outputs" {
    const image: Shape = .{ .channels = 1, .height = 6, .width = 6 };
    const dense = [_]LayerSpec{ .{ .size = 7, .activation = .tanh }, .{ .size = 5, .activation = .relu } };
    const conv = [_]LayerSpec{
        .{ .kind = .conv, .size = 3, .activation = .leaky_relu },
        .{ .kind = .max_pool, .size = 2 },
        .{ .size = 6, .activation = .sigmoid },
    };
    for ([_]OutputKind{ .sigmoid, .linear }) |output_kind| {
        try checkGradientsFor(output_kind, Shape.flat(6), &dense, 41);
        try checkGradientsFor(output_kind, Shape.flat(6), &.{}, 42);
        try checkGradientsFor(output_kind, image, &conv, 43);
    }
}

test "a sigmoid network learns to reproduce target values" {
    var net = try Network.initConfig(testing.allocator, .{
        .input_shape = Shape.flat(3),
        .hidden = &.{.{ .size = 8, .activation = .tanh }},
        .output_size = 2,
        .output_kind = .sigmoid,
        .seed = 5,
    });
    defer net.deinit();
    net.initializeParameters();

    const input = [_]f32{ 0.2, -0.4, 0.9 };
    const target = [_]f32{ 0.9, 0.1 };
    net.forward(&input, 0.0, .Training);
    const before = net.costTarget(&target);
    for (0..500) |_| {
        net.forward(&input, 0.0, .Training);
        net.backpropagateTarget(&input, &target, 0.1);
    }
    net.forward(&input, 0.0, .Inference);
    try testing.expect(net.costTarget(&target) < before);
    try testing.expectApproxEqAbs(@as(f32, 0.9), net.output()[0], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 0.1), net.output()[1], 0.02);
}

test "running part of a network matches running all of it" {
    const hidden = [_]LayerSpec{ .{ .size = 6, .activation = .tanh }, .{ .size = 2, .activation = .tanh }, .{ .size = 6, .activation = .tanh } };
    var net = try Network.initConfig(testing.allocator, .{
        .input_shape = Shape.flat(5),
        .hidden = &hidden,
        .output_size = 5,
        .output_kind = .sigmoid,
        .seed = 6,
    });
    defer net.deinit();
    net.initializeParameters();

    const input = [_]f32{ 0.1, 0.7, 0.3, 0.9, 0.5 };
    net.forward(&input, 0.0, .Inference);
    var whole: [5]f32 = undefined;
    @memcpy(&whole, net.output());
    var code: [2]f32 = undefined;
    @memcpy(&code, net.layers[1].activations);

    // Encoder half, then decoder half from the saved code.
    net.forwardRange(0, 2, &input, 0.0, .Inference);
    try testing.expectEqualSlices(f32, &code, net.layers[1].activations);
    net.forwardRange(2, 4, &code, 0.0, .Inference);
    try testing.expectEqualSlices(f32, &whole, net.output());
}

/// Compares the gradient with respect to the input, and the gradient of one
/// output's logit, with numerical estimates.
fn checkInputGradients(input_shape: Shape, hidden: []const LayerSpec, seed: u64) !void {
    const Net = NetworkOf(f64);
    const output_size = 4;
    var net = try Net.initShaped(testing.allocator, input_shape, hidden, output_size, seed);
    defer net.deinit();
    net.initializeParameters();

    var prng = std.Random.DefaultPrng.init(seed +% 200);
    const random = prng.random();
    const n = input_shape.size();
    const input = try testing.allocator.alloc(f64, n);
    defer testing.allocator.free(input);
    const gradient = try testing.allocator.alloc(f64, n);
    defer testing.allocator.free(gradient);
    const logit_gradient = try testing.allocator.alloc(f64, n);
    defer testing.allocator.free(logit_gradient);
    for (input) |*x| x.* = random.float(f64) * 2.0 - 1.0;
    const label = random.uintLessThan(usize, output_size);

    // Gradient of the loss.
    net.forward(input, 0.0, .Training);
    net.computeGradients(label);
    net.inputGradient(gradient);

    // Gradient of the difference between two logits, which (unlike a single
    // logit) can be read off the output probabilities: log(p_a / p_b).
    const other = (label + 1) % output_size;
    var delta: [output_size]f64 = @splat(0);
    delta[label] = 1.0;
    delta[other] = -1.0;
    net.computeGradientsFromDelta(&delta);
    net.inputGradient(logit_gradient);

    const step = 1e-6;
    for (input, gradient, logit_gradient) |*x, analytic, analytic_logit| {
        const original = x.*;
        x.* = original + step;
        net.forward(input, 0.0, .Inference);
        const loss_plus = net.cost(label);
        const logits_plus = @log(net.output()[label] / net.output()[other]);
        x.* = original - step;
        net.forward(input, 0.0, .Inference);
        const loss_minus = net.cost(label);
        const logits_minus = @log(net.output()[label] / net.output()[other]);
        x.* = original;

        const numeric = (loss_plus - loss_minus) / (2.0 * step);
        try testing.expectApproxEqAbs(numeric, analytic, 1e-6 + 1e-5 * @abs(numeric));
        const numeric_logit = (logits_plus - logits_minus) / (2.0 * step);
        try testing.expectApproxEqAbs(numeric_logit, analytic_logit, 1e-6 + 1e-5 * @abs(numeric_logit));
    }
}

test "gradient check: with respect to the input" {
    const image: Shape = .{ .channels = 2, .height = 7, .width = 6 };
    for ([_]Activation{ .relu, .tanh }) |activation| {
        try checkInputGradients(Shape.flat(6), &.{ .{ .size = 7, .activation = activation }, .{ .size = 5, .activation = activation } }, 51);
        try checkInputGradients(Shape.flat(6), &.{}, 52);
        try checkInputGradients(image, &.{
            .{ .kind = .conv, .size = 3, .kernel = 2, .activation = activation },
            .{ .kind = .max_pool, .size = 2 },
            .{ .size = 6, .activation = activation },
        }, 53);
        try checkInputGradients(image, &.{ .{ .kind = .max_pool, .size = 2 }, .{ .size = 6, .activation = activation } }, 54);
    }
}

test "parameters can be read and written as one list" {
    const hidden = [_]LayerSpec{ .{ .size = 5, .activation = .tanh }, .{ .size = 3 } };
    var net = try Network.init(testing.allocator, 4, &hidden, 2, 7);
    defer net.deinit();
    net.initializeParameters();
    var other = try Network.init(testing.allocator, 4, &hidden, 2, 8);
    defer other.deinit();
    other.initializeParameters();

    const count = net.parameterCount();
    const values = try testing.allocator.alloc(f32, count);
    defer testing.allocator.free(values);
    net.getParameters(values);
    try testing.expectEqual(net.layers[0].weights[0], values[0]);
    try testing.expectEqual(net.layers[2].biases[1], values[count - 1]);

    other.setParameters(values);
    for (net.layers, other.layers) |a, b| {
        try testing.expectEqualSlices(f32, a.weights, b.weights);
        try testing.expectEqualSlices(f32, a.biases, b.biases);
    }
}

test "accumulated gradients are what a gradient step subtracts" {
    const Net = NetworkOf(f64);
    const hidden = [_]LayerSpec{
        .{ .kind = .conv, .size = 3, .kernel = 3 },
        .{ .kind = .max_pool, .size = 2 },
        .{ .size = 5, .activation = .tanh },
    };
    var net = try Net.initShaped(testing.allocator, .{ .channels = 1, .height = 8, .width = 8 }, &hidden, 4, 21);
    defer net.deinit();
    net.initializeParameters();

    var prng = std.Random.DefaultPrng.init(5);
    var input: [64]f64 = undefined;
    for (&input) |*value| value.* = prng.random().float(f64);

    const count = net.parameterCount();
    const before = try testing.allocator.alloc(f64, count);
    defer testing.allocator.free(before);
    const after = try testing.allocator.alloc(f64, count);
    defer testing.allocator.free(after);
    const gradient = try testing.allocator.alloc(f64, count);
    defer testing.allocator.free(gradient);
    @memset(gradient, 0);

    net.getParameters(before);
    net.forward(&input, 0.0, .Inference);
    net.computeGradients(2);
    net.accumulateGradients(&input, gradient);
    // A step with learning rate 1 subtracts the gradient.
    net.applyGradients(&input, 1.0);
    net.getParameters(after);

    var largest: f64 = 0;
    for (before, after, gradient) |b, a, g| {
        try testing.expectApproxEqAbs(b - a, g, 1e-12);
        largest = @max(largest, @abs(g));
    }
    try testing.expect(largest > 1e-4);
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
