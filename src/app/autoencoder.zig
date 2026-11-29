//! Autoencoders: networks trained to reproduce their input through a narrow
//! middle layer (the "code"). The first half (the encoder) compresses an
//! image to a few numbers; the second half (the decoder) rebuilds the image
//! from them.
const std = @import("std");
const nn = @import("nn");
const Network = nn.Network;

pub const min_code_size = 1;
pub const max_code_size = 64;
/// The decoder mirrors the encoder, so the encoder can use at most this
/// many layers.
pub const max_encoder_layers = (nn.max_hidden_layers - 1) / 2;

/// The code layer uses tanh, which keeps every code value between -1 and 1.
pub const code_activation: nn.Activation = .tanh;

/// Builds the hidden layers of an autoencoder: the encoder layers, the code
/// layer, and the encoder layers again in reverse order as the decoder.
pub fn buildLayers(
    encoder: []const nn.LayerSpec,
    code_size: u32,
    out: *[nn.max_hidden_layers]nn.LayerSpec,
) error{ TooManyLayers, OnlyDenseLayers, InvalidCodeSize }![]nn.LayerSpec {
    if (encoder.len > max_encoder_layers) return error.TooManyLayers;
    if (code_size < min_code_size or code_size > max_code_size) return error.InvalidCodeSize;
    for (encoder) |spec| {
        if (spec.kind != .dense) return error.OnlyDenseLayers;
    }

    for (encoder, 0..) |spec, i| {
        out[i] = spec;
        out[2 * encoder.len - i] = spec;
    }
    out[encoder.len] = .{ .size = code_size, .activation = code_activation };
    return out[0 .. 2 * encoder.len + 1];
}

/// Index, among the layers of `net`, of the code layer. Null if the network
/// does not have the shape `buildLayers` produces.
pub fn codeLayer(net: *const Network) ?usize {
    const hidden = net.hiddenLayers();
    if (hidden.len % 2 == 0) return null;
    const middle = hidden.len / 2;
    for (hidden) |layer| {
        if (layer.kind != .dense) return null;
    }
    for (0..middle) |i| {
        if (hidden[i].outputs != hidden[hidden.len - 1 - i].outputs) return null;
    }
    if (net.outputSize() != net.input_size) return null;
    return middle;
}

/// Runs the encoder half and returns the code. The slice is only valid until
/// the network is used again.
pub fn encode(net: *Network, code_layer: usize, input: []const f32) []const f32 {
    net.forwardRange(0, code_layer + 1, input, 0.0, .Inference);
    return net.layers[code_layer].activations;
}

/// Runs the decoder half on `code` and returns the rebuilt input. The slice
/// is only valid until the network is used again.
pub fn decode(net: *Network, code_layer: usize, code: []const f32) []const f32 {
    net.forwardRange(code_layer + 1, net.layers.len, code, 0.0, .Inference);
    return net.output();
}

const testing = std.testing;

test "layers are mirrored around the code" {
    var buffer: [nn.max_hidden_layers]nn.LayerSpec = undefined;
    const encoder = [_]nn.LayerSpec{ .{ .size = 128, .activation = .relu }, .{ .size = 32, .activation = .relu } };
    const layers = try buildLayers(&encoder, 2, &buffer);

    try testing.expectEqual(@as(usize, 5), layers.len);
    const sizes = [_]u32{ 128, 32, 2, 32, 128 };
    for (layers, sizes) |layer, size| try testing.expectEqual(size, layer.size);
    try testing.expectEqual(nn.Activation.tanh, layers[2].activation);
    try testing.expectEqual(nn.Activation.relu, layers[3].activation);

    // No encoder layers at all is allowed: input -> code -> output.
    try testing.expectEqual(@as(usize, 1), (try buildLayers(&.{}, 8, &buffer)).len);
}

test "invalid autoencoders are rejected" {
    var buffer: [nn.max_hidden_layers]nn.LayerSpec = undefined;
    const four = [_]nn.LayerSpec{ .{ .size = 8 }, .{ .size = 8 }, .{ .size = 8 }, .{ .size = 8 } };
    try testing.expectError(error.TooManyLayers, buildLayers(&four, 2, &buffer));
    try testing.expectError(error.InvalidCodeSize, buildLayers(&.{}, 0, &buffer));
    try testing.expectError(error.InvalidCodeSize, buildLayers(&.{}, 65, &buffer));
    const conv = [_]nn.LayerSpec{.{ .kind = .conv, .size = 4 }};
    try testing.expectError(error.OnlyDenseLayers, buildLayers(&conv, 2, &buffer));
}

test "encoding then decoding equals a full forward pass" {
    var buffer: [nn.max_hidden_layers]nn.LayerSpec = undefined;
    const layers = try buildLayers(&.{.{ .size = 12, .activation = .tanh }}, 3, &buffer);
    var net = try Network.initConfig(testing.allocator, .{
        .input_shape = nn.Shape.flat(20),
        .hidden = layers,
        .output_size = 20,
        .output_kind = .sigmoid,
        .seed = 2,
    });
    defer net.deinit();
    net.initializeParameters();

    const code_layer = codeLayer(&net) orelse return error.TestExpectedCodeLayer;
    try testing.expectEqual(@as(usize, 1), code_layer);

    var input: [20]f32 = undefined;
    for (&input, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) / 20.0;
    net.forward(&input, 0.0, .Inference);
    var whole: [20]f32 = undefined;
    @memcpy(&whole, net.output());

    var code: [3]f32 = undefined;
    @memcpy(&code, encode(&net, code_layer, &input));
    for (code) |value| try testing.expect(@abs(value) <= 1.0);
    try testing.expectEqualSlices(f32, &whole, decode(&net, code_layer, &code));

    // A plain classifier is not an autoencoder.
    var classifier = try Network.init(testing.allocator, 20, &.{.{ .size = 8 }}, 4, 1);
    defer classifier.deinit();
    try testing.expectEqual(@as(?usize, null), codeLayer(&classifier));
}
