//! Saving and loading networks.
//!
//! File format (all integers little-endian):
//!   magic            4 bytes  "NNZ2"
//!   float bits       u8       32 or 64
//!   input shape      3 x u32  channels, height, width
//!   hidden layers    u32      number of hidden layers
//!   per hidden layer:  kind u8, size u32, kernel u32, activation u8
//!   output size      u32
//!   output kind      u8       softmax, sigmoid or linear
//!   per layer (hidden layers, then the output layer):
//!     weights, then biases, as little-endian floats
//!
//! Files with the magic "NNZ1" are the same without the output kind, and are
//! read as softmax networks.
const std = @import("std");
const Io = std.Io;
const nn = @import("nn.zig");
const NetworkOf = nn.NetworkOf;
const Activation = nn.Activation;
const LayerKind = nn.LayerKind;
const LayerSpec = nn.LayerSpec;
const Shape = nn.Shape;
const max_hidden_layers = nn.max_hidden_layers;

const magic = "NNZ2";
const magic_v1 = "NNZ1";

/// Saves the architecture and parameters to a file in `dir`.
pub fn save(comptime Float: type, net: *const NetworkOf(Float), dir: Io.Dir, io: Io, file_name: []const u8) !void {
    comptime std.debug.assert(@import("builtin").cpu.arch.endian() == .little);

    const file = try dir.createFile(io, file_name, .{ .truncate = true });
    defer file.close(io);
    var write_buffer: [4096]u8 = undefined;
    var file_writer = file.writer(io, &write_buffer);
    const writer = &file_writer.interface;

    try writer.writeAll(magic);
    try writer.writeByte(@bitSizeOf(Float));
    try writeU32(writer, @intCast(net.input_shape.channels));
    try writeU32(writer, @intCast(net.input_shape.height));
    try writeU32(writer, @intCast(net.input_shape.width));
    const hidden = net.hiddenLayers();
    try writeU32(writer, @intCast(hidden.len));
    for (hidden) |layer| {
        try writer.writeByte(@backingInt(layer.kind));
        try writeU32(writer, layer.spec.size);
        try writeU32(writer, layer.spec.kernel);
        try writer.writeByte(@backingInt(layer.activation));
    }
    try writeU32(writer, @intCast(net.outputSize()));
    try writer.writeByte(@backingInt(net.output_kind));
    for (net.layers) |layer| {
        try writer.writeAll(std.mem.sliceAsBytes(layer.weights));
        try writer.writeAll(std.mem.sliceAsBytes(layer.biases));
    }
    try writer.flush();
}

/// Loads a network saved by `save`. The architecture comes from
/// the file. The caller owns the result.
pub fn load(comptime Float: type, allocator: std.mem.Allocator, dir: Io.Dir, io: Io, file_name: []const u8) !NetworkOf(Float) {
    const file = try dir.openFile(io, file_name, .{});
    defer file.close(io);
    var read_buffer: [4096]u8 = undefined;
    var file_reader = file.reader(io, &read_buffer);
    const reader = &file_reader.interface;

    const file_magic = reader.takeArray(magic.len) catch return error.InvalidModelFile;
    const version: u8 = if (std.mem.eql(u8, file_magic, magic))
        2
    else if (std.mem.eql(u8, file_magic, magic_v1))
        1
    else
        return error.InvalidModelFile;
    const float_bits = reader.takeByte() catch return error.InvalidModelFile;
    if (float_bits != @bitSizeOf(Float)) return error.UnsupportedFloatType;

    const input_shape: Shape = .{
        .channels = try readU32(reader),
        .height = try readU32(reader),
        .width = try readU32(reader),
    };
    if (input_shape.channels > 1 << 20 or input_shape.height > 1 << 20 or input_shape.width > 1 << 20) {
        return error.InvalidModelFile;
    }
    const hidden_count = try readU32(reader);
    if (hidden_count > max_hidden_layers) return error.InvalidModelFile;
    var specs: [max_hidden_layers]LayerSpec = undefined;
    for (specs[0..hidden_count]) |*spec| {
        const kind_byte = reader.takeByte() catch return error.InvalidModelFile;
        const kind = std.enums.fromInt(LayerKind, kind_byte) orelse return error.InvalidModelFile;
        const size = try readU32(reader);
        const kernel = try readU32(reader);
        const activation_byte = reader.takeByte() catch return error.InvalidModelFile;
        const activation = std.enums.fromInt(Activation, activation_byte) orelse return error.InvalidModelFile;
        spec.* = .{ .kind = kind, .size = size, .kernel = kernel, .activation = activation };
    }
    const output_size = try readU32(reader);
    var output_kind: nn.OutputKind = .softmax;
    if (version >= 2) {
        const kind_byte = reader.takeByte() catch return error.InvalidModelFile;
        output_kind = std.enums.fromInt(nn.OutputKind, kind_byte) orelse return error.InvalidModelFile;
    }

    var network = NetworkOf(Float).initConfig(allocator, .{
        .input_shape = input_shape,
        .hidden = specs[0..hidden_count],
        .output_size = output_size,
        .output_kind = output_kind,
    }) catch |err| switch (err) {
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
pub fn loadLegacyText(comptime Float: type, allocator: std.mem.Allocator, dir: Io.Dir, io: Io, file_name: []const u8) !NetworkOf(Float) {
    const file = try dir.openFile(io, file_name, .{});
    defer file.close(io);
    var read_buffer: [4096]u8 = undefined;
    var file_reader = file.reader(io, &read_buffer);
    const reader = &file_reader.interface;

    const hidden = [_]LayerSpec{ .{ .size = 32 }, .{ .size = 64 } };
    var network = try NetworkOf(Float).initShaped(allocator, .{ .channels = 1, .height = 28, .width = 28 }, &hidden, 10, 0);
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

fn writeU32(writer: *Io.Writer, value: u32) !void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, value, .little);
    try writer.writeAll(&bytes);
}

fn readU32(reader: *Io.Reader) !u32 {
    const bytes = reader.takeArray(4) catch return error.InvalidModelFile;
    return std.mem.readInt(u32, bytes, .little);
}

const testing = std.testing;
const Network = nn.Network;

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

    // A convolutional network round-trips too.
    const image: Shape = .{ .channels = 1, .height = 10, .width = 10 };
    const conv_hidden = [_]LayerSpec{
        .{ .kind = .conv, .size = 3, .kernel = 5, .activation = .tanh },
        .{ .kind = .max_pool, .size = 2 },
        .{ .size = 7 },
    };
    var cnn = try Network.initShaped(testing.allocator, image, &conv_hidden, 4, 8);
    defer cnn.deinit();
    cnn.initializeParameters();
    try cnn.saveToDir(tmp.dir, testing.io, "cnn");
    var loaded_cnn = try Network.loadFromDir(testing.allocator, tmp.dir, testing.io, "cnn");
    defer loaded_cnn.deinit();
    try testing.expect(cnn.sameArchitecture(&loaded_cnn));
    try testing.expect(loaded_cnn.matchesSpecs(&conv_hidden));
    try testing.expect(loaded_cnn.input_shape.eql(image));
    try testing.expectEqual(nn.OutputKind.softmax, loaded_cnn.output_kind);

    // The kind of output layer is kept.
    var regressor = try Network.initConfig(testing.allocator, .{
        .input_shape = Shape.flat(6),
        .hidden = &.{.{ .size = 3, .activation = .tanh }},
        .output_size = 6,
        .output_kind = .sigmoid,
        .seed = 9,
    });
    defer regressor.deinit();
    regressor.initializeParameters();
    try regressor.saveToDir(tmp.dir, testing.io, "regressor");
    var loaded_regressor = try Network.loadFromDir(testing.allocator, tmp.dir, testing.io, "regressor");
    defer loaded_regressor.deinit();
    try testing.expectEqual(nn.OutputKind.sigmoid, loaded_regressor.output_kind);
    try testing.expect(regressor.sameArchitecture(&loaded_regressor));
    for (cnn.layers, loaded_cnn.layers) |a, b| {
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
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "short", .data = "NNZ1\x20\x01\x00\x00\x00\x01\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00\x03\x00\x00\x00abcd" });
    try testing.expectError(error.InvalidModelFile, Network.loadFromDir(testing.allocator, tmp.dir, testing.io, "short"));

    try testing.expectError(error.FileNotFound, Network.loadFromDir(testing.allocator, tmp.dir, testing.io, "missing"));
}

test "version 1 files, without an output kind, still load" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // 2 inputs, no hidden layers, 2 outputs: 4 weights and 2 biases.
    const header = "NNZ1\x20" ++ "\x01\x00\x00\x00" ++ "\x01\x00\x00\x00" ++ "\x02\x00\x00\x00" ++
        "\x00\x00\x00\x00" ++ "\x02\x00\x00\x00";
    const values = [_]f32{ 1.0, 2.0, 3.0, 4.0, 0.5, -0.5 };
    var bytes: [header.len + @sizeOf(@TypeOf(values))]u8 = undefined;
    @memcpy(bytes[0..header.len], header);
    @memcpy(bytes[header.len..], std.mem.sliceAsBytes(&values));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "v1", .data = &bytes });

    var net = try Network.loadFromDir(testing.allocator, tmp.dir, testing.io, "v1");
    defer net.deinit();
    try testing.expectEqual(nn.OutputKind.softmax, net.output_kind);
    try testing.expectEqualSlices(f32, &.{ 1.0, 2.0, 3.0, 4.0 }, net.layers[0].weights);
    try testing.expectEqualSlices(f32, &.{ 0.5, -0.5 }, net.layers[0].biases);
}

test "the old text format loads into a 784-32-64-10 network" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // One number per line: the value of line n (counting from zero) is n / 1000.
    const count = 784 * 32 + 32 * 64 + 64 * 10 + 32 + 64 + 10;
    {
        const file = try tmp.dir.createFile(testing.io, "old", .{});
        defer file.close(testing.io);
        var buffer: [4096]u8 = undefined;
        var file_writer = file.writer(testing.io, &buffer);
        const writer = &file_writer.interface;
        for (0..count) |n| try writer.print("{d}\n", .{@as(f64, @floatFromInt(n)) / 1000.0});
        try writer.flush();
    }

    var net = try Network.loadLegacyText(testing.allocator, tmp.dir, testing.io, "old");
    defer net.deinit();
    try testing.expectEqual(@as(usize, count), net.parameterCount());
    try testing.expect(net.input_shape.eql(.{ .channels = 1, .height = 28, .width = 28 }));
    // The order is weights1, weights2, weights3, biases1, biases2, biases3.
    try testing.expectApproxEqAbs(@as(f32, 0.0), net.layers[0].weights[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 25.088), net.layers[1].weights[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 27.136), net.layers[2].weights[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 27.776), net.layers[0].biases[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 27.881), net.layers[2].biases[9], 1e-4);

    // A file that is too short is rejected.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "short", .data = "0.5\n0.25\n" });
    try testing.expectError(error.InvalidModelFile, Network.loadLegacyText(testing.allocator, tmp.dir, testing.io, "short"));
}
