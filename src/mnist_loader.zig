//! Loader for the MNIST IDX files (http://yann.lecun.com/exdb/mnist/).
//! Paths are resolved relative to the current working directory.
const std = @import("std");
const Io = std.Io;

pub const image_rows = 28;
pub const image_cols = 28;
pub const image_size = image_rows * image_cols;
pub const num_classes = 10;

const image_magic = 0x00000803;
const label_magic = 0x00000801;

/// A set of 28x28 grayscale images stored in one contiguous buffer.
pub const Images = struct {
    data: []u8,
    count: usize,

    /// Returns the pixels of image `i`, in row-major order.
    pub fn get(self: Images, i: usize) *const [image_size]u8 {
        return self.data[i * image_size ..][0..image_size];
    }

    pub fn deinit(self: Images, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
    }
};

/// Loads an IDX3 image file. The caller owns the result and must call `deinit`.
pub fn loadImages(allocator: std.mem.Allocator, io: Io, file_name: []const u8) !Images {
    const file = try Io.Dir.cwd().openFile(io, file_name, .{});
    defer file.close(io);
    var read_buffer: [4096]u8 = undefined;
    var file_reader = file.reader(io, &read_buffer);
    const reader = &file_reader.interface;

    const header = reader.takeArray(16) catch return error.InvalidFileLength;
    if (std.mem.readInt(u32, header[0..4], .big) != image_magic) return error.InvalidMagicNumber;

    const count: usize = std.mem.readInt(u32, header[4..8], .big);
    const rows = std.mem.readInt(u32, header[8..12], .big);
    const cols = std.mem.readInt(u32, header[12..16], .big);
    if (rows != image_rows or cols != image_cols) return error.InvalidDimensions;

    const data = try allocator.alloc(u8, count * image_size);
    errdefer allocator.free(data);
    reader.readSliceAll(data) catch return error.InvalidFileLength;

    return .{ .data = data, .count = count };
}

/// Loads an IDX1 label file. Every label is guaranteed to be less than
/// `num_classes`. The caller owns the returned slice.
pub fn loadLabels(allocator: std.mem.Allocator, io: Io, file_name: []const u8) ![]u8 {
    const file = try Io.Dir.cwd().openFile(io, file_name, .{});
    defer file.close(io);
    var read_buffer: [4096]u8 = undefined;
    var file_reader = file.reader(io, &read_buffer);
    const reader = &file_reader.interface;

    const header = reader.takeArray(8) catch return error.InvalidFileLength;
    if (std.mem.readInt(u32, header[0..4], .big) != label_magic) return error.InvalidMagicNumber;

    const count: usize = std.mem.readInt(u32, header[4..8], .big);
    const labels = try allocator.alloc(u8, count);
    errdefer allocator.free(labels);
    reader.readSliceAll(labels) catch return error.InvalidFileLength;

    for (labels) |label| {
        if (label >= num_classes) return error.InvalidLabel;
    }
    return labels;
}

/// Prints an image to stderr as ASCII art.
pub fn displayImage(image: *const [image_size]u8) void {
    for (0..image_rows) |i| {
        for (0..image_cols) |j| {
            const pixel = image[i * image_cols + j];
            const char: u8 = if (pixel >= 192) '#' else if (pixel >= 128) '*' else if (pixel > 64) '.' else ' ';
            std.debug.print("{c}", .{char});
        }
        std.debug.print("\n", .{});
    }
}

//  .     .   .      o       .          .       *  . .     .
//    .  *  |     .    .==============  .     .   .     * .    .
//        --o--         | unit tests |     *    |      ..    .
//     *    |       *  .==============   .    --*--  .     * .
//  .     .    .    .   . . .      .        .   |   .    .  .

// Run with `zig build test` from the project root so that `raw/` is found.

test "load training set" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const images = try loadImages(allocator, io, "raw/train-images-idx3-ubyte");
    defer images.deinit(allocator);
    const labels = try loadLabels(allocator, io, "raw/train-labels-idx1-ubyte");
    defer allocator.free(labels);

    try std.testing.expectEqual(@as(usize, 60000), images.count);
    try std.testing.expectEqual(images.count, labels.len);
    // The first MNIST training sample is a 5.
    try std.testing.expectEqual(@as(u8, 5), labels[0]);
}

test "load test set" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const images = try loadImages(allocator, io, "raw/t10k-images-idx3-ubyte");
    defer images.deinit(allocator);
    const labels = try loadLabels(allocator, io, "raw/t10k-labels-idx1-ubyte");
    defer allocator.free(labels);

    try std.testing.expectEqual(@as(usize, 10000), images.count);
    try std.testing.expectEqual(images.count, labels.len);
}

test "wrong file type is rejected" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    try std.testing.expectError(error.InvalidMagicNumber, loadImages(allocator, io, "raw/train-labels-idx1-ubyte"));
    try std.testing.expectError(error.InvalidMagicNumber, loadLabels(allocator, io, "raw/train-images-idx3-ubyte"));
}
