//! Datasets for the networks in `nn`.
const std = @import("std");

/// Loader for the MNIST handwritten digit files.
pub const mnist = @import("mnist_loader.zig");
/// Generated two-dimensional point sets.
pub const points = @import("points.zig");

test {
    std.testing.refAllDecls(@This());
}
