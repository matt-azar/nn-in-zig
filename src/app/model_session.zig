//! The MNIST model shared by the tabs: the network currently in use, the
//! background trainer that produces new ones, and what is known about it.
//! Owned by `main`; the tabs read it and ask it to train or load.
const std = @import("std");
const Io = std.Io;
const nn = @import("nn");
const Network = nn.Network;
const trainer_mod = @import("trainer.zig");
const Trainer = trainer_mod.Trainer;

/// Where trained models are saved, in the binary format of the `nn` module.
pub const model_file = "mnist.model";
/// The text model of earlier versions, imported if `model_file` does not exist.
pub const legacy_model_file = "mnist_model.bin";

/// Reported once when background training or loading ends.
pub const Event = struct {
    status: trainer_mod.Status,
    kind: trainer_mod.Kind,
    err: ?anyerror,
    /// The model came from `legacy_model_file`.
    loaded_legacy: bool,
    /// This was the automatic load at startup, where a missing model file
    /// is not worth a warning.
    at_startup: bool,
};

pub const ModelSession = struct {
    allocator: std.mem.Allocator,
    trainer: *Trainer,

    /// The model in use, if any.
    net: ?Network = null,
    /// Changes whenever background work ends, so that tabs can tell when to
    /// refresh what they show.
    generation: u32 = 0,
    /// Accuracy of `net` on the test set, in percent.
    accuracy: ?f64 = null,
    description_buffer: [128]u8 = undefined,
    description_len: usize = 0,
    at_startup: bool = true,

    /// Creates the session and starts loading the saved model, if there is one.
    pub fn init(allocator: std.mem.Allocator, io: Io, data: trainer_mod.Dataset) !ModelSession {
        const trainer = try allocator.create(Trainer);
        errdefer allocator.destroy(trainer);
        trainer.init(allocator, io, Io.Dir.cwd(), model_file, legacy_model_file, data, .classify);
        try trainer.startLoading();
        return .{ .allocator = allocator, .trainer = trainer };
    }

    pub fn deinit(self: *ModelSession) void {
        self.trainer.deinit();
        self.allocator.destroy(self.trainer);
        if (self.net) |*net| net.deinit();
    }

    /// Whether training or loading is in progress.
    pub fn isBusy(self: *const ModelSession) bool {
        return self.trainer.isRunning();
    }

    /// A line such as "784-32-64-10, ReLU, trained for 5 epochs".
    pub fn description(self: *const ModelSession) []const u8 {
        if (self.net == null) return "No model loaded";
        return self.description_buffer[0..self.description_len];
    }

    fn describe(self: *ModelSession, comptime format: []const u8, args: anytype) void {
        const net = &(self.net orelse return);
        var writer: Io.Writer = .fixed(&self.description_buffer);
        var arch_buffer: [64]u8 = undefined;
        writer.print("{s}", .{net.describe(&arch_buffer)}) catch {};
        if (net.firstActivation()) |activation| writer.print(", {s}", .{activation.label()}) catch {};
        writer.print(", " ++ format, args) catch {};
        self.description_len = writer.buffered().len;
    }

    /// Call once per frame. When background work has ended, adopts its
    /// result and returns what happened.
    pub fn update(self: *ModelSession) ?Event {
        const status = self.trainer.poll() orelse return null;
        const event: Event = .{
            .status = status,
            .kind = self.trainer.kind,
            .err = self.trainer.err,
            .loaded_legacy = self.trainer.loaded_legacy,
            .at_startup = self.at_startup,
        };
        self.at_startup = false;
        self.generation +%= 1;

        if (status == .succeeded) {
            if (self.trainer.takeNetwork()) |new_net| {
                if (self.net) |*old| old.deinit();
                self.net = new_net;
                self.accuracy = self.trainer.accuracy;
                switch (event.kind) {
                    .train => {
                        const epochs = self.trainer.epochs;
                        self.describe("trained for {d} epoch{s}", .{ epochs, if (epochs == 1) "" else "s" });
                    },
                    .load => if (event.loaded_legacy) {
                        self.describe("imported from {s}", .{legacy_model_file});
                    } else {
                        self.describe("loaded from {s}", .{model_file});
                    },
                }
            }
        }
        return event;
    }
};
