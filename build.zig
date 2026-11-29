const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});

    // Training in Debug mode is very slow, so default to ReleaseSafe.
    // Override with e.g. `zig build -Doptimize=ReleaseFast`.
    const optimize = b.option(
        std.builtin.OptimizeMode,
        "optimize",
        "Optimization mode (default: ReleaseSafe)",
    ) orelse .ReleaseSafe;

    const exe = b.addExecutable(.{
        .name = "nn-in-zig",
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });

    // The GUI is written in C on top of SDL2.
    exe.addIncludePath(b.path("src"));
    exe.addCSourceFiles(.{
        .root = b.path("src"),
        .files = &.{ "draw_gui.c", "gui_options.c" },
        .flags = &.{ "-Wall", "-Wextra" },
    });
    exe.linkSystemLibrary("SDL2");
    exe.linkSystemLibrary("SDL2_ttf");
    exe.linkLibC();

    b.installArtifact(exe);

    // `zig build run`. Runs from the project root so that the relative paths
    // `raw/...` and `mnist_model.bin` resolve.
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.setCwd(b.path("."));
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);

    const run_step = b.step("run", "Run the app");
    run_step.dependOn(&run_cmd.step);

    // `zig build test`. The tests cover the pure-Zig modules and do not need
    // SDL2. They read the MNIST files in `raw/`, so they also run from the
    // project root.
    const test_step = b.step("test", "Run unit tests");
    for ([_][]const u8{ "src/nn.zig", "src/mnist_loader.zig", "src/preprocess.zig" }) |path| {
        const unit_tests = b.addTest(.{
            .root_source_file = b.path(path),
            .target = target,
            .optimize = optimize,
        });
        const run_unit_tests = b.addRunArtifact(unit_tests);
        run_unit_tests.setCwd(b.path("."));
        test_step.dependOn(&run_unit_tests.step);
    }
}
