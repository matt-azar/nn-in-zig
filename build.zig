const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});

    // Training in debug mode is very slow, so default to a release mode.
    // Use `zig build -Doptimize=safe` to keep bounds and overflow checks,
    // or `-Doptimize=debug` for the quickest compile.
    const optimize = b.option(
        std.builtin.Optimize,
        "optimize",
        "Optimization mode: debug, safe, fast or small (default: fast)",
    ) orelse std.builtin.Optimize.fast;

    const exe = b.addExecutable(.{
        .name = "nn-in-zig",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });

    // The UI is built on SDL2. Its C headers are translated to Zig and
    // imported as the "sdl" module.
    const sdl_bindings = b.addTranslateC(.{
        .root_source_file = b.path("src/sdl.h"),
        .target = target,
        .optimize = optimize,
    });
    exe.root_module.addImport("sdl", sdl_bindings.createModule());

    // On Windows the SDL2 DLLs have to be found when the program starts, so
    // `zig build run` runs a copy of the executable that sits next to them.
    var run_bundle: ?*std.Build.Step.WriteFile = null;

    const resolved = target.result;
    if (resolved.os.tag == .windows and resolved.cpu.arch == .x86_64) {
        // On Windows there is no system SDL2, so use the official prebuilt
        // libraries. The DLLs are installed next to the executable.
        const bundle = b.addWriteFiles();
        run_bundle = bundle;
        const packages = [_]struct { dependency: []const u8, library: []const u8 }{
            .{ .dependency = "sdl2_windows", .library = "SDL2" },
            .{ .dependency = "sdl2_ttf_windows", .library = "SDL2_ttf" },
        };
        // Re-run this script when the `deps` folder appears or disappears.
        b.dependOnDirectoryContents(b.path("."));
        for (packages) |package| {
            // Prefer a local copy in `deps/` (created by
            // scripts/fetch-sdl2-windows.ps1); otherwise let Zig download it.
            const local_dir = b.fmt("deps/{s}", .{package.library});
            const local_dll = b.fmt("{s}/lib/x64/{s}.dll", .{ local_dir, package.library });
            const have_local = if (std.Io.Dir.cwd().access(b.graph.io, local_dll, .{})) |_| true else |_| false;

            const root: std.Build.LazyPath = if (have_local)
                b.path(local_dir)
            else if (b.lazyDependency(package.dependency, .{})) |dep|
                dep.path("")
            else
                continue;

            sdl_bindings.addIncludePath(root.path(b, "include"));
            exe.root_module.addLibraryPath(root.path(b, "lib/x64"));
            exe.root_module.linkSystemLibrary(package.library, .{ .use_pkg_config = .no });

            const dll_name = b.fmt("{s}.dll", .{package.library});
            const dll = root.path(b, b.fmt("lib/x64/{s}", .{dll_name}));
            b.getInstallStep().dependOn(&b.addInstallBinFile(dll, dll_name).step);
            _ = bundle.addCopyFile(dll, dll_name);
        }
    } else {
        exe.root_module.linkSystemLibrary("SDL2", .{});
        exe.root_module.linkSystemLibrary("SDL2_ttf", .{});
        sdl_bindings.linkSystemLibrary("SDL2", .{});
        sdl_bindings.linkSystemLibrary("SDL2_ttf", .{});
    }

    b.installArtifact(exe);

    // `zig build run`. Runs from the project root so that the relative paths
    // `raw/...` and `mnist_model.bin` resolve.
    const run_cmd = if (run_bundle) |bundle| blk: {
        const run = std.Build.Step.Run.create(b, "run nn-in-zig");
        run.addFileArg(bundle.addCopyFile(exe.getEmittedBin(), "nn-in-zig.exe"));
        break :blk run;
    } else b.addRunArtifact(exe);
    run_cmd.setCwd(b.path("."));
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    const run_step = b.step("run", "Run the app");
    run_step.dependOn(&run_cmd.step);

    // `zig build test`. The tests cover the pure-Zig modules and do not need
    // SDL2. They read the MNIST files in `raw/`, so they also run from the
    // project root.
    const test_step = b.step("test", "Run unit tests");
    for ([_][]const u8{ "src/nn.zig", "src/mnist_loader.zig", "src/preprocess.zig", "src/canvas.zig", "src/trainer.zig", "src/playground.zig" }) |path| {
        const unit_tests = b.addTest(.{
            .root_module = b.createModule(.{
                .root_source_file = b.path(path),
                .target = target,
                .optimize = optimize,
            }),
        });
        const run_unit_tests = b.addRunArtifact(unit_tests);
        run_unit_tests.setCwd(b.path("."));
        test_step.dependOn(&run_unit_tests.step);
    }
}
