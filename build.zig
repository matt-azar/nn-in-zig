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

    // The neural network library. It depends on nothing but the standard
    // library, and other projects can import it as the "nn" module.
    const nn = b.addModule("nn", .{
        .root_source_file = b.path("src/nn/nn.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Datasets: the MNIST loader and generated point sets.
    const data = b.addModule("data", .{
        .root_source_file = b.path("src/data/data.zig"),
        .target = target,
        .optimize = optimize,
    });

    const library_imports = [_]std.Build.Module.Import{
        .{ .name = "nn", .module = nn },
        .{ .name = "data", .module = data },
    };

    // The application: a window for training and trying out networks.
    const exe = b.addExecutable(.{
        .name = "nn-in-zig",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/app/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &library_imports,
        }),
    });

    // The UI is built on SDL2. Its C headers are translated to Zig and
    // imported as the "sdl" module.
    const sdl_bindings = b.addTranslateC(.{
        .root_source_file = b.path("src/app/sdl.h"),
        .target = target,
        .optimize = optimize,
    });
    exe.root_module.addImport("sdl", sdl_bindings.createModule());

    // On Windows the SDL2 DLLs have to be found when the program starts, so
    // `zig build run` runs a copy of the executable that sits next to them.
    var run_bundle: ?*std.Build.Step.WriteFile = null;

    // `zig build dist` collects everything needed to run the program on a
    // machine without Zig into one folder, ready to be zipped and shared.
    const dist_name = b.fmt("nn-in-zig-{s}-{s}", .{ @tagName(target.result.os.tag), @tagName(target.result.cpu.arch) });
    const dist_dir: std.Build.InstallDir = .{ .custom = dist_name };
    const dist_step = b.step("dist", "Collect the program and its data into one folder for sharing");

    const resolved = target.result;
    if (resolved.os.tag == .windows) {
        // A window only: no console appears when the program is started by
        // double-clicking it. Errors are reported in a message box.
        exe.subsystem = .windows;
    }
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

            // The DLL and the licence of the library go into the shared folder.
            dist_step.dependOn(&b.addInstallFileWithDir(dll, dist_dir, dll_name).step);
            dist_step.dependOn(&b.addInstallFileWithDir(
                root.path(b, "LICENSE.txt"),
                dist_dir,
                b.fmt("licenses/{s}-LICENSE.txt", .{package.library}),
            ).step);
        }
    } else {
        exe.root_module.linkSystemLibrary("SDL2", .{});
        exe.root_module.linkSystemLibrary("SDL2_ttf", .{});
        sdl_bindings.linkSystemLibrary("SDL2", .{});
        sdl_bindings.linkSystemLibrary("SDL2_ttf", .{});
    }

    b.installArtifact(exe);

    // The rest of the shared folder: the program, the data and a note on
    // how to run it.
    dist_step.dependOn(&b.addInstallArtifact(exe, .{
        .dest_dir = .{ .override = dist_dir },
        .pdb_dir = .disabled,
    }).step);
    dist_step.dependOn(&b.addInstallDirectory(.{
        .source_dir = b.path("raw"),
        .install_dir = dist_dir,
        .install_subdir = "raw",
    }).step);
    dist_step.dependOn(&b.addInstallFileWithDir(b.path("mnist_model.bin"), dist_dir, "mnist_model.bin").step);
    if (resolved.os.tag == .windows) {
        dist_step.dependOn(&b.addInstallFileWithDir(b.path("packaging/README-windows.txt"), dist_dir, "README.txt").step);
    }

    // `zig build run`. Runs from the project root so that the relative paths
    // `raw/...` and the model files resolve.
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

    // `zig build test`. None of the tests need SDL2. Some read the MNIST
    // files in `raw/`, so they run from the project root.
    const test_step = b.step("test", "Run unit tests");
    var test_modules: std.ArrayList(*std.Build.Module) = .empty;
    test_modules.append(b.graph.arena, nn) catch @panic("OOM");
    test_modules.append(b.graph.arena, data) catch @panic("OOM");
    // The parts of the application that do not touch the window.
    for ([_][]const u8{ "canvas.zig", "preprocess.zig", "trainer.zig", "schedule.zig", "classifier_2d.zig", "autoencoder.zig", "loss_surface.zig", "relief.zig", "descent.zig", "weight_plane.zig" }) |file| {
        test_modules.append(b.graph.arena, b.createModule(.{
            .root_source_file = b.path(b.fmt("src/app/{s}", .{file})),
            .target = target,
            .optimize = optimize,
            .imports = &library_imports,
        })) catch @panic("OOM");
    }
    for (test_modules.items) |module| {
        const run_unit_tests = b.addRunArtifact(b.addTest(.{ .root_module = module }));
        run_unit_tests.setCwd(b.path("."));
        test_step.dependOn(&run_unit_tests.step);
    }
}
