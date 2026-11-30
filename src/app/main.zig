const std = @import("std");
const Io = std.Io;
const c = @import("sdl");
const mnist_loader = @import("data").mnist;
const ModelSession = @import("model_session.zig").ModelSession;
const trainer_mod = @import("trainer.zig");
const Drawing = @import("drawing.zig").Drawing;
const DigitsView = @import("views/digits_view.zig").DigitsView;
const WeightsView = @import("views/weights_view.zig").WeightsView;
const ActivationsView = @import("views/activations_view.zig").ActivationsView;
const IdealDigitsView = @import("views/ideal_digits_view.zig").IdealDigitsView;
const AutoencoderView = @import("views/autoencoder_view.zig").AutoencoderView;
const Classifier2dView = @import("views/classifier_2d_view.zig").Classifier2dView;
const ui_mod = @import("ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

const train_image_file = "raw/train-images-idx3-ubyte";
const train_label_file = "raw/train-labels-idx1-ubyte";
const test_image_file = "raw/t10k-images-idx3-ubyte";
const test_label_file = "raw/t10k-labels-idx1-ubyte";

const window_width = 940;
const window_height = 700;
const tab_bar_height = 44;

const Tab = enum(u32) {
    digits,
    weights,
    activations,
    ideal_digits,
    autoencoder,
    classifier_2d,

    fn label(self: Tab) []const u8 {
        return switch (self) {
            .digits => "Digits",
            .weights => "Weights",
            .activations => "Activations",
            .ideal_digits => "Ideal Digits",
            .autoencoder => "Autoencoder",
            .classifier_2d => "2D Classifier",
        };
    }
};
const tabs = [_]Tab{ .digits, .weights, .activations, .ideal_digits, .autoencoder, .classifier_2d };
/// Widget identifiers of the tabs; kept apart from those of the views.
const tab_id_base = 900;

const App = struct {
    renderer: *c.SDL_Renderer,
    ui: *Ui,
    tab: Tab = .digits,
    session: *ModelSession,
    drawing: *Drawing,
    digits: *DigitsView,
    weights: *WeightsView,
    activations: *ActivationsView,
    ideal_digits: *IdealDigitsView,
    autoencoder: *AutoencoderView,
    classifier_2d: *Classifier2dView,
    quit: bool = false,

    fn handleEvent(self: *App, event: *const c.SDL_Event) void {
        // An open help popup takes all input except closing the window.
        if (self.ui.modalOpen()) {
            if (event.type == c.SDL_QUIT) self.quit = true;
            self.drawing.stopStroke();
            self.ui.handleEvent(event);
            return;
        }
        switch (event.type) {
            c.SDL_QUIT => self.quit = true,
            c.SDL_KEYDOWN => if (!self.ui.hasFocus()) switch (event.key.keysym.sym) {
                c.SDLK_ESCAPE => if (!self.session.isBusy() and !self.autoencoder.isBusy()) {
                    self.quit = true;
                },
                c.SDLK_SPACE => switch (self.tab) {
                    .classifier_2d => self.classifier_2d.toggleRunning(self.ui),
                    .ideal_digits => self.ideal_digits.toggleRunning(),
                    else => {},
                },
                else => {},
            },
            else => {},
        }
        switch (self.tab) {
            .digits => self.digits.handleEvent(event, self.ui),
            .activations => self.activations.handleEvent(event, self.ui),
            else => {},
        }
        self.ui.handleEvent(event);
    }

    fn drawTabBar(self: *App) void {
        const ui = self.ui;
        ui.fillRect(.{ .x = 0, .y = 0, .w = window_width, .h = tab_bar_height }, theme.background);
        for (tabs, 0..) |tab, i| {
            const rect: Rect = .{ .x = 20 + @as(i32, @intCast(i)) * 124, .y = 0, .w = 120, .h = tab_bar_height };
            if (ui.tab(tab_id_base + @backingInt(tab), rect, tab.label(), self.tab == tab) and self.tab != tab) {
                self.tab = tab;
                ui.focus = null;
                self.drawing.stopStroke();
            }
        }
        ui.line(0, tab_bar_height - 1, window_width, tab_bar_height - 1, theme.border);
    }

    fn run(self: *App) void {
        while (!self.quit) {
            const frame_start = c.SDL_GetTicks();

            self.ui.beginFrame();
            var event: c.SDL_Event = undefined;
            while (c.SDL_PollEvent(&event) != 0) self.handleEvent(&event);

            if (self.session.update()) |model_event| self.digits.modelEvent(model_event);
            self.drawing.update();
            self.digits.update();
            self.autoencoder.update();
            self.classifier_2d.update();

            self.ui.clear(theme.background);
            const modal = self.ui.modalOpen();
            if (modal) self.ui.beginModal();
            self.drawTabBar();
            switch (self.tab) {
                .digits => self.digits.draw(self.ui),
                .weights => self.weights.draw(self.ui, self.session),
                .activations => self.activations.draw(self.ui),
                .ideal_digits => self.ideal_digits.draw(self.ui),
                .autoencoder => self.autoencoder.draw(self.ui),
                .classifier_2d => self.classifier_2d.draw(self.ui),
            }
            // A popup opened during this frame is drawn from the next one.
            if (modal) self.ui.endModal(window_width, window_height);
            self.ui.endFrame();
            c.SDL_RenderPresent(self.renderer);

            // Roughly 60 frames per second.
            const elapsed = c.SDL_GetTicks() - frame_start;
            if (elapsed < 16) c.SDL_Delay(16 - elapsed);
        }
    }
};

/// Opens a TrueType font. `override` (the NN_FONT environment variable) takes
/// precedence; otherwise a few common system locations are tried.
fn openFonts(renderer: *c.SDL_Renderer, override: ?[*:0]const u8) !Ui {
    const candidates = [_][*:0]const u8{
        // Debian / Ubuntu
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        // Fedora
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
        // Arch
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        // Windows
        "C:\\Windows\\Fonts\\segoeui.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        // macOS
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    };
    if (override) |path| {
        if (Ui.init(renderer, path)) |ui| return ui else |_| {}
    }
    for (candidates) |path| {
        if (Ui.init(renderer, path)) |ui| return ui else |_| {}
    }
    return error.FontNotFound;
}

fn sdlFailure(what: []const u8) error{SdlFailed} {
    std.log.err("{s}: {s}. Is a display available?", .{ what, c.SDL_GetError() });
    return error.SdlFailed;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    // The dataset is loaded once and shared, read-only, with the training thread.
    const train_images = try loadImagesOrExplain(allocator, io, train_image_file);
    defer train_images.deinit(allocator);
    const train_labels = try loadLabelsOrExplain(allocator, io, train_label_file);
    defer allocator.free(train_labels);
    const test_images = try loadImagesOrExplain(allocator, io, test_image_file);
    defer test_images.deinit(allocator);
    const test_labels = try loadLabelsOrExplain(allocator, io, test_label_file);
    defer allocator.free(test_labels);

    if (train_images.count != train_labels.len or test_images.count != test_labels.len) {
        std.log.err("Mismatch between the number of images and labels.", .{});
        return error.DatasetMismatch;
    }

    // main() is defined in Zig rather than through SDL_main.
    c.SDL_SetMainReady();
    if (c.SDL_Init(c.SDL_INIT_VIDEO) != 0) return sdlFailure("Could not initialize SDL");
    defer c.SDL_Quit();
    if (c.TTF_Init() != 0) return sdlFailure("Could not initialize SDL_ttf");
    defer c.TTF_Quit();

    const centered: c_int = 0x2FFF0000; // SDL_WINDOWPOS_CENTERED
    const window = c.SDL_CreateWindow(
        "Neural Network in Zig - MNIST digits",
        centered,
        centered,
        window_width,
        window_height,
        0,
    ) orelse return sdlFailure("Could not create the window");
    defer c.SDL_DestroyWindow(window);

    const renderer = c.SDL_CreateRenderer(window, -1, 0) orelse return sdlFailure("Could not create the renderer");
    defer c.SDL_DestroyRenderer(renderer);

    const font_override: ?[:0]u8 = if (init.environ_map.get("NN_FONT")) |path|
        try allocator.dupeSentinel(u8, path, 0)
    else
        null;
    defer if (font_override) |path| allocator.free(path);

    var ui = openFonts(renderer, if (font_override) |path| path.ptr else null) catch |err| {
        std.log.err(
            "No usable TrueType font was found. Set the NN_FONT environment variable to the path of a .ttf file.",
            .{},
        );
        return err;
    };
    defer ui.deinit();

    var seed: u64 = undefined;
    io.random(std.mem.asBytes(&seed));
    var seed_prng = std.Random.DefaultPrng.init(seed);

    const dataset: trainer_mod.Dataset = .{
        .train_images = train_images,
        .train_labels = train_labels,
        .test_images = test_images,
        .test_labels = test_labels,
    };
    var session = try ModelSession.init(allocator, io, dataset);
    defer session.deinit();

    var drawing = Drawing.init(allocator, renderer) catch |err| switch (err) {
        error.SdlFailed => return sdlFailure("Could not create a texture"),
        else => |e| return e,
    };
    defer drawing.deinit();

    var digits = DigitsView.init(&drawing, &session, seed_prng.random().int(u64));

    var weights = WeightsView.init(allocator, renderer) catch |err| switch (err) {
        error.SdlFailed => return sdlFailure("Could not create a texture"),
        else => |e| return e,
    };
    defer weights.deinit();

    var activations = ActivationsView.init(allocator, renderer, &drawing, &session) catch |err| switch (err) {
        error.SdlFailed => return sdlFailure("Could not create a texture"),
        else => |e| return e,
    };
    defer activations.deinit();

    var ideal_digits = IdealDigitsView.init(renderer, &session, seed_prng.random().int(u64)) catch |err| switch (err) {
        error.SdlFailed => return sdlFailure("Could not create a texture"),
    };
    defer ideal_digits.deinit();

    var autoencoder = AutoencoderView.init(allocator, io, renderer, dataset, seed_prng.random().int(u64)) catch |err| switch (err) {
        error.SdlFailed => return sdlFailure("Could not create a texture"),
        else => |e| return e,
    };
    defer autoencoder.deinit();

    var classifier_2d = Classifier2dView.init(allocator, renderer, seed_prng.random().int(u64)) catch |err| switch (err) {
        error.SdlFailed => return sdlFailure("Could not create a texture"),
        else => |e| return e,
    };
    defer classifier_2d.deinit();

    var app: App = .{
        .renderer = renderer,
        .ui = &ui,
        .session = &session,
        .drawing = &drawing,
        .digits = &digits,
        .weights = &weights,
        .activations = &activations,
        .ideal_digits = &ideal_digits,
        .autoencoder = &autoencoder,
        .classifier_2d = &classifier_2d,
    };

    c.SDL_StartTextInput();
    defer c.SDL_StopTextInput();

    app.run();
}

fn explainMissingFile(file_name: []const u8, err: anyerror) void {
    std.log.err(
        "Could not load '{s}': {s}. Run the program from the project root (e.g. with `zig build run`).",
        .{ file_name, @errorName(err) },
    );
}

fn loadImagesOrExplain(allocator: std.mem.Allocator, io: Io, file_name: []const u8) !mnist_loader.Images {
    return mnist_loader.loadImages(allocator, io, file_name) catch |err| {
        explainMissingFile(file_name, err);
        return err;
    };
}

fn loadLabelsOrExplain(allocator: std.mem.Allocator, io: Io, file_name: []const u8) ![]u8 {
    return mnist_loader.loadLabels(allocator, io, file_name) catch |err| {
        explainMissingFile(file_name, err);
        return err;
    };
}
