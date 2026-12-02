//! The "Descent" tab: gradient descent shown on a loss surface, from above as
//! a contour map and in three dimensions.
//!
//! The surface is either the whole loss surface of a model with two weights,
//! on which gradient descent runs here, or a plane through the weight space
//! of a network. The network is trained here, by the same stochastic
//! gradient descent as on the other tabs, and its recorded training is then
//! replayed across the plane: see weight_plane.zig.
const std = @import("std");
const c = @import("sdl");
const nn = @import("nn");
const points_mod = @import("data").points;
const descent_mod = @import("../descent.zig");
const Descent = descent_mod.Descent;
const weight_plane = @import("../weight_plane.zig");
const WeightPlane = weight_plane.WeightPlane;
const Dataset = @import("../trainer.zig").Dataset;
const help = @import("../help.zig");
const relief = @import("../relief.zig");
const surface_3d = @import("surface_3d.zig");
const Surface3d = surface_3d.Surface3d;
const model_inset = @import("model_inset.zig");
const schedule_control = @import("schedule_control.zig");
const schedule_mod = @import("../schedule.zig");
const Schedule = schedule_mod.Schedule;
const rich_text = @import("../rich_text.zig");
const ModelInset = model_inset.ModelInset;
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

const max_learning_rate = 100.0;
/// The numbers of the schedules are per step: of gradient descent on a
/// model, or from one recording of a network's training to the next.
const schedule_defaults: schedule_control.Defaults = .{
    .kind = .constant,
    .exponential = "0.98",
    .inverse_time = "0.05",
    .cosine_period = "100",
    .plateau = "0.5",
};
/// For the plateau schedule: the loss is averaged over this many steps. Few
/// enough that descent which is diverging on the bowl is caught in time.
const plateau_window = 5;

/// What is shown.
const Scenario = enum {
    // Models with two weights, for gradient descent; see descent.zig.
    bowl,
    ravine,
    saddle,
    // Networks, each trained here and shown on a plane through its training.
    spiral,
    circles,
    xor,
    digits,

    fn label(self: Scenario) []const u8 {
        return switch (self) {
            .bowl => "Bowl",
            .ravine => "Ravine",
            .saddle => "Saddle",
            .spiral => "Spiral",
            .circles => "Circles",
            .xor => "XOR",
            .digits => "Digits",
        };
    }

    fn modelKind(self: Scenario) ?descent_mod.ModelKind {
        return switch (self) {
            .bowl => .bowl,
            .ravine => .ravine,
            .saddle => .saddle,
            else => null,
        };
    }

    fn pointShape(self: Scenario) ?points_mod.Shape {
        return switch (self) {
            .spiral => .spiral,
            .circles => .circles,
            .xor => .xor,
            else => null,
        };
    }

    /// A learning rate that shows descent well, or that trains the network
    /// well.
    fn defaultRate(self: Scenario) f32 {
        return switch (self) {
            .bowl, .ravine, .saddle => descent_mod.Model.init(self.modelKind().?).default_rate,
            .spiral, .circles, .xor, .digits => 0.01,
        };
    }

    /// The direction the surface is first seen from: for the models, one
    /// from which the way down to the minimum is in view.
    fn defaultView(self: Scenario) surface_3d.View {
        return switch (self) {
            // From high enough to see over the rim.
            .bowl => .{ .yaw = 0.6, .pitch = 0.85 },
            // Along the valley.
            .ravine => .{ .yaw = -0.95, .pitch = 0.62 },
            // Into the valley that descent reaches from the default start.
            .saddle => .{ .yaw = 0.6 + std.math.pi, .pitch = 0.62 },
            // From high up: the route can go anywhere.
            .spiral, .circles, .xor, .digits => .{ .yaw = 0.6, .pitch = 0.95 },
        };
    }
};

const model_scenarios = [_]Scenario{ .bowl, .ravine, .saddle };
const network_scenarios = [_]Scenario{ .spiral, .circles, .xor, .digits };

// How the networks are built and trained. The classifiers of points are
// those of the 2D Classifier tab.
const point_hidden = [_]nn.LayerSpec{ .{ .size = 16 }, .{ .size = 16 } };
const digit_hidden = [_]nn.LayerSpec{.{ .size = 16 }};
/// The digit network is trained on this many images, and the loss is
/// measured on the first `digits_shown` of them.
const digits_trained = 10_000;
const digits_shown = 400;
const digit_size = 28 * 28;
/// The weights of the digit network are recorded after every this many
/// images. Those of a classifier of points are recorded after every epoch.
const digits_record_interval = 100;

/// How the network of a scenario is trained, with the learning rate and
/// schedule that are set.
fn recipeOf(scenario: Scenario, learning_rate: f32, schedule: Schedule) weight_plane.Recipe {
    const classifier: weight_plane.Recipe = .{
        .input_shape = .flat(2),
        .hidden = &point_hidden,
        .classes = 2,
        .epochs = 150,
        .record_interval = points_mod.point_count,
        .learning_rate = learning_rate,
        .schedule = schedule,
    };
    switch (scenario) {
        .spiral => {
            var recipe = classifier;
            recipe.epochs = 400;
            return recipe;
        },
        .circles, .xor => return classifier,
        .digits => return .{
            .input_shape = .flat(digit_size),
            .hidden = &digit_hidden,
            .classes = 10,
            .epochs = 2,
            .record_interval = digits_record_interval,
            .learning_rate = learning_rate,
            .schedule = schedule,
        },
        .bowl, .ravine, .saddle => unreachable,
    }
}

/// How fast descent runs at each speed setting.
const Speed = struct { label: []const u8, frames_per_step: u32, steps_per_frame: u32 };
const speeds = [_]Speed{
    .{ .label = "1x", .frames_per_step = 8, .steps_per_frame = 1 },
    .{ .label = "4x", .frames_per_step = 2, .steps_per_frame = 1 },
    .{ .label = "16x", .frames_per_step = 1, .steps_per_frame = 2 },
};

/// Milliseconds per frame spent on training a network or measuring its
/// loss surface, which keeps the window responsive meanwhile.
const work_budget_ms = 9;

// ---- layout ----

const left_card: Rect = .{ .x = 20, .y = 56, .w = 300, .h = 624 };
const right_card: Rect = .{ .x = 340, .y = 56, .w = 580, .h = 624 };
const left_x = left_card.x + 20;
const right_x = right_card.x + 20;

const rate_y = 196;
const rate_field_rect: Rect = .{ .x = left_x + 130, .y = rate_y, .w = 130, .h = 34 };
/// The schedule: a caption, and the control under it.
const schedule_caption_y = 236;
const schedule_y = 254;
const speed_y = 296;
const buttons_y = 334;
const statistics_y = 378;
const status_y = 418;
const map_size = 206;
const map_rect: Rect = .{ .x = left_x + @divTrunc(260 - map_size, 2), .y = 438, .w = map_size, .h = map_size };
const view_rect: Rect = .{ .x = right_card.x + 10, .y = 104, .w = 560, .h = 530 };
const inset_rect: Rect = .{ .x = view_rect.x + view_rect.w - 152, .y = view_rect.y + 6, .w = 144, .h = 144 };
const new_run_rect: Rect = .{ .x = right_card.x + right_card.w - 140, .y = 66, .w = 120, .h = 30 };

fn modelRect(index: usize) Rect {
    return .{ .x = left_x + @as(i32, @intCast(index)) * 88, .y = 108, .w = 84, .h = 30 };
}

fn networkRect(index: usize) Rect {
    return .{ .x = left_x + @as(i32, @intCast(index)) * 66, .y = 142, .w = 62, .h = 30 };
}

fn speedRect(index: usize) Rect {
    return .{ .x = left_x + 70 + @as(i32, @intCast(index)) * 64, .y = speed_y, .w = 60, .h = 30 };
}

fn buttonRect(index: usize) Rect {
    return .{ .x = left_x + @as(i32, @intCast(index)) * 89, .y = buttons_y, .w = 82, .h = 36 };
}

/// Widget identifiers; kept apart from those of the other tabs.
const Id = enum(u32) { scenario_first = 200, rate = 210, speed_first = 215, start = 220, step, reset, new_run, schedule, schedule_number };

fn id(widget: Id) u32 {
    return @backingInt(widget);
}

const Stage = enum {
    /// The network is being trained.
    training,
    /// Its loss surface is being measured.
    measuring,
    /// The surface is shown, and descent or the replay can run.
    ready,
    /// The surface could not be made; `failure` says why.
    failed,
};

/// Where the training of a network ended, which is the middle of its plane.
const end_landmark = [_]surface_3d.Landmark{.{ .w = .{ 0, 0 }, .label = "end" }};

pub const DescentView = struct {
    allocator: std.mem.Allocator,
    renderer: *c.SDL_Renderer,
    dataset: Dataset,
    seed_prng: std.Random.DefaultPrng,

    scenario: Scenario = .bowl,
    stage: Stage = .failed,
    failure: []const u8 = "",
    /// Valid from the stage `measuring` on.
    descent: Descent = undefined,

    // For the network scenarios.
    training: ?weight_plane.Training = null,
    plane: ?*WeightPlane = null,
    /// The learning rate and schedule the network was last trained with.
    run_rate: f32 = 0,
    run_schedule: Schedule = .constant,
    /// The points the classifiers of points are trained on.
    points: points_mod.Points = undefined,
    /// The images the digit network is trained on, as network inputs.
    digit_inputs: ?[]f32 = null,

    rate_field: ui_mod.TextField = .init(""),
    /// The learning rate as entered: where the schedule starts from.
    learning_rate: f32 = 0.1,
    schedule: schedule_control.ScheduleControl = .init(schedule_defaults),
    /// For descent on a model: the learning rate as the schedule changes
    /// it, with time in steps. (A network's training has its own.)
    rate: schedule_mod.Rate = .init(.constant, 0.1, 0, plateau_window),
    schedule_invalid: bool = false,
    speed: usize = 0,
    running: bool = false,
    frames_since_step: u32 = 0,
    rate_invalid: bool = false,
    /// By how much the arrow on the map is longer than the step it shows.
    arrow_enlarged: f32 = 1.0,

    /// The contour map, one texture pixel per screen pixel.
    map_texture: *c.SDL_Texture,
    map_pixels: []u32,
    map_bands: []u8,
    /// The left button went down on the map and is still held.
    placing: bool = false,

    surface: Surface3d,
    /// The left button went down on the 3D view and is still held.
    rotating: bool = false,
    inset: ModelInset,

    pub fn init(allocator: std.mem.Allocator, renderer: *c.SDL_Renderer, dataset: Dataset, seed: u64) !DescentView {
        const map_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            map_rect.w,
            map_rect.h,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(map_texture);
        const pixel_count: usize = @intCast(map_rect.w * map_rect.h);
        const map_pixels = try allocator.alloc(u32, pixel_count);
        errdefer allocator.free(map_pixels);
        const map_bands = try allocator.alloc(u8, pixel_count);
        errdefer allocator.free(map_bands);

        var surface = try Surface3d.init(allocator, renderer);
        errdefer surface.deinit();
        var inset = try ModelInset.init(renderer);
        errdefer inset.deinit();
        inset.setDigits(dataset.train_images);

        var view: DescentView = .{
            .allocator = allocator,
            .renderer = renderer,
            .dataset = dataset,
            .seed_prng = std.Random.DefaultPrng.init(seed),
            .map_texture = map_texture,
            .map_pixels = map_pixels,
            .map_bands = map_bands,
            .surface = surface,
            .inset = inset,
        };
        view.setScenario(.bowl);
        return view;
    }

    pub fn deinit(self: *DescentView) void {
        self.releaseNetwork();
        if (self.digit_inputs) |inputs| self.allocator.free(inputs);
        self.inset.deinit();
        self.surface.deinit();
        self.allocator.free(self.map_bands);
        self.allocator.free(self.map_pixels);
        c.SDL_DestroyTexture(self.map_texture);
    }

    /// Frees the network of a network scenario, its training and its plane.
    fn releaseNetwork(self: *DescentView) void {
        if (self.training) |*training| training.deinit();
        self.training = null;
        if (self.plane) |plane| {
            plane.deinit();
            self.allocator.destroy(plane);
        }
        self.plane = null;
    }

    /// Switches to another scenario, with its own learning rate and view.
    fn setScenario(self: *DescentView, scenario: Scenario) void {
        self.scenario = scenario;
        self.surface.view = scenario.defaultView();
        self.learning_rate = scenario.defaultRate();
        var buffer: [16]u8 = undefined;
        self.rate_field = .init(std.fmt.bufPrint(&buffer, "{d}", .{self.learning_rate}) catch "0.1");
        if (scenario != .digits) {
            if (self.digit_inputs) |inputs| self.allocator.free(inputs);
            self.digit_inputs = null;
        }
        self.build();
    }

    /// Makes the surface of the current scenario. For a network this
    /// trains a new network with the learning rate and schedule that are
    /// set, so the surface differs every time.
    fn build(self: *DescentView) void {
        self.running = false;
        self.placing = false;
        self.rate_invalid = false;
        self.schedule_invalid = false;
        self.releaseNetwork();
        if (self.scenario.modelKind()) |kind| {
            self.descent = Descent.initModel(kind);
            self.surfaceReady();
        } else {
            self.startTraining() catch |err| self.fail(err);
        }
    }

    /// The surface could not be made.
    fn fail(self: *DescentView, err: anyerror) void {
        self.releaseNetwork();
        self.stage = .failed;
        self.failure = switch (err) {
            error.Diverged => "Training diverged: the learning rate is too large.",
            error.UnusableSettings => "Training needs a learning rate and a schedule it can use.",
            else => "This surface could not be made.",
        };
    }

    fn startTraining(self: *DescentView) !void {
        if (!self.readRate()) return error.UnusableSettings;
        self.run_rate = self.learning_rate;
        self.run_schedule = self.rate.schedule;

        const random = self.seed_prng.random();
        var train: weight_plane.Samples = undefined;
        var shown: weight_plane.Samples = undefined;
        if (self.scenario.pointShape()) |shape| {
            self.points = points_mod.Points.generate(shape, random.int(u64));
            train = weight_plane.pointSamples(&self.points);
            shown = train;
        } else {
            // Typed, because @min with a constant gives a type too small
            // for the multiplications below.
            const available: usize = @min(digits_trained, self.dataset.train_images.count);
            // Whole intervals between recordings.
            const count = available - available % digits_record_interval;
            if (count < digits_shown) return error.NotEnoughImages;
            if (self.digit_inputs == null) {
                const inputs = try self.allocator.alloc(f32, count * digit_size);
                for (0..count) |i| nn.normalize(self.dataset.train_images.get(i), inputs[i * digit_size ..][0..digit_size]);
                self.digit_inputs = inputs;
            }
            const inputs = self.digit_inputs.?;
            train = .{ .inputs = inputs, .labels = self.dataset.train_labels[0..count], .input_size = digit_size };
            shown = .{ .inputs = inputs[0 .. digits_shown * digit_size], .labels = self.dataset.train_labels[0..digits_shown], .input_size = digit_size };
        }
        const recipe = recipeOf(self.scenario, self.run_rate, self.run_schedule);
        self.training = try weight_plane.Training.init(self.allocator, train, shown, recipe, random.int(u64));
        self.stage = .training;
    }

    /// The network is trained: lays the plane through its training.
    fn startMeasuring(self: *DescentView) !void {
        const plane = try self.allocator.create(WeightPlane);
        errdefer self.allocator.destroy(plane);
        plane.* = try self.training.?.intoPlane();
        // The plane has taken over what the training held.
        self.training = null;
        self.plane = plane;

        self.descent = Descent.init(.{ .plane = plane });
        self.stage = .measuring;
    }

    /// The surface is complete: draws its pictures.
    fn surfaceReady(self: *DescentView) void {
        relief.renderContours(
            &self.descent.heights,
            descent_mod.grid,
            self.map_pixels,
            self.map_bands,
            @intCast(map_rect.w),
            @intCast(map_rect.h),
        );
        _ = c.SDL_UpdateTexture(self.map_texture, null, self.map_pixels.ptr, map_rect.w * @sizeOf(u32));
        self.surface.setHeights(&self.descent.heights);
        self.stage = .ready;
        self.restartSchedule();
    }

    /// Reads the learning rate and its schedule from their fields: for the
    /// next steps of descent on a model, or for training a network. Returns
    /// false if either is not usable; what was in use then stays in use.
    fn readRate(self: *DescentView) bool {
        const rate = std.fmt.parseFloat(f32, self.rate_field.slice()) catch 0.0;
        self.rate_invalid = !(rate > 0.0 and rate <= max_learning_rate);
        if (!self.rate_invalid) self.learning_rate = rate;
        const schedule = self.schedule.schedule(null);
        self.schedule_invalid = schedule == null;
        self.rate.follow(schedule orelse self.rate.schedule, self.learning_rate, self.time());
        return !self.rate_invalid and !self.schedule_invalid;
    }

    /// The time the schedule goes by: the number of steps taken. Zero while
    /// there is no surface to take them on.
    fn time(self: *const DescentView) f32 {
        return if (self.stage == .ready) @floatFromInt(self.descent.steps) else 0.0;
    }

    /// Whether what is shown is a model with two weights, on which descent
    /// runs here, and not the recorded training of a network.
    fn onModel(self: *const DescentView) bool {
        return self.scenario.modelKind() != null;
    }

    /// The learning rate of the next step: of descent on a model, or the
    /// one the network was trained with from the recording shown.
    fn currentRate(self: *const DescentView) f32 {
        if (self.onModel()) return self.rate.at(self.time());
        if (self.stage != .ready) return self.run_rate;
        return self.plane.?.run.rates[self.descent.steps];
    }

    /// Takes one step: of descent, with the learning rate the schedule
    /// gives it, or to the next recording of the network's training.
    fn takeStep(self: *DescentView) void {
        self.descent.step(self.currentRate());
        if (self.onModel() and !self.descent.diverged) self.rate.observe(self.descent.now.loss);
    }

    /// Whether a network was trained with other settings than are entered
    /// now, so that they only take effect on a new run.
    fn settingsChanged(self: *DescentView) bool {
        if (self.onModel()) return false;
        const rate = std.fmt.parseFloat(f32, self.rate_field.slice()) catch return false;
        const schedule = self.schedule.schedule(null) orelse return false;
        return rate != self.run_rate or !std.meta.eql(schedule, self.run_schedule);
    }

    /// The schedule starts over: descent is at step 0 again.
    fn restartSchedule(self: *DescentView) void {
        self.rate = .init(self.rate.schedule, self.learning_rate, 0, plateau_window);
    }

    /// Whether a surface is being made.
    pub fn isBusy(self: *const DescentView) bool {
        return self.stage == .training or self.stage == .measuring;
    }

    /// For the program's self-test: makes the surface that takes the most
    /// work, that of the digit networks.
    pub fn startSelfTest(self: *DescentView) void {
        self.setScenario(.digits);
    }

    /// For the self-test: whether it has to wait for the surface to be made
    /// and for descent to take a step on it.
    pub fn selfTestPending(self: *const DescentView) bool {
        return self.isBusy() or (self.canStep() and self.descent.steps == 0);
    }

    /// For the self-test: whether a surface was made and the training of
    /// the network was replayed on it.
    pub fn selfTestPassed(self: *const DescentView) bool {
        return self.stage == .ready and self.descent.steps > 0 and !self.descent.diverged;
    }

    fn canStep(self: *const DescentView) bool {
        return self.stage == .ready and !self.descent.diverged and !self.descent.finished();
    }

    /// Descent on a model takes its steps with the settings as they are
    /// entered, which have to be usable. The training of a network is
    /// already recorded.
    fn settingsAllowStep(self: *DescentView) bool {
        return !self.onModel() or self.readRate();
    }

    pub fn toggleRunning(self: *DescentView, ui: *Ui) void {
        if (self.running) {
            self.running = false;
        } else if (self.canStep() and self.settingsAllowStep()) {
            self.running = true;
            self.frames_since_step = 0;
            ui.focus = null;
        }
    }

    /// Takes exactly one step.
    fn step(self: *DescentView, ui: *Ui) void {
        if (self.running or !self.canStep() or !self.settingsAllowStep()) return;
        ui.focus = null;
        self.takeStep();
    }

    /// Goes back to where the path starts.
    fn restart(self: *DescentView) void {
        self.descent.restart();
        self.restartSchedule();
    }

    /// Starts descent on a model over from the weights `start`.
    fn restartFrom(self: *DescentView, start: [2]f32) void {
        self.descent.restartFrom(start);
        self.restartSchedule();
    }

    /// Called every frame, whether or not the tab is visible.
    pub fn update(self: *DescentView) void {
        const began = c.SDL_GetTicks();
        switch (self.stage) {
            .training => {
                const training = &self.training.?;
                while (!training.done() and c.SDL_GetTicks() - began < work_budget_ms) training.advance(256);
                if (training.done()) self.startMeasuring() catch |err| self.fail(err);
            },
            .measuring => {
                while (!self.descent.ready() and c.SDL_GetTicks() - began < work_budget_ms) self.descent.sampleRows(1);
                if (self.descent.ready()) self.surfaceReady();
            },
            .ready => {
                if (!self.running) return;
                // The learning rate and its schedule can be changed while
                // descent runs on a model.
                if (self.onModel()) _ = self.readRate();

                self.frames_since_step += 1;
                const speed = speeds[self.speed];
                if (self.frames_since_step < speed.frames_per_step) return;
                self.frames_since_step = 0;
                for (0..speed.steps_per_frame) |_| self.takeStep();
                if (!self.canStep()) self.running = false;
            },
            .failed => {},
        }
    }

    pub fn handleEvent(self: *DescentView, event: *const c.SDL_Event) void {
        switch (event.type) {
            c.SDL_MOUSEBUTTONDOWN => if (event.button.button == c.SDL_BUTTON_LEFT) {
                if (new_run_rect.contains(event.button.x, event.button.y)) {
                    // A button; see `drawSurfaceCard`.
                } else if (view_rect.contains(event.button.x, event.button.y)) {
                    self.rotating = true;
                } else if (self.stage == .ready and self.onModel() and map_rect.contains(event.button.x, event.button.y)) {
                    // Descent on a model can start anywhere.
                    self.placing = true;
                    self.restartFrom(self.mapWeights(event.button.x, event.button.y));
                }
            },
            c.SDL_MOUSEMOTION => {
                if (self.rotating) {
                    self.surface.rotate(event.motion.xrel, event.motion.yrel);
                } else if (self.placing and self.stage == .ready) {
                    self.restartFrom(self.mapWeights(event.motion.x, event.motion.y));
                }
            },
            c.SDL_MOUSEBUTTONUP => if (event.button.button == c.SDL_BUTTON_LEFT) {
                self.rotating = false;
                self.placing = false;
            },
            else => {},
        }
    }

    // ---- the map ----

    /// The pixel of the map at the weights `w`.
    fn mapPixel(self: *const DescentView, w: [2]f32) [2]i32 {
        const unit = self.descent.toUnit(w);
        // Far outside the map everything is cut off anyway.
        const u = std.math.clamp(unit[0], -20.0, 20.0);
        const v = std.math.clamp(unit[1], -20.0, 20.0);
        return .{
            map_rect.x + @as(i32, @intFromFloat(@round((u + 1.0) * 0.5 * @as(f32, @floatFromInt(map_rect.w - 1))))),
            map_rect.y + @as(i32, @intFromFloat(@round((1.0 - v) * 0.5 * @as(f32, @floatFromInt(map_rect.h - 1))))),
        };
    }

    /// The weights at a pixel, which is brought inside the map first.
    fn mapWeights(self: *const DescentView, x: i32, y: i32) [2]f32 {
        const px = std.math.clamp(x, map_rect.x, map_rect.x + map_rect.w - 1) - map_rect.x;
        const py = std.math.clamp(y, map_rect.y, map_rect.y + map_rect.h - 1) - map_rect.y;
        return self.descent.fromUnit(.{
            -1.0 + 2.0 * @as(f32, @floatFromInt(px)) / @as(f32, @floatFromInt(map_rect.w - 1)),
            1.0 - 2.0 * @as(f32, @floatFromInt(py)) / @as(f32, @floatFromInt(map_rect.h - 1)),
        });
    }

    /// Where the next step leads, or null if it is too short to show.
    fn nextStep(self: *const DescentView) ?[2]f32 {
        const next_weights = self.descent.next(self.currentRate()) orelse return null;
        const now = self.descent.toUnit(self.descent.w);
        const next = self.descent.toUnit(next_weights);
        const visible = @abs(next[0] - now[0]) + @abs(next[1] - now[1]) > 1e-5;
        return if (visible) next_weights else null;
    }

    /// The places to mark with a name.
    fn landmarks(self: *const DescentView) []const surface_3d.Landmark {
        return if (self.onModel()) &.{} else &end_landmark;
    }

    fn drawMap(self: *DescentView, ui: *Ui) void {
        const descent = &self.descent;
        ui.strokeRect(map_rect.inset(-1), theme.border);
        var clip: c.SDL_Rect = .{ .x = map_rect.x, .y = map_rect.y, .w = map_rect.w, .h = map_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.map_texture, null, &clip);
        _ = c.SDL_RenderSetClipRect(self.renderer, &clip);
        defer _ = c.SDL_RenderSetClipRect(self.renderer, null);

        for (self.landmarks()) |landmark| {
            const place = self.mapPixel(landmark.w);
            // The name goes where the map has room for it.
            const fits = place[0] + ui.landmarkNameWidth(landmark.label) < map_rect.x + map_rect.w;
            ui.landmark(place[0], place[1], landmark.label, if (fits) .right else .left);
        }

        for ([_]bool{ false, true }) |top| {
            var previous = self.mapPixel(descent.path[0]);
            for (descent.path[1..descent.path_len]) |w| {
                const pixel = self.mapPixel(w);
                if (top) {
                    ui.lineTop(previous[0], previous[1], pixel[0], pixel[1], theme.text);
                } else {
                    ui.lineUnderside(previous[0], previous[1], pixel[0], pixel[1]);
                }
                previous = pixel;
            }
        }

        const origin = self.mapPixel(descent.path[0]);
        ui.fillRect(.{ .x = origin[0] - 5, .y = origin[1] - 5, .w = 11, .h = 11 }, theme.background);
        ui.strokeRect(.{ .x = origin[0] - 5, .y = origin[1] - 5, .w = 11, .h = 11 }, theme.text);

        const now = self.mapPixel(descent.w);
        self.arrow_enlarged = 1.0;
        if (self.nextStep()) |next_weights| {
            const next_unit = descent.toUnit(next_weights);
            const now_unit = descent.toUnit(descent.w);
            const scale = 0.5 * @as(f32, @floatFromInt(map_rect.w - 1));
            self.arrow_enlarged = ui.arrow(now, (next_unit[0] - now_unit[0]) * scale, -(next_unit[1] - now_unit[1]) * scale, theme.step);
        }
        ui.fillRect(.{ .x = now[0] - 6, .y = now[1] - 6, .w = 13, .h = 13 }, theme.background);
        ui.fillRect(.{ .x = now[0] - 4, .y = now[1] - 4, .w = 9, .h = 9 }, theme.text);
    }

    // ---- drawing ----

    pub fn draw(self: *DescentView, ui: *Ui) void {
        // A drag ends when the button is released, wherever that happens.
        if (!ui.mouse_down) {
            self.rotating = false;
            self.placing = false;
        }
        self.drawSettingsCard(ui);
        self.drawSurfaceCard(ui);
    }

    /// One line saying what model the surface belongs to.
    fn describe(self: *const DescentView, buffer: []u8) []const u8 {
        if (self.scenario.modelKind()) |kind| return kind.formula();
        const plane = self.plane orelse return "A network, trained here";
        var architecture: [64]u8 = undefined;
        return std.fmt.bufPrint(buffer, "Network {s}: {d} weights", .{ plane.net.describe(&architecture), plane.net.parameterCount() }) catch "";
    }

    fn drawSettingsCard(self: *DescentView, ui: *Ui) void {
        var buffer: [96]u8 = undefined;
        const ready = self.stage == .ready;

        ui.panel(left_card, theme.panel, theme.border);
        ui.headingWithHelp(left_x, 70, "Gradient descent", &help.descent);

        var chosen: ?Scenario = null;
        for (model_scenarios, 0..) |scenario, i| {
            const widget = id(.scenario_first) + @as(u32, @backingInt(scenario));
            if (ui.toggle(widget, modelRect(i), scenario.label(), self.scenario == scenario, true)) chosen = scenario;
        }
        for (network_scenarios, 0..) |scenario, i| {
            const widget = id(.scenario_first) + @as(u32, @backingInt(scenario));
            if (ui.toggle(widget, networkRect(i), scenario.label(), self.scenario == scenario, true)) chosen = scenario;
        }
        if (chosen) |scenario| {
            if (scenario != self.scenario) self.setScenario(scenario);
        }
        ui.text(left_x, 180, self.describe(&buffer), .small, theme.text_dim);

        ui.text(left_x, rate_y + 8, "Learning rate", .body, theme.text);
        ui.textField(id(.rate), rate_field_rect, &self.rate_field, .decimal, true);

        ui.labelWithHelp(left_x, schedule_caption_y, "Rate schedule", .small, theme.text_dim, &help.schedule);
        // The learning rate now: shows the schedule at work.
        const rate_now = self.currentRate();
        const rate_text = std.fmt.bufPrint(&buffer, "now {d:.[1]}", .{ rate_now, schedule_mod.significantDecimals(rate_now) }) catch "";
        ui.textRight(left_x + 260, schedule_caption_y, rate_text, .small, theme.text_dim);
        self.schedule.draw(ui, id(.schedule), id(.schedule_number), left_x, schedule_y, true);

        ui.text(left_x, speed_y + 6, "Speed", .body, theme.text);
        for (speeds, 0..) |speed, i| {
            const widget = id(.speed_first) + @as(u32, @intCast(i));
            if (ui.toggle(widget, speedRect(i), speed.label, self.speed == i, true)) self.speed = i;
        }

        const start_label = if (self.running) "Pause" else if (ready and self.descent.steps > 0) "Continue" else "Start";
        if (ui.button(id(.start), buttonRect(0), start_label, .primary, self.canStep())) self.toggleRunning(ui);
        // One step per click.
        if (ui.button(id(.step), buttonRect(1), "Step", .secondary, !self.running and self.canStep())) self.step(ui);
        if (ui.button(id(.reset), buttonRect(2), "Reset", .secondary, ready)) {
            self.running = false;
            self.restart();
        }

        if (!ready) {
            ui.panel(map_rect.inset(-1), theme.field, theme.border);
            self.drawStatus(ui);
            return;
        }
        const descent = &self.descent;

        // The weights of a two-weight model are worth reading. A place on a
        // plane through a network's weight space is not: there the accuracy
        // of the network is shown, and the loss on the plane under it, which
        // is not quite the loss of the network.
        const is_model = descent.surface == .model;
        const Column = struct { label: []const u8, x: i32 };
        const columns = if (is_model) [_]Column{
            .{ .label = "Step", .x = left_x },
            .{ .label = "Loss", .x = left_x + 62 },
            .{ .label = "w1", .x = left_x + 142 },
            .{ .label = "w2", .x = left_x + 204 },
        } else [_]Column{
            .{ .label = "Epoch", .x = left_x },
            .{ .label = "Loss", .x = left_x + 50 },
            .{ .label = "Accuracy", .x = left_x + 116 },
            .{ .label = "On plane", .x = left_x + 196 },
        };
        const values_y = statistics_y + 18;
        for (columns) |column| ui.text(column.x, statistics_y, column.label, .small, theme.text_dim);
        const progress = switch (descent.surface) {
            .model => std.fmt.bufPrint(&buffer, "{d}", .{descent.steps}) catch "",
            .plane => |plane| epochs: {
                const epoch = plane.run.epochAt(descent.steps);
                const decimals: usize = if (plane.run.recordsWholeEpochs()) 0 else 2;
                break :epochs std.fmt.bufPrint(&buffer, "{d:.[1]}", .{ epoch, decimals }) catch "";
            },
        };
        ui.text(columns[0].x, values_y, progress, .body, theme.text);
        if (descent.diverged) {
            for (columns[1..]) |column| ui.text(column.x, values_y, "-", .body, theme.text);
        } else {
            const now = descent.now;
            ui.text(columns[1].x, values_y, lossText(&buffer, now.loss), .body, theme.text);
            if (is_model) {
                ui.text(columns[2].x, values_y, std.fmt.bufPrint(&buffer, "{d:.2}", .{descent.w[0]}) catch "", .body, theme.text);
                ui.text(columns[3].x, values_y, std.fmt.bufPrint(&buffer, "{d:.2}", .{descent.w[1]}) catch "", .body, theme.text);
            } else {
                ui.text(columns[2].x, values_y, std.fmt.bufPrint(&buffer, "{d:.1}%", .{100.0 * now.accuracy.?}) catch "", .body, theme.text);
                ui.text(columns[3].x, values_y, lossText(&buffer, now.plane_loss.?), .body, theme.text);
            }
        }

        self.drawMap(ui);
        self.drawStatus(ui);

        // What the markers are.
        ui.strokeRect(.{ .x = left_x, .y = 658, .w = 9, .h = 9 }, theme.text);
        ui.text(left_x + 16, 654, "start", .small, theme.text_dim);
        ui.fillRect(.{ .x = left_x + 66, .y = 658, .w = 9, .h = 9 }, theme.text);
        ui.text(left_x + 82, 654, "now", .small, theme.text_dim);
        ui.fillRect(.{ .x = left_x + 128, .y = 661, .w = 16, .h = 3 }, theme.step);
        ui.text(left_x + 150, 654, "next step", .small, theme.text_dim);
    }

    /// One line of status above the map, the most important first.
    fn drawStatus(self: *DescentView, ui: *Ui) void {
        var buffer: [96]u8 = undefined;
        if (self.rate_invalid) {
            const message = std.fmt.bufPrint(&buffer, "Learning rate: above 0, at most {d}.", .{max_learning_rate}) catch "";
            ui.text(left_x, status_y, message, .small, theme.warning);
        } else if (self.schedule_invalid) {
            ui.text(left_x, status_y, self.schedule.requirement(), .small, theme.warning);
        } else if (self.stage != .ready) {
            // Nothing to say about a path that is not there.
        } else if (self.descent.diverged) {
            ui.text(left_x, status_y, "Diverged: the learning rate is too large.", .small, theme.danger_hover);
        } else if (self.settingsChanged()) {
            ui.text(left_x, status_y, "New run trains with these settings.", .small, theme.text_dim);
        } else if (self.descent.finished()) {
            ui.text(left_x, status_y, "Training ended here.", .small, theme.text_dim);
        } else if (self.nextStep() == null) {
            ui.text(left_x, status_y, "The step is too short to show.", .small, theme.text_dim);
        } else if (self.arrow_enlarged >= 1.5) {
            const message = std.fmt.bufPrint(&buffer, "Arrow enlarged {d:.0} times, to be visible", .{self.arrow_enlarged}) catch "";
            ui.text(left_x, status_y, message, .small, theme.text_dim);
        } else if (self.arrow_enlarged < 0.95) {
            ui.text(left_x, status_y, "Arrow shortened, to fit", .small, theme.text_dim);
        }
    }

    /// Writes a loss with as many decimals as there is room for.
    fn lossText(buffer: []u8, loss: f32) []const u8 {
        const decimals: usize = if (loss < 10) 4 else if (loss < 100) 3 else 1;
        return std.fmt.bufPrint(buffer, "{d:.[1]}", .{ loss, decimals }) catch "";
    }

    /// Writes `value` with three decimals and a true minus sign, as in the
    /// equations of the help text.
    fn signedNumber(buffer: []u8, value: f32) []const u8 {
        return std.fmt.bufPrint(buffer, "{s}{d:.3}", .{ if (value < 0) "−" else "", @abs(value) }) catch "";
    }

    /// Shows the gradient at the current weights in the corner of the
    /// surface, and it changes with every step. For a model: its two
    /// components, its size, and the length of the step that the learning
    /// rate makes of it. For a network, whose gradient has a number for
    /// every weight: its size.
    fn drawGradient(self: *DescentView, ui: *Ui) void {
        const now = self.descent.now;
        var first: [48]u8 = undefined;
        var second: [48]u8 = undefined;
        var line_buffers: [2][160]u8 = undefined;
        var lines: [2][]const u8 = undefined;
        var line_count: usize = 2;
        switch (self.descent.surface) {
            .model => {
                lines[0] = std.fmt.bufPrint(&line_buffers[0], "\\nabla L = ({s}, {s})", .{
                    signedNumber(&first, now.gradient[0]),
                    signedNumber(&second, now.gradient[1]),
                }) catch "";
                lines[1] = std.fmt.bufPrint(&line_buffers[1], "|\\nabla L| = {d:.3}      step η |\\nabla L| = {d:.4}", .{
                    now.gradient_size,
                    self.currentRate() * now.gradient_size,
                }) catch "";
            },
            .plane => |plane| {
                lines[0] = std.fmt.bufPrint(&line_buffers[0], "|\\nabla L| = {d:.3}      over all {d} weights", .{
                    now.gradient_size,
                    plane.net.parameterCount(),
                }) catch "";
                line_count = 1;
            },
        }

        const line_height = ui.textHeight(.body) + 4;
        var width: i32 = 0;
        for (lines[0..line_count]) |line| width = @max(width, rich_text.math(ui, line, .text, 0, 0, null).w);
        const frame: Rect = .{
            .x = view_rect.x + 6,
            .y = view_rect.y + 6,
            .w = width + 20,
            .h = @as(i32, @intCast(line_count)) * line_height + 12,
        };
        ui.panel(frame, theme.field, theme.border);
        for (lines[0..line_count], 0..) |line, i| {
            const baseline = frame.y + 6 + @as(i32, @intCast(i)) * line_height + ui.fontAscent(.body);
            _ = rich_text.math(ui, line, .text, frame.x + 10, baseline, theme.text);
        }
    }

    /// What is shown in place of the surface while it is being made.
    fn drawProgress(ui: *Ui, what: []const u8, fraction: f32) void {
        const center_y = view_rect.y + @divTrunc(view_rect.h, 2);
        ui.textCentered(.{ .x = view_rect.x, .y = center_y - 40, .w = view_rect.w, .h = 24 }, what, .body, theme.text_dim);
        ui.progressBar(.{ .x = view_rect.x + 160, .y = center_y, .w = view_rect.w - 320, .h = 8 }, fraction, theme.accent);
    }

    fn drawSurfaceCard(self: *DescentView, ui: *Ui) void {
        var buffer: [64]u8 = undefined;
        ui.panel(right_card, theme.panel, theme.border);
        ui.text(right_x, 70, "Loss surface", .heading, theme.text);
        // A network comes out differently every time it is trained, and so
        // does its surface.
        if (!self.onModel()) {
            if (ui.button(id(.new_run), new_run_rect, "New run", .secondary, !self.isBusy())) self.build();
        }

        switch (self.stage) {
            .training => drawProgress(ui, "Training the network", self.training.?.progress()),
            .measuring => drawProgress(ui, "Measuring the loss surface", @as(f32, @floatFromInt(self.descent.rows_sampled)) / descent_mod.grid),
            .failed => ui.textCentered(view_rect, self.failure, .body, theme.warning),
            .ready => {},
        }
        if (self.stage != .ready) return;
        const descent = &self.descent;

        // How much of the truth the picture of a network's training holds.
        if (self.plane) |plane| {
            const note = std.fmt.bufPrint(&buffer, "a slice holding {d:.0}% of the route", .{100.0 * plane.held}) catch "";
            const heading_width = ui.textWidth("Loss surface", .heading);
            ui.text(right_x + heading_width + 14, 70 + ui.textHeight(.heading) - ui.textHeight(.small) - 2, note, .small, theme.text_dim);
        }

        self.surface.draw(ui, view_rect, .{
            .descent = descent,
            .next = self.nextStep(),
            .axes = if (descent.surface == .model) .{ "w1", "w2" } else null,
            .landmarks = self.landmarks(),
        });

        // The model that the ball stands for.
        const content: model_inset.Content = switch (descent.surface) {
            .model => |*model| .{ .model = .{ .model = model, .w = descent.w } },
            .plane => |plane| if (self.scenario == .digits)
                .{ .digits = .{ .plane = plane, .recording = descent.steps } }
            else
                .{ .points = .{ .plane = plane, .recording = descent.steps, .points = &self.points } },
        };
        if (!descent.diverged) {
            self.drawGradient(ui);
            // The caption is in a frame of its own, under the picture.
            const caption_rect: Rect = .{ .x = inset_rect.x, .y = inset_rect.y + inset_rect.h + 1, .w = inset_rect.w, .h = 20 };
            ui.panel(caption_rect.inset(-1), theme.field, theme.border);
            ui.textCentered(caption_rect, content.caption(), .small, theme.text_dim);
            self.inset.draw(ui, inset_rect, content);
        }

        // Height scale: the colors of the surface, from lowest to highest loss.
        const ramp: Rect = .{ .x = right_x + 76, .y = 652, .w = 200, .h = 12 };
        const band_width = @divTrunc(ramp.w, relief.bands);
        for (0..relief.bands) |band| {
            const t = (@as(f32, @floatFromInt(band)) + 0.5) / relief.bands;
            ui.fillRect(.{ .x = ramp.x + @as(i32, @intCast(band)) * band_width, .y = ramp.y, .w = band_width, .h = ramp.h }, relief.color(t));
        }
        ui.text(right_x, 650, std.fmt.bufPrint(&buffer, "loss {d:.3}", .{descent.loss_min}) catch "", .small, theme.text_dim);
        ui.text(ramp.x + ramp.w + 8, 650, std.fmt.bufPrint(&buffer, "{d:.1}", .{descent.loss_max}) catch "", .small, theme.text_dim);
        if (!self.surface.rotated) ui.textRight(right_card.x + right_card.w - 20, 650, "Drag to rotate", .small, theme.text_dim);
    }
};
