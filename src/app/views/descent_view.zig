//! The "Descent" tab: gradient descent on a model with two weights, shown on
//! its loss surface, from above as a contour map and in three dimensions.
const std = @import("std");
const c = @import("sdl");
const descent_mod = @import("../descent.zig");
const Descent = descent_mod.Descent;
const help = @import("../help.zig");
const relief = @import("../relief.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const Color = ui_mod.Color;
const theme = ui_mod.theme;

const max_learning_rate = 5.0;

/// How fast descent runs at each speed setting.
const Speed = struct { label: []const u8, frames_per_step: u32, steps_per_frame: u32 };
const speeds = [_]Speed{
    .{ .label = "1x", .frames_per_step = 8, .steps_per_frame = 1 },
    .{ .label = "4x", .frames_per_step = 2, .steps_per_frame = 1 },
    .{ .label = "16x", .frames_per_step = 1, .steps_per_frame = 2 },
};

// ---- layout ----

const left_card: Rect = .{ .x = 20, .y = 56, .w = 300, .h = 624 };
const right_card: Rect = .{ .x = 340, .y = 56, .w = 580, .h = 624 };
const left_x = left_card.x + 20;
const right_x = right_card.x + 20;

const rate_field_rect: Rect = .{ .x = left_x + 130, .y = 174, .w = 130, .h = 34 };
const map_rect: Rect = .{ .x = left_x, .y = 384, .w = 260, .h = 260 };
const view_rect: Rect = .{ .x = right_card.x + 10, .y = 104, .w = 560, .h = 530 };

fn kindRect(index: usize) Rect {
    return .{ .x = left_x + @as(i32, @intCast(index)) * 88, .y = 112, .w = 84, .h = 30 };
}

fn speedRect(index: usize) Rect {
    return .{ .x = left_x + 70 + @as(i32, @intCast(index)) * 64, .y = 216, .w = 60, .h = 30 };
}

fn buttonRect(index: usize) Rect {
    return .{ .x = left_x + @as(i32, @intCast(index)) * 89, .y = 260, .w = 82, .h = 38 };
}

/// Widget identifiers; kept apart from those of the other tabs.
const Id = enum(u32) { kind_first = 200, rate = 210, speed_first = 215, start = 220, step, reset };

fn id(widget: Id) u32 {
    return @backingInt(widget);
}

// ---- the three-dimensional view ----

const n = descent_mod.grid;
const cells = n - 1;
/// Screen pixels per unit of the surface's footprint, which runs from -1 to 1.
const view_scale = 172.0;
/// The height of the surface relative to its footprint.
const z_scale = 0.9;
const min_pitch = 0.2;
const max_pitch = 1.35;
/// The side, in pixels, of the picture of the surface that is laid over it.
const surface_texture_size = 384;

/// The direction each surface is first seen from: one from which the way
/// down to its minimum is in view.
const View = struct { yaw: f32, pitch: f32 };

fn defaultView(kind: descent_mod.Kind) View {
    return switch (kind) {
        // From high enough to see over the rim.
        .bowl => .{ .yaw = 0.6, .pitch = 0.85 },
        // Along the valley.
        .ravine => .{ .yaw = -0.95, .pitch = 0.62 },
        // Into the valley that descent reaches from the default start.
        .saddle => .{ .yaw = 0.6 + std.math.pi, .pitch = 0.62 },
    };
}

/// A parallel projection of the surface, turned by `yaw` about the vertical
/// axis and seen from `pitch` above the horizon.
const Camera = struct {
    cos_yaw: f32,
    sin_yaw: f32,
    cos_pitch: f32,
    sin_pitch: f32,

    fn init(yaw: f32, pitch: f32) Camera {
        return .{ .cos_yaw = @cos(yaw), .sin_yaw = @sin(yaw), .cos_pitch = @cos(pitch), .sin_pitch = @sin(pitch) };
    }

    /// Distance from the viewer, up to a constant.
    fn depth(self: Camera, u: f32, v: f32) f32 {
        return u * self.sin_yaw + v * self.cos_yaw;
    }

    /// The pixel of the point at (u, v), each from -1 to 1, and height `h`
    /// from 0 to 1.
    fn project(self: Camera, u: f32, v: f32, h: f32) c.SDL_FPoint {
        const x = u * self.cos_yaw - v * self.sin_yaw;
        const center_x: f32 = @floatFromInt(view_rect.x + @divTrunc(view_rect.w, 2));
        const center_y: f32 = @floatFromInt(view_rect.y + @divTrunc(view_rect.h, 2));
        return .{
            .x = center_x + view_scale * x,
            .y = center_y - view_scale * (self.depth(u, v) * self.sin_pitch + (h - 0.5) * z_scale * self.cos_pitch),
        };
    }

    // The surface is drawn cell by cell from the farthest to the nearest, so
    // that nearer parts cover farther ones. These give the place of a row or
    // column of cells in that order.

    fn rowRank(self: Camera, row: usize) usize {
        return if (self.cos_yaw > 0) row else cells - 1 - row;
    }

    fn columnRank(self: Camera, column: usize) usize {
        return if (self.sin_yaw > 0) cells - 1 - column else column;
    }
};

/// The path is drawn in short pieces, each with the cell of the surface it
/// lies on, so that the surface can hide the parts of the path behind it.
const max_pieces = 8192;
const no_piece = std.math.maxInt(u16);
/// The longest piece, relative to the footprint: half a cell.
const piece_length = 1.0 / @as(f32, cells);

fn sdlColor(color: Color) c.SDL_Color {
    return .{ .r = color.r, .g = color.g, .b = color.b, .a = 255 };
}

fn pointOf(p: c.SDL_FPoint) [2]i32 {
    return .{ @intFromFloat(@round(p.x)), @intFromFloat(@round(p.y)) };
}

pub const DescentView = struct {
    allocator: std.mem.Allocator,
    renderer: *c.SDL_Renderer,

    descent: Descent,
    /// Where descent starts from when reset.
    start: [2]f32,
    rate_field: ui_mod.TextField,
    learning_rate: f32,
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

    yaw: f32 = 0,
    pitch: f32 = 0,
    /// The left button went down on the 3D view and is still held.
    rotating: bool = false,
    rotated: bool = false,
    /// The contour map again, larger and with stronger shading, to lay over
    /// the surface.
    surface_texture: *c.SDL_Texture,
    surface_pixels: []u32,
    surface_bands: []u8,
    vertex_positions: [n * n]c.SDL_FPoint = undefined,

    pieces: []Piece,
    piece_count: usize = 0,
    /// The first piece on each cell; the rest follow through `Piece.next`.
    cell_pieces: [cells * cells]u16 = undefined,
    /// The first piece that lies outside the surface.
    outside_pieces: u16 = no_piece,

    const Piece = struct { from: c.SDL_FPoint, to: c.SDL_FPoint, next: u16 };

    pub fn init(allocator: std.mem.Allocator, renderer: *c.SDL_Renderer) !DescentView {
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

        const surface_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            surface_texture_size,
            surface_texture_size,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(surface_texture);
        _ = c.SDL_SetTextureScaleMode(surface_texture, c.SDL_ScaleModeLinear);
        const surface_pixels = try allocator.alloc(u32, surface_texture_size * surface_texture_size);
        errdefer allocator.free(surface_pixels);
        const surface_bands = try allocator.alloc(u8, surface_texture_size * surface_texture_size);
        errdefer allocator.free(surface_bands);

        const pieces = try allocator.alloc(Piece, max_pieces);
        errdefer allocator.free(pieces);

        var view: DescentView = .{
            .allocator = allocator,
            .renderer = renderer,
            .descent = undefined,
            .start = undefined,
            .rate_field = undefined,
            .learning_rate = undefined,
            .map_texture = map_texture,
            .map_pixels = map_pixels,
            .map_bands = map_bands,
            .surface_texture = surface_texture,
            .surface_pixels = surface_pixels,
            .surface_bands = surface_bands,
            .pieces = pieces,
        };
        view.setKind(.bowl);
        return view;
    }

    pub fn deinit(self: *DescentView) void {
        self.allocator.free(self.pieces);
        self.allocator.free(self.surface_bands);
        self.allocator.free(self.surface_pixels);
        c.SDL_DestroyTexture(self.surface_texture);
        self.allocator.free(self.map_bands);
        self.allocator.free(self.map_pixels);
        c.SDL_DestroyTexture(self.map_texture);
    }

    /// Switches to another problem, with its own surface, start and
    /// learning rate.
    fn setKind(self: *DescentView, kind: descent_mod.Kind) void {
        self.descent = Descent.init(kind);
        self.start = self.descent.problem.start;
        self.running = false;
        self.rate_invalid = false;
        const view = defaultView(kind);
        self.yaw = view.yaw;
        self.pitch = view.pitch;
        self.learning_rate = self.descent.problem.default_rate;
        var buffer: [16]u8 = undefined;
        self.rate_field = .init(std.fmt.bufPrint(&buffer, "{d}", .{self.learning_rate}) catch "0.1");

        relief.renderContours(
            &self.descent.heights,
            n,
            self.map_pixels,
            self.map_bands,
            @intCast(map_rect.w),
            @intCast(map_rect.h),
        );
        _ = c.SDL_UpdateTexture(self.map_texture, null, self.map_pixels.ptr, map_rect.w * @sizeOf(u32));

        relief.renderContours(
            &self.descent.heights,
            n,
            self.surface_pixels,
            self.surface_bands,
            surface_texture_size,
            surface_texture_size,
        );
        // Stronger shading than on the map brings out the shape of the
        // surface in three dimensions.
        relief.illuminate(&self.descent.heights, n, z_scale / 2.0, self.surface_pixels, surface_texture_size, surface_texture_size);
        _ = c.SDL_UpdateTexture(self.surface_texture, null, self.surface_pixels.ptr, surface_texture_size * @sizeOf(u32));
    }

    /// Reads the learning rate from its field. Returns false if it is not
    /// usable.
    fn readRate(self: *DescentView) bool {
        const rate = std.fmt.parseFloat(f32, self.rate_field.slice()) catch 0.0;
        self.rate_invalid = !(rate > 0.0 and rate <= max_learning_rate);
        if (!self.rate_invalid) self.learning_rate = rate;
        return !self.rate_invalid;
    }

    pub fn toggleRunning(self: *DescentView, ui: *Ui) void {
        if (self.running) {
            self.running = false;
        } else if (!self.descent.diverged and self.readRate()) {
            self.running = true;
            self.frames_since_step = 0;
            ui.focus = null;
        }
    }

    /// Takes exactly one step of gradient descent.
    fn step(self: *DescentView, ui: *Ui) void {
        if (self.running or !self.readRate()) return;
        ui.focus = null;
        self.descent.step(self.learning_rate);
    }

    fn restart(self: *DescentView, start: [2]f32) void {
        self.start = start;
        self.descent.restart(start);
    }

    /// Called every frame, whether or not the tab is visible.
    pub fn update(self: *DescentView) void {
        if (!self.running) return;
        // The learning rate can be changed while descent runs.
        _ = self.readRate();

        self.frames_since_step += 1;
        const speed = speeds[self.speed];
        if (self.frames_since_step < speed.frames_per_step) return;
        self.frames_since_step = 0;
        for (0..speed.steps_per_frame) |_| self.descent.step(self.learning_rate);
        if (self.descent.diverged) self.running = false;
    }

    pub fn handleEvent(self: *DescentView, event: *const c.SDL_Event) void {
        switch (event.type) {
            c.SDL_MOUSEBUTTONDOWN => if (event.button.button == c.SDL_BUTTON_LEFT) {
                if (view_rect.contains(event.button.x, event.button.y)) {
                    self.rotating = true;
                } else if (map_rect.contains(event.button.x, event.button.y)) {
                    self.placing = true;
                    self.restart(mapWeights(&self.descent, event.button.x, event.button.y));
                }
            },
            c.SDL_MOUSEMOTION => {
                if (self.rotating) {
                    self.yaw += @as(f32, @floatFromInt(event.motion.xrel)) * 0.01;
                    self.pitch = std.math.clamp(self.pitch + @as(f32, @floatFromInt(event.motion.yrel)) * 0.006, min_pitch, max_pitch);
                    self.rotated = true;
                } else if (self.placing) {
                    self.restart(mapWeights(&self.descent, event.motion.x, event.motion.y));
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
    fn mapPixel(descent: *const Descent, w: [2]f32) [2]i32 {
        const unit = descent.problem.toUnit(w);
        // Far outside the map everything is cut off anyway.
        const u = std.math.clamp(unit[0], -20.0, 20.0);
        const v = std.math.clamp(unit[1], -20.0, 20.0);
        return .{
            map_rect.x + @as(i32, @intFromFloat(@round((u + 1.0) * 0.5 * @as(f32, @floatFromInt(map_rect.w - 1))))),
            map_rect.y + @as(i32, @intFromFloat(@round((1.0 - v) * 0.5 * @as(f32, @floatFromInt(map_rect.h - 1))))),
        };
    }

    /// The weights at a pixel, which is brought inside the map first.
    fn mapWeights(descent: *const Descent, x: i32, y: i32) [2]f32 {
        const px = std.math.clamp(x, map_rect.x, map_rect.x + map_rect.w - 1) - map_rect.x;
        const py = std.math.clamp(y, map_rect.y, map_rect.y + map_rect.h - 1) - map_rect.y;
        return descent.problem.fromUnit(.{
            -1.0 + 2.0 * @as(f32, @floatFromInt(px)) / @as(f32, @floatFromInt(map_rect.w - 1)),
            1.0 - 2.0 * @as(f32, @floatFromInt(py)) / @as(f32, @floatFromInt(map_rect.h - 1)),
        });
    }

    /// Whether the next step is long enough to be worth showing.
    fn stepVisible(self: *const DescentView) bool {
        if (self.descent.diverged) return false;
        const now = self.descent.problem.toUnit(self.descent.w);
        const next = self.descent.problem.toUnit(self.descent.nextWeights(self.learning_rate));
        return @abs(next[0] - now[0]) + @abs(next[1] - now[1]) > 1e-5;
    }

    fn drawMap(self: *DescentView, ui: *Ui) void {
        const descent = &self.descent;
        ui.strokeRect(map_rect.inset(-1), theme.border);
        var clip: c.SDL_Rect = .{ .x = map_rect.x, .y = map_rect.y, .w = map_rect.w, .h = map_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.map_texture, null, &clip);
        _ = c.SDL_RenderSetClipRect(self.renderer, &clip);
        defer _ = c.SDL_RenderSetClipRect(self.renderer, null);

        for ([_]bool{ false, true }) |top| {
            var previous = mapPixel(descent, descent.path[0]);
            for (descent.path[1..descent.path_len]) |w| {
                const pixel = mapPixel(descent, w);
                if (top) {
                    ui.lineTop(previous[0], previous[1], pixel[0], pixel[1], theme.text);
                } else {
                    ui.lineUnderside(previous[0], previous[1], pixel[0], pixel[1]);
                }
                previous = pixel;
            }
        }

        const origin = mapPixel(descent, descent.path[0]);
        ui.fillRect(.{ .x = origin[0] - 5, .y = origin[1] - 5, .w = 11, .h = 11 }, theme.background);
        ui.strokeRect(.{ .x = origin[0] - 5, .y = origin[1] - 5, .w = 11, .h = 11 }, theme.text);

        const now = mapPixel(descent, descent.w);
        self.arrow_enlarged = 1.0;
        if (self.stepVisible()) {
            const next_unit = descent.problem.toUnit(descent.nextWeights(self.learning_rate));
            const now_unit = descent.problem.toUnit(descent.w);
            const scale = 0.5 * @as(f32, @floatFromInt(map_rect.w - 1));
            self.arrow_enlarged = ui.arrow(now, (next_unit[0] - now_unit[0]) * scale, -(next_unit[1] - now_unit[1]) * scale, theme.step);
        }
        ui.fillRect(.{ .x = now[0] - 6, .y = now[1] - 6, .w = 13, .h = 13 }, theme.background);
        ui.fillRect(.{ .x = now[0] - 4, .y = now[1] - 4, .w = 9, .h = 9 }, theme.text);
    }

    // ---- the surface in three dimensions ----

    /// The point of the surface above the weights `w`.
    fn surfacePoint(self: *const DescentView, camera: Camera, w: [2]f32) c.SDL_FPoint {
        const unit = self.descent.problem.toUnit(w);
        const u = std.math.clamp(unit[0], -20.0, 20.0);
        const v = std.math.clamp(unit[1], -20.0, 20.0);
        return camera.project(u, v, self.descent.heightAt(w));
    }

    fn cellOf(coordinate: f32) usize {
        const position = (coordinate + 1.0) * 0.5 * @as(f32, cells);
        return @intFromFloat(std.math.clamp(position, 0.0, @as(f32, cells - 1)));
    }

    /// Cuts the path into pieces that follow the surface, and notes for each
    /// the cell it is to be drawn with.
    fn placePath(self: *DescentView, camera: Camera) void {
        const descent = &self.descent;
        @memset(&self.cell_pieces, no_piece);
        self.outside_pieces = no_piece;
        self.piece_count = 0;

        for (1..descent.path_len) |i| {
            const a = descent.problem.toUnit(descent.path[i - 1]);
            const b = descent.problem.toUnit(descent.path[i]);
            const length = @sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]));
            if (!std.math.isFinite(length)) continue;
            var count: usize = @intFromFloat(std.math.clamp(@ceil(length / piece_length), 1.0, 64.0));
            // Keep room for one piece of each remaining step.
            const spare = max_pieces - self.piece_count;
            const needed = descent.path_len - i;
            if (spare < needed) break;
            count = @min(count, spare - needed + 1);

            var from_unit = a;
            var from = self.surfacePoint(camera, descent.path[i - 1]);
            for (1..count + 1) |k| {
                const t = @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(count));
                const to_unit = [2]f32{ a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t };
                const to = self.surfacePoint(camera, descent.problem.fromUnit(to_unit));

                const index: u16 = @intCast(self.piece_count);
                self.piece_count += 1;
                const middle = [2]f32{ (from_unit[0] + to_unit[0]) * 0.5, (from_unit[1] + to_unit[1]) * 0.5 };
                const head = if (@abs(middle[0]) > 1.0 or @abs(middle[1]) > 1.0)
                    &self.outside_pieces
                else head: {
                    // The piece goes with whichever cell it touches is drawn last.
                    const row_a = cellOf(-from_unit[1]);
                    const row_b = cellOf(-to_unit[1]);
                    const column_a = cellOf(from_unit[0]);
                    const column_b = cellOf(to_unit[0]);
                    const row = if (camera.rowRank(row_a) > camera.rowRank(row_b)) row_a else row_b;
                    const column = if (camera.columnRank(column_a) > camera.columnRank(column_b)) column_a else column_b;
                    break :head &self.cell_pieces[row * cells + column];
                };
                self.pieces[index] = .{ .from = from, .to = to, .next = head.* };
                head.* = index;

                from_unit = to_unit;
                from = to;
            }
        }
    }

    /// Draws a chain of pieces of the path: a shadow, and the line on top.
    fn drawPieces(self: *DescentView, first: u16) void {
        if (first == no_piece) return;
        const lift = 2.0;
        _ = c.SDL_SetRenderDrawColor(self.renderer, theme.background.r, theme.background.g, theme.background.b, 255);
        var index = first;
        while (index != no_piece) : (index = self.pieces[index].next) {
            const piece = self.pieces[index];
            _ = c.SDL_RenderDrawLineF(self.renderer, piece.from.x, piece.from.y - lift + 2.0, piece.to.x, piece.to.y - lift + 2.0);
        }
        _ = c.SDL_SetRenderDrawColor(self.renderer, theme.text.r, theme.text.g, theme.text.b, 255);
        index = first;
        while (index != no_piece) : (index = self.pieces[index].next) {
            const piece = self.pieces[index];
            _ = c.SDL_RenderDrawLineF(self.renderer, piece.from.x, piece.from.y - lift, piece.to.x, piece.to.y - lift);
            _ = c.SDL_RenderDrawLineF(self.renderer, piece.from.x, piece.from.y - lift + 1.0, piece.to.x, piece.to.y - lift + 1.0);
        }
    }

    /// Fills a quadrilateral: with `color`, or, with `texture_corners`, with
    /// that part of the picture of the surface.
    fn fillQuad(self: *DescentView, corners: [4]c.SDL_FPoint, color: Color, texture_corners: ?[4]c.SDL_FPoint) void {
        var vertices: [4]c.SDL_Vertex = undefined;
        for (&vertices, corners, 0..) |*vertex, corner, i| {
            const texture_corner: c.SDL_FPoint = if (texture_corners) |all| all[i] else .{ .x = 0, .y = 0 };
            vertex.* = .{ .position = corner, .color = sdlColor(color), .tex_coord = texture_corner };
        }
        const indices = [6]c_int{ 0, 1, 2, 0, 2, 3 };
        const texture = if (texture_corners != null) self.surface_texture else null;
        _ = c.SDL_RenderGeometry(self.renderer, texture, &vertices, vertices.len, &indices, indices.len);
    }

    /// Draws one cell of the surface, with the pieces of the path on it.
    fn drawCell(self: *DescentView, row: usize, column: usize) void {
        // The corners in order around the cell.
        const corner_cells = [4][2]usize{ .{ row, column }, .{ row, column + 1 }, .{ row + 1, column + 1 }, .{ row + 1, column } };
        var corners: [4]c.SDL_FPoint = undefined;
        var texture_corners: [4]c.SDL_FPoint = undefined;
        for (corner_cells, 0..) |corner, i| {
            const index = corner[0] * n + corner[1];
            corners[i] = self.vertex_positions[index];
            texture_corners[i] = .{
                .x = @as(f32, @floatFromInt(corner[1])) / @as(f32, cells),
                .y = @as(f32, @floatFromInt(corner[0])) / @as(f32, cells),
            };
        }
        self.fillQuad(corners, Color.rgb(0xffffff), texture_corners);
        self.drawPieces(self.cell_pieces[row * cells + column]);
    }

    /// Draws the two sides of the block under the surface that face the
    /// viewer.
    fn drawSides(self: *DescentView, camera: Camera) void {
        const near_row: usize = if (camera.cos_yaw > 0) n - 1 else 0;
        const near_column: usize = if (camera.sin_yaw > 0) 0 else n - 1;
        const base = theme.control;
        // The side that faces the viewer more squarely is the lighter one.
        const row_side = relief.shade(base, 0.8 + 0.5 * @abs(camera.cos_yaw));
        const column_side = relief.shade(base, 0.8 + 0.5 * @abs(camera.sin_yaw));
        const edge = theme.background;

        for (0..cells) |i| {
            for ([_]bool{ true, false }) |along_row| {
                const first = if (along_row) near_row * n + i else i * n + near_column;
                const second = if (along_row) first + 1 else first + n;
                const color = if (along_row) row_side else column_side;
                var corners: [4]c.SDL_FPoint = undefined;
                corners[0] = self.vertex_positions[first];
                corners[1] = self.vertex_positions[second];
                for ([_]usize{ second, first }, corners[2..4]) |index, *corner| {
                    const u = -1.0 + 2.0 * @as(f32, @floatFromInt(index % n)) / @as(f32, cells);
                    const v = 1.0 - 2.0 * @as(f32, @floatFromInt(index / n)) / @as(f32, cells);
                    corner.* = camera.project(u, v, 0.0);
                }
                self.fillQuad(corners, color, null);
                _ = c.SDL_SetRenderDrawColor(self.renderer, edge.r, edge.g, edge.b, 255);
                _ = c.SDL_RenderDrawLineF(self.renderer, corners[0].x, corners[0].y, corners[1].x, corners[1].y);
            }
        }
    }

    /// A filled circle.
    fn disc(self: *DescentView, center: c.SDL_FPoint, radius: f32, color: Color) void {
        const segments = 20;
        var vertices: [segments + 1]c.SDL_Vertex = undefined;
        var indices: [segments * 3]c_int = undefined;
        vertices[0] = .{ .position = center, .color = sdlColor(color), .tex_coord = .{ .x = 0, .y = 0 } };
        for (0..segments) |i| {
            const angle = 2.0 * std.math.pi * @as(f32, @floatFromInt(i)) / segments;
            vertices[i + 1] = .{
                .position = .{ .x = center.x + radius * @cos(angle), .y = center.y + radius * @sin(angle) },
                .color = sdlColor(color),
                .tex_coord = .{ .x = 0, .y = 0 },
            };
            indices[i * 3] = 0;
            indices[i * 3 + 1] = @intCast(i + 1);
            indices[i * 3 + 2] = @intCast((i + 1) % segments + 1);
        }
        _ = c.SDL_RenderGeometry(self.renderer, null, &vertices, vertices.len, &indices, indices.len);
    }

    fn drawSurface(self: *DescentView, ui: *Ui) void {
        const descent = &self.descent;
        const camera = Camera.init(self.yaw, self.pitch);

        var clip: c.SDL_Rect = .{ .x = view_rect.x, .y = view_rect.y, .w = view_rect.w, .h = view_rect.h };
        _ = c.SDL_RenderSetClipRect(self.renderer, &clip);
        defer _ = c.SDL_RenderSetClipRect(self.renderer, null);

        for (0..n) |row| {
            const v = 1.0 - 2.0 * @as(f32, @floatFromInt(row)) / @as(f32, cells);
            for (0..n) |column| {
                const u = -1.0 + 2.0 * @as(f32, @floatFromInt(column)) / @as(f32, cells);
                self.vertex_positions[row * n + column] = camera.project(u, v, descent.heights[row * n + column]);
            }
        }
        self.placePath(camera);

        // The markers are drawn along with the surface, so that higher
        // ground in front of them hides them.
        const start_turn = markerTurn(camera, descent.problem.toUnit(descent.path[0]), 0);
        const ball_turn = markerTurn(camera, descent.problem.toUnit(descent.w), 1);

        // From the farthest cell to the nearest.
        for (0..cells) |row_rank| {
            const row = if (camera.cos_yaw > 0) row_rank else cells - 1 - row_rank;
            for (0..cells) |column_rank| {
                const column = if (camera.sin_yaw > 0) cells - 1 - column_rank else column_rank;
                self.drawCell(row, column);
                const turn = row_rank * cells + column_rank;
                if (turn == start_turn) self.drawStartMarker(ui, camera);
                if (turn == ball_turn) self.drawBall(ui, camera);
            }
        }
        self.drawSides(camera);
        self.drawPieces(self.outside_pieces);
        if (start_turn == null) self.drawStartMarker(ui, camera);
        if (ball_turn == null) self.drawBall(ui, camera);

        // The weight each side of the block runs along.
        const near_v: f32 = if (camera.cos_yaw > 0) -1.0 else 1.0;
        const near_u: f32 = if (camera.sin_yaw > 0) -1.0 else 1.0;
        const w1_label = pointOf(camera.project(0.0, near_v * 1.12, 0.0));
        const w2_label = pointOf(camera.project(near_u * 1.12, 0.0, 0.0));
        ui.textCentered(.{ .x = w1_label[0] - 20, .y = w1_label[1] - 2, .w = 40, .h = 20 }, "w1", .small, theme.text_dim);
        ui.textCentered(.{ .x = w2_label[0] - 20, .y = w2_label[1] - 2, .w = 40, .h = 20 }, "w2", .small, theme.text_dim);
    }

    /// When, in the drawing of the cells, to draw a marker at `unit`: after
    /// the cell it is on, and `margin` cells nearer, which also cover part
    /// of the space a marker takes up. Null if it is not on the surface.
    fn markerTurn(camera: Camera, unit: [2]f32, margin: usize) ?usize {
        if (!(@abs(unit[0]) <= 1.0 and @abs(unit[1]) <= 1.0)) return null;
        // Typed, because @min with a constant gives a type too small for
        // the multiplication below.
        const row_rank: usize = @min(camera.rowRank(cellOf(-unit[1])) + margin, cells - 1);
        const column_rank: usize = @min(camera.columnRank(cellOf(unit[0])) + margin, cells - 1);
        return row_rank * cells + column_rank;
    }

    /// Marks where descent started.
    fn drawStartMarker(self: *DescentView, ui: *Ui, camera: Camera) void {
        const origin = pointOf(self.surfacePoint(camera, self.descent.path[0]));
        ui.fillRect(.{ .x = origin[0] - 5, .y = origin[1] - 7, .w = 11, .h = 11 }, theme.background);
        ui.strokeRect(.{ .x = origin[0] - 5, .y = origin[1] - 7, .w = 11, .h = 11 }, theme.text);
    }

    /// The ball rests on the surface at the current weights; the arrow is
    /// the next step, along the surface.
    fn drawBall(self: *DescentView, ui: *Ui, camera: Camera) void {
        const descent = &self.descent;
        const radius = 7.0;
        const contact = self.surfacePoint(camera, descent.w);
        const center: c.SDL_FPoint = .{ .x = contact.x, .y = contact.y - radius };
        if (self.stepVisible()) {
            const next = self.surfacePoint(camera, descent.nextWeights(self.learning_rate));
            _ = ui.arrow(pointOf(center), next.x - contact.x, next.y - contact.y, theme.step);
        }
        self.disc(center, radius + 2.0, theme.background);
        self.disc(center, radius, theme.text);
        self.disc(.{ .x = center.x - 2.0, .y = center.y - 2.5 }, 2.5, Color.rgb(0xffffff));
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

    fn drawSettingsCard(self: *DescentView, ui: *Ui) void {
        var buffer: [96]u8 = undefined;
        const descent = &self.descent;

        ui.panel(left_card, theme.panel, theme.border);
        ui.headingWithHelp(left_x, 70, "Gradient descent", &help.descent);

        for (descent_mod.kinds, 0..) |kind, i| {
            const widget = id(.kind_first) + @as(u32, @intCast(i));
            if (ui.toggle(widget, kindRect(i), kind.label(), descent.problem.kind == kind, true) and descent.problem.kind != kind) {
                self.setKind(kind);
            }
        }
        ui.text(left_x, 152, descent.problem.kind.formula(), .small, theme.text_dim);

        ui.text(left_x, 182, "Learning rate", .body, theme.text);
        ui.textField(id(.rate), rate_field_rect, &self.rate_field, .decimal, true);

        ui.text(left_x, 222, "Speed", .body, theme.text);
        for (speeds, 0..) |speed, i| {
            const widget = id(.speed_first) + @as(u32, @intCast(i));
            if (ui.toggle(widget, speedRect(i), speed.label, self.speed == i, true)) self.speed = i;
        }

        const start_label = if (self.running) "Pause" else if (descent.steps > 0) "Continue" else "Start";
        if (ui.button(id(.start), buttonRect(0), start_label, .primary, !descent.diverged)) self.toggleRunning(ui);
        // One step per click.
        if (ui.button(id(.step), buttonRect(1), "Step", .secondary, !self.running and !descent.diverged)) self.step(ui);
        if (ui.button(id(.reset), buttonRect(2), "Reset", .secondary, true)) {
            self.running = false;
            self.restart(self.start);
        }

        const columns = [_]struct { label: []const u8, x: i32 }{
            .{ .label = "Step", .x = left_x },
            .{ .label = "Loss", .x = left_x + 62 },
            .{ .label = "w1", .x = left_x + 142 },
            .{ .label = "w2", .x = left_x + 204 },
        };
        for (columns) |column| ui.text(column.x, 312, column.label, .small, theme.text_dim);
        ui.text(columns[0].x, 330, std.fmt.bufPrint(&buffer, "{d}", .{descent.steps}) catch "", .body, theme.text);
        if (descent.diverged) {
            for (columns[1..]) |column| ui.text(column.x, 330, "-", .body, theme.text);
        } else {
            ui.text(columns[1].x, 330, std.fmt.bufPrint(&buffer, "{d:.4}", .{descent.currentLoss()}) catch "", .body, theme.text);
            ui.text(columns[2].x, 330, std.fmt.bufPrint(&buffer, "{d:.2}", .{descent.w[0]}) catch "", .body, theme.text);
            ui.text(columns[3].x, 330, std.fmt.bufPrint(&buffer, "{d:.2}", .{descent.w[1]}) catch "", .body, theme.text);
        }

        self.drawMap(ui);

        // One line of status, the most important first.
        if (self.rate_invalid) {
            const message = std.fmt.bufPrint(&buffer, "Learning rate: above 0, at most {d}.", .{max_learning_rate}) catch "";
            ui.text(left_x, 358, message, .small, theme.warning);
        } else if (descent.diverged) {
            ui.text(left_x, 358, "Diverged: the learning rate is too large.", .small, theme.danger_hover);
        } else if (!self.stepVisible()) {
            ui.text(left_x, 358, "The gradient is zero here.", .small, theme.text_dim);
        } else if (self.arrow_enlarged >= 1.5) {
            const message = std.fmt.bufPrint(&buffer, "Arrow enlarged {d:.0} times, to be visible", .{self.arrow_enlarged}) catch "";
            ui.text(left_x, 358, message, .small, theme.text_dim);
        } else if (self.arrow_enlarged < 0.95) {
            ui.text(left_x, 358, "Arrow shortened, to fit", .small, theme.text_dim);
        }

        // What the markers are.
        ui.strokeRect(.{ .x = left_x, .y = 656, .w = 9, .h = 9 }, theme.text);
        ui.text(left_x + 16, 652, "start", .small, theme.text_dim);
        ui.fillRect(.{ .x = left_x + 66, .y = 656, .w = 9, .h = 9 }, theme.text);
        ui.text(left_x + 82, 652, "now", .small, theme.text_dim);
        ui.fillRect(.{ .x = left_x + 128, .y = 659, .w = 16, .h = 3 }, theme.step);
        ui.text(left_x + 150, 652, "next step", .small, theme.text_dim);
    }

    fn drawSurfaceCard(self: *DescentView, ui: *Ui) void {
        var buffer: [32]u8 = undefined;
        ui.panel(right_card, theme.panel, theme.border);
        ui.text(right_x, 70, "Loss surface", .heading, theme.text);
        if (!self.rotated) ui.textRight(right_card.x + right_card.w - 20, 76, "Drag to rotate", .small, theme.text_dim);

        self.drawSurface(ui);

        // Height scale: the colors of the surface, from lowest to highest loss.
        const ramp: Rect = .{ .x = right_x + 50, .y = 652, .w = 200, .h = 12 };
        const band_width = @divTrunc(ramp.w, relief.bands);
        for (0..relief.bands) |band| {
            const t = (@as(f32, @floatFromInt(band)) + 0.5) / relief.bands;
            ui.fillRect(.{ .x = ramp.x + @as(i32, @intCast(band)) * band_width, .y = ramp.y, .w = band_width, .h = ramp.h }, relief.color(t));
        }
        ui.text(right_x, 650, "loss 0", .small, theme.text_dim);
        ui.text(ramp.x + ramp.w + 8, 650, std.fmt.bufPrint(&buffer, "{d:.1}", .{self.descent.loss_max}) catch "", .small, theme.text_dim);
    }
};
