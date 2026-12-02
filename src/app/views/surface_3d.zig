//! Draws a loss surface in three dimensions, with a path lying on it (of
//! gradient descent, or of the training of a network): a height field seen
//! from an angle the user chooses, with the contour map laid over it.
const std = @import("std");
const c = @import("sdl");
const descent_mod = @import("../descent.zig");
const Descent = descent_mod.Descent;
const relief = @import("../relief.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const Color = ui_mod.Color;
const theme = ui_mod.theme;

const n = descent_mod.grid;
const cells = n - 1;
/// Screen pixels per unit of the surface's footprint, which runs from -1 to 1.
const view_scale = 172.0;
/// The height of the surface relative to its footprint.
const z_scale = 0.9;
const min_pitch = 0.2;
const max_pitch = 1.35;
/// The side, in pixels, of the picture of the surface that is laid over it.
const texture_size = 384;

/// The direction a surface is seen from: turned by `yaw` about the vertical
/// axis, from `pitch` above the horizon.
pub const View = struct { yaw: f32, pitch: f32 };

/// A parallel projection of the surface into a rectangle of the window.
const Camera = struct {
    cos_yaw: f32,
    sin_yaw: f32,
    cos_pitch: f32,
    sin_pitch: f32,
    center_x: f32,
    center_y: f32,

    fn init(view: View, rect: Rect) Camera {
        return .{
            .cos_yaw = @cos(view.yaw),
            .sin_yaw = @sin(view.yaw),
            .cos_pitch = @cos(view.pitch),
            .sin_pitch = @sin(view.pitch),
            .center_x = @floatFromInt(rect.x + @divTrunc(rect.w, 2)),
            .center_y = @floatFromInt(rect.y + @divTrunc(rect.h, 2)),
        };
    }

    /// Distance from the viewer, up to a constant.
    fn depth(self: Camera, u: f32, v: f32) f32 {
        return u * self.sin_yaw + v * self.cos_yaw;
    }

    /// The pixel of the point at (u, v), each from -1 to 1, and height `h`
    /// from 0 to 1.
    fn project(self: Camera, u: f32, v: f32, h: f32) c.SDL_FPoint {
        const x = u * self.cos_yaw - v * self.sin_yaw;
        return .{
            .x = self.center_x + view_scale * x,
            .y = self.center_y - view_scale * (self.depth(u, v) * self.sin_pitch + (h - 0.5) * z_scale * self.cos_pitch),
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
const Piece = struct { from: c.SDL_FPoint, to: c.SDL_FPoint, next: u16 };

fn sdlColor(color: Color) c.SDL_Color {
    return .{ .r = color.r, .g = color.g, .b = color.b, .a = 255 };
}

fn pointOf(p: c.SDL_FPoint) [2]i32 {
    return .{ @intFromFloat(@round(p.x)), @intFromFloat(@round(p.y)) };
}

fn cellOf(coordinate: f32) usize {
    const position = (coordinate + 1.0) * 0.5 * @as(f32, cells);
    return @intFromFloat(std.math.clamp(position, 0.0, @as(f32, cells - 1)));
}

/// A place on the surface with a name, shown as a labelled dot.
pub const Landmark = struct { w: [2]f32, label: []const u8 };

/// What is shown on the surface.
pub const Scene = struct {
    /// The surface and the path on it; the surface must be `ready`.
    descent: *const Descent,
    /// Where the next step leads, or null to show no arrow.
    next: ?[2]f32,
    /// The names of the two coordinates, written along the sides.
    axes: ?[2][]const u8 = null,
    landmarks: []const Landmark = &.{},
};

pub const Surface3d = struct {
    allocator: std.mem.Allocator,
    renderer: *c.SDL_Renderer,
    view: View = .{ .yaw = 0.6, .pitch = 0.62 },
    /// The user has turned the surface at least once.
    rotated: bool = false,

    /// The contour map with strong shading, to lay over the surface.
    texture: *c.SDL_Texture,
    pixels: []u32,
    bands: []u8,
    vertex_positions: [n * n]c.SDL_FPoint = undefined,

    pieces: []Piece,
    piece_count: usize = 0,
    /// The first piece on each cell; the rest follow through `Piece.next`.
    cell_pieces: [cells * cells]u16 = undefined,
    /// The first piece that lies outside the surface.
    outside_pieces: u16 = no_piece,

    pub fn init(allocator: std.mem.Allocator, renderer: *c.SDL_Renderer) !Surface3d {
        const texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            texture_size,
            texture_size,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(texture);
        _ = c.SDL_SetTextureScaleMode(texture, c.SDL_ScaleModeLinear);
        const pixels = try allocator.alloc(u32, texture_size * texture_size);
        errdefer allocator.free(pixels);
        const bands = try allocator.alloc(u8, texture_size * texture_size);
        errdefer allocator.free(bands);
        const pieces = try allocator.alloc(Piece, max_pieces);
        return .{ .allocator = allocator, .renderer = renderer, .texture = texture, .pixels = pixels, .bands = bands, .pieces = pieces };
    }

    pub fn deinit(self: *Surface3d) void {
        self.allocator.free(self.pieces);
        self.allocator.free(self.bands);
        self.allocator.free(self.pixels);
        c.SDL_DestroyTexture(self.texture);
    }

    /// Makes the picture of a surface with these heights. Call whenever the
    /// surface changes.
    pub fn setHeights(self: *Surface3d, heights: *const [n * n]f32) void {
        relief.renderContours(heights, n, self.pixels, self.bands, texture_size, texture_size);
        // Stronger shading than on a map brings out the shape of the
        // surface in three dimensions.
        relief.illuminate(heights, n, z_scale / 2.0, self.pixels, texture_size, texture_size);
        _ = c.SDL_UpdateTexture(self.texture, null, self.pixels.ptr, texture_size * @sizeOf(u32));
    }

    /// Turns the surface as the pointer is dragged by (dx, dy) pixels.
    pub fn rotate(self: *Surface3d, dx: i32, dy: i32) void {
        self.view.yaw += @as(f32, @floatFromInt(dx)) * 0.01;
        self.view.pitch = std.math.clamp(self.view.pitch + @as(f32, @floatFromInt(dy)) * 0.006, min_pitch, max_pitch);
        self.rotated = true;
    }

    /// The point of the surface above the weights `w`.
    fn surfacePoint(camera: Camera, descent: *const Descent, w: [2]f32) c.SDL_FPoint {
        const unit = descent.toUnit(w);
        // Far outside the surface everything is cut off anyway.
        const u = std.math.clamp(unit[0], -20.0, 20.0);
        const v = std.math.clamp(unit[1], -20.0, 20.0);
        return camera.project(u, v, descent.heightAt(w));
    }

    /// Cuts the path into pieces that follow the surface, and notes for each
    /// the cell it is to be drawn with.
    fn placePath(self: *Surface3d, camera: Camera, descent: *const Descent) void {
        @memset(&self.cell_pieces, no_piece);
        self.outside_pieces = no_piece;
        self.piece_count = 0;

        for (1..descent.path_len) |i| {
            const a = descent.toUnit(descent.path[i - 1]);
            const b = descent.toUnit(descent.path[i]);
            const length = @sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]));
            if (!std.math.isFinite(length)) continue;
            var count: usize = @intFromFloat(std.math.clamp(@ceil(length / piece_length), 1.0, 64.0));
            // Keep room for one piece of each remaining step.
            const spare = max_pieces - self.piece_count;
            const needed = descent.path_len - i;
            if (spare < needed) break;
            count = @min(count, spare - needed + 1);

            var from_unit = a;
            var from = surfacePoint(camera, descent, descent.path[i - 1]);
            for (1..count + 1) |k| {
                const t = @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(count));
                const to_unit = [2]f32{ a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t };
                const to = surfacePoint(camera, descent, descent.fromUnit(to_unit));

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
    fn drawPieces(self: *Surface3d, first: u16) void {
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
    /// that part of the picture of the surface. (The brightness of the
    /// surface is in its picture and not in the colors of the corners,
    /// which the software renderer does not blend evenly.)
    fn fillQuad(self: *Surface3d, corners: [4]c.SDL_FPoint, color: Color, texture_corners: ?[4]c.SDL_FPoint) void {
        var vertices: [4]c.SDL_Vertex = undefined;
        for (&vertices, corners, 0..) |*vertex, corner, i| {
            const texture_corner: c.SDL_FPoint = if (texture_corners) |all| all[i] else .{ .x = 0, .y = 0 };
            vertex.* = .{ .position = corner, .color = sdlColor(color), .tex_coord = texture_corner };
        }
        const indices = [6]c_int{ 0, 1, 2, 0, 2, 3 };
        const texture = if (texture_corners != null) self.texture else null;
        _ = c.SDL_RenderGeometry(self.renderer, texture, &vertices, vertices.len, &indices, indices.len);
    }

    /// Draws one cell of the surface, with the pieces of the path on it.
    fn drawCell(self: *Surface3d, row: usize, column: usize) void {
        // The corners in order around the cell.
        const corner_cells = [4][2]usize{ .{ row, column }, .{ row, column + 1 }, .{ row + 1, column + 1 }, .{ row + 1, column } };
        var corners: [4]c.SDL_FPoint = undefined;
        var texture_corners: [4]c.SDL_FPoint = undefined;
        for (corner_cells, 0..) |corner, i| {
            corners[i] = self.vertex_positions[corner[0] * n + corner[1]];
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
    fn drawSides(self: *Surface3d, camera: Camera) void {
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
    fn disc(self: *Surface3d, center: c.SDL_FPoint, radius: f32, color: Color) void {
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
    fn drawStartMarker(ui: *Ui, camera: Camera, descent: *const Descent) void {
        const origin = pointOf(surfacePoint(camera, descent, descent.path[0]));
        ui.fillRect(.{ .x = origin[0] - 5, .y = origin[1] - 7, .w = 11, .h = 11 }, theme.background);
        ui.strokeRect(.{ .x = origin[0] - 5, .y = origin[1] - 7, .w = 11, .h = 11 }, theme.text);
    }

    /// The ball rests on the surface at the current weights; the arrow is
    /// the next step, along the surface.
    fn drawBall(self: *Surface3d, ui: *Ui, camera: Camera, scene: Scene) void {
        const radius = 7.0;
        const contact = surfacePoint(camera, scene.descent, scene.descent.w);
        const center: c.SDL_FPoint = .{ .x = contact.x, .y = contact.y - radius };
        if (scene.next) |next_weights| {
            const next = surfacePoint(camera, scene.descent, next_weights);
            _ = ui.arrow(pointOf(center), next.x - contact.x, next.y - contact.y, theme.step);
        }
        self.disc(center, radius + 2.0, theme.background);
        self.disc(center, radius, theme.text);
        self.disc(.{ .x = center.x - 2.0, .y = center.y - 2.5 }, 2.5, Color.rgb(0xffffff));
    }

    /// Draws the scene into `rect`.
    pub fn draw(self: *Surface3d, ui: *Ui, rect: Rect, scene: Scene) void {
        const descent = scene.descent;
        const camera = Camera.init(self.view, rect);

        var clip: c.SDL_Rect = .{ .x = rect.x, .y = rect.y, .w = rect.w, .h = rect.h };
        _ = c.SDL_RenderSetClipRect(self.renderer, &clip);
        defer _ = c.SDL_RenderSetClipRect(self.renderer, null);

        for (0..n) |row| {
            const v = 1.0 - 2.0 * @as(f32, @floatFromInt(row)) / @as(f32, cells);
            for (0..n) |column| {
                const u = -1.0 + 2.0 * @as(f32, @floatFromInt(column)) / @as(f32, cells);
                self.vertex_positions[row * n + column] = camera.project(u, v, descent.heights[row * n + column]);
            }
        }
        self.placePath(camera, descent);

        // The markers are drawn along with the surface, so that higher
        // ground in front of them hides them.
        const start_turn = markerTurn(camera, descent.toUnit(descent.path[0]), 0);
        const ball_turn = markerTurn(camera, descent.toUnit(descent.w), 1);

        // From the farthest cell to the nearest.
        for (0..cells) |row_rank| {
            const row = if (camera.cos_yaw > 0) row_rank else cells - 1 - row_rank;
            for (0..cells) |column_rank| {
                const column = if (camera.sin_yaw > 0) cells - 1 - column_rank else column_rank;
                self.drawCell(row, column);
                const turn = row_rank * cells + column_rank;
                if (turn == start_turn) drawStartMarker(ui, camera, descent);
                if (turn == ball_turn) self.drawBall(ui, camera, scene);
            }
        }
        self.drawSides(camera);
        self.drawPieces(self.outside_pieces);
        if (start_turn == null) drawStartMarker(ui, camera, descent);
        if (ball_turn == null) self.drawBall(ui, camera, scene);

        // Names are always in view, whatever is in front of their place.
        for (scene.landmarks) |landmark| {
            const place = pointOf(surfacePoint(camera, descent, landmark.w));
            ui.landmark(place[0], place[1] - 4, landmark.label, .right);
        }

        // The coordinate each side of the block runs along.
        if (scene.axes) |axes| {
            const near_v: f32 = if (camera.cos_yaw > 0) -1.0 else 1.0;
            const near_u: f32 = if (camera.sin_yaw > 0) -1.0 else 1.0;
            const first = pointOf(camera.project(0.0, near_v * 1.12, 0.0));
            const second = pointOf(camera.project(near_u * 1.12, 0.0, 0.0));
            ui.textCentered(.{ .x = first[0] - 20, .y = first[1] - 2, .w = 40, .h = 20 }, axes[0], .small, theme.text_dim);
            ui.textCentered(.{ .x = second[0] - 20, .y = second[1] - 2, .w = 40, .h = 20 }, axes[1], .small, theme.text_dim);
        }
    }
};
