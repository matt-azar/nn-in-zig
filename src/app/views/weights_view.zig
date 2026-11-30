//! The "Weights" tab: the first hidden layer as pictures. For a dense layer,
//! every neuron is drawn as a 28x28 picture of the weights it gives each
//! input pixel; for a convolution layer, every filter is drawn as its kernel.
//! The pictures show which strokes the layer has learned to respond to, and
//! update live while a model is training.
const std = @import("std");
const c = @import("sdl");
const nn = @import("nn");
const Network = nn.Network;
const ModelSession = @import("../model_session.zig").ModelSession;
const help = @import("../help.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const Color = ui_mod.Color;
const theme = ui_mod.theme;

/// Largest tile, in weights per side: a dense neuron over the 28x28 image.
const side = 28;

/// Tiles are stored in one texture, `atlas_columns` to a row.
const atlas_columns = 32;
const atlas_rows = 16;
const max_tiles = atlas_columns * atlas_rows;

const card: Rect = .{ .x = 20, .y = 56, .w = 900, .h = 624 };
const grid_area: Rect = .{ .x = 40, .y = 156, .w = 860, .h = 504 };

const Layout = struct {
    /// Size of a tile on screen and the gap between tiles, in pixels.
    tile: i32,
    gap: i32,
    columns: i32,

    /// The largest tile size at which `count` tiles fit in the grid area.
    fn choose(count: usize) Layout {
        const n: i32 = @intCast(count);
        var scale: i32 = 5;
        while (scale >= 1) : (scale -= 1) {
            const tile = side * scale;
            const gap: i32 = if (scale >= 2) 6 else 3;
            const columns = @divTrunc(grid_area.w + gap, tile + gap);
            const rows = @divTrunc(n + columns - 1, columns);
            if (rows * (tile + gap) - gap <= grid_area.h or scale == 1) {
                return .{ .tile = tile, .gap = gap, .columns = columns };
            }
        }
        unreachable;
    }

    fn tileRect(self: Layout, index: usize) Rect {
        const i: i32 = @intCast(index);
        return .{
            .x = grid_area.x + @mod(i, self.columns) * (self.tile + self.gap),
            .y = grid_area.y + @divTrunc(i, self.columns) * (self.tile + self.gap),
            .w = self.tile,
            .h = self.tile,
        };
    }
};

pub const WeightsView = struct {
    renderer: *c.SDL_Renderer,
    atlas: *c.SDL_Texture,
    pixels: []u32,
    allocator: std.mem.Allocator,

    /// Number of tiles currently in the atlas, and the number of neurons or
    /// filters in the layer (which may be larger than can be shown).
    tile_count: usize = 0,
    neuron_count: usize = 0,
    /// Weights per side of a tile: 28 for a dense layer, the kernel size for
    /// a convolution layer.
    tile_side: usize = side,
    convolutional: bool = false,
    weight_min: [max_tiles]f32 = undefined,
    weight_max: [max_tiles]f32 = undefined,

    shown_generation: ?u32 = null,
    was_training: bool = false,
    live: bool = false,

    pub fn init(allocator: std.mem.Allocator, renderer: *c.SDL_Renderer) !WeightsView {
        const atlas = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            atlas_columns * side,
            atlas_rows * side,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(atlas);
        const pixels = try allocator.alloc(u32, atlas_columns * side * atlas_rows * side);
        return .{ .renderer = renderer, .atlas = atlas, .pixels = pixels, .allocator = allocator };
    }

    pub fn deinit(self: *WeightsView) void {
        self.allocator.free(self.pixels);
        c.SDL_DestroyTexture(self.atlas);
    }

    /// Redraws the tiles from the first layer of `net`.
    fn rebuild(self: *WeightsView, net: *const Network) void {
        const layer = net.layers[0];
        const image = net.input_shape;
        self.tile_count = 0;
        self.neuron_count = 0;
        switch (layer.kind) {
            // One tile per neuron, if the input is an image that fits a tile.
            .dense => {
                if (image.channels != 1 or image.height != image.width or image.height > side) return;
                if (image.height < 2) return;
                self.tile_side = image.height;
                self.convolutional = false;
            },
            // One tile per filter (for its first input channel).
            .conv => {
                if (layer.kernel > side) return;
                self.tile_side = layer.kernel;
                self.convolutional = true;
            },
            .max_pool => return,
        }
        self.neuron_count = if (layer.kind == .dense) layer.outputs else layer.out_shape.channels;
        self.tile_count = @min(self.neuron_count, max_tiles);

        const zero = theme.field;
        for (0..self.tile_count) |tile| {
            const weights = switch (layer.kind) {
                .dense => layer.row(tile),
                .conv => layer.kernelWeights(tile, 0),
                .max_pool => unreachable,
            };
            var low: f32 = 0;
            var high: f32 = 0;
            for (weights) |weight| {
                low = @min(low, weight);
                high = @max(high, weight);
            }
            self.weight_min[tile] = low;
            self.weight_max[tile] = high;
            // Each tile uses its own scale so that its pattern is visible.
            const largest = @max(@max(-low, high), 1e-12);

            const origin_x = (tile % atlas_columns) * side;
            const origin_y = (tile / atlas_columns) * side;
            for (weights, 0..) |weight, i| {
                const strength = @min(@abs(weight) / largest, 1.0);
                const tint = if (weight >= 0) theme.class_b else theme.class_a;
                const x = origin_x + i % self.tile_side;
                const y = origin_y + i / self.tile_side;
                self.pixels[y * atlas_columns * side + x] = blend(zero, tint, strength);
            }
        }
        _ = c.SDL_UpdateTexture(self.atlas, null, self.pixels.ptr, atlas_columns * side * @sizeOf(u32));
    }

    fn blend(from: Color, to: Color, amount: f32) u32 {
        const r = mix(from.r, to.r, amount);
        const g = mix(from.g, to.g, amount);
        const b = mix(from.b, to.b, amount);
        return 0xFF000000 | (@as(u32, r) << 16) | (@as(u32, g) << 8) | b;
    }

    fn mix(from: u8, to: u8, amount: f32) u8 {
        const a: f32 = @floatFromInt(from);
        const b: f32 = @floatFromInt(to);
        return @intFromFloat(a + (b - a) * amount);
    }

    /// Picks up new weights: live copies while a model is training, the
    /// current model otherwise.
    fn refresh(self: *WeightsView, session: *ModelSession) void {
        const trainer = session.trainer;
        if (trainer.isTraining()) {
            if (trainer.snapshot.peek()) |net| {
                self.rebuild(net);
                trainer.snapshot.release();
                self.live = true;
            }
            self.was_training = true;
            return;
        }
        if (self.was_training or self.shown_generation != session.generation) {
            self.was_training = false;
            self.live = false;
            self.shown_generation = session.generation;
            if (session.net) |*net| {
                self.rebuild(net);
            } else {
                self.tile_count = 0;
                self.neuron_count = 0;
            }
        }
    }

    pub fn draw(self: *WeightsView, ui: *Ui, session: *ModelSession) void {
        self.refresh(session);
        var buffer: [128]u8 = undefined;

        ui.panel(card, theme.panel, theme.border);
        ui.headingWithHelp(40, 70, "First-layer weights", &help.weights);
        const explanation = if (self.convolutional)
            "Each tile is one filter of the first convolution layer: the small pattern it looks for across the image."
        else
            "Each tile is one neuron of the first hidden layer: the weight it gives each of the 28 x 28 input pixels.";
        ui.text(40, 104, explanation, .small, theme.text_dim);

        // Legend.
        ui.fillRect(.{ .x = 40, .y = 130, .w = 12, .h = 12 }, theme.class_b);
        ui.text(58, 128, "positive", .small, theme.text_dim);
        ui.fillRect(.{ .x = 124, .y = 130, .w = 12, .h = 12 }, theme.class_a);
        ui.text(142, 128, "negative", .small, theme.text_dim);

        if (self.tile_count == 0) {
            const reason = if (session.net == null and !self.live)
                "Train or load a model on the Digits tab to see its weights"
            else
                "The first layer of this model has no weights to show";
            ui.textCentered(grid_area, reason, .body, theme.text_disabled);
            return;
        }

        const unit = if (self.convolutional) "filters" else "neurons";
        const status = if (self.live)
            std.fmt.bufPrint(&buffer, "{d} {s}, updating live while training", .{ self.neuron_count, unit }) catch ""
        else if (self.neuron_count > self.tile_count)
            std.fmt.bufPrint(&buffer, "showing {d} of {d} {s}", .{ self.tile_count, self.neuron_count, unit }) catch ""
        else
            std.fmt.bufPrint(&buffer, "{d} {s}", .{ self.neuron_count, unit }) catch "";
        ui.textRight(card.x + card.w - 20, 76, status, .small, if (self.live) theme.success else theme.text_dim);

        const layout = Layout.choose(self.tile_count);
        var hovered: ?usize = null;
        for (0..self.tile_count) |tile| {
            const rect = layout.tileRect(tile);
            if (rect.y + rect.h > grid_area.y + grid_area.h) break;
            var src: c.SDL_Rect = .{
                .x = @intCast((tile % atlas_columns) * side),
                .y = @intCast((tile / atlas_columns) * side),
                .w = @intCast(self.tile_side),
                .h = @intCast(self.tile_side),
            };
            var dst: c.SDL_Rect = .{ .x = rect.x, .y = rect.y, .w = rect.w, .h = rect.h };
            _ = c.SDL_RenderCopy(self.renderer, self.atlas, &src, &dst);
            if (rect.contains(ui.mouse_x, ui.mouse_y)) hovered = tile;
        }

        if (hovered) |tile| {
            ui.strokeRect(layout.tileRect(tile).inset(-1), theme.text);
            ui.strokeRect(layout.tileRect(tile).inset(-2), theme.text);
            const info = std.fmt.bufPrint(&buffer, "{s} {d}: weights from {d:.3} to {d:.3}", .{
                if (self.convolutional) "Filter" else "Neuron",
                tile + 1,
                self.weight_min[tile],
                self.weight_max[tile],
            }) catch "";
            ui.textRight(card.x + card.w - 20, 128, info, .small, theme.text);
        } else {
            ui.textRight(card.x + card.w - 20, 128, "Point at a tile for details", .small, theme.text_disabled);
        }
    }
};
