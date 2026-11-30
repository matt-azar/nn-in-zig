//! The "Activations" tab: draw a digit and see what every layer of the
//! network makes of it, and which parts of the drawing speak for or against
//! a given answer.
const std = @import("std");
const c = @import("sdl");
const nn = @import("nn");
const Network = nn.Network;
const drawing_mod = @import("../drawing.zig");
const Drawing = drawing_mod.Drawing;
const ModelSession = @import("../model_session.zig").ModelSession;
const help = @import("../help.zig");
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const Color = ui_mod.Color;
const theme = ui_mod.theme;

const side = drawing_mod.image_side;
const image_size = drawing_mod.image_size;
const digit_count = 10;

/// Feature maps of convolution and pooling layers are kept in one texture.
const atlas_size = 1024;
/// At most this many feature maps are shown per layer.
const max_maps_per_layer = 64;
const max_layers = nn.max_hidden_layers + 1;
const max_maps = max_layers * max_maps_per_layer;

// ---- layout ----

const left_card: Rect = .{ .x = 20, .y = 56, .w = 300, .h = 624 };
const right_card: Rect = .{ .x = 340, .y = 56, .w = 580, .h = 624 };
const left_x = left_card.x + 24;
const canvas_rect: Rect = .{ .x = left_x, .y = 108, .w = 252, .h = 252 };
const clear_button_rect: Rect = .{ .x = left_x, .y = 368, .w = 90, .h = 30 };
const saliency_rect: Rect = .{ .x = left_x, .y = 432, .w = 168, .h = 168 };
const layers_area: Rect = .{ .x = right_card.x + 20, .y = 108, .w = right_card.w - 40, .h = 530 };

fn digitButtonRect(digit: usize) Rect {
    const column: i32 = @intCast(digit / 5);
    const row: i32 = @intCast(digit % 5);
    return .{ .x = left_x + 180 + column * 36, .y = 432 + row * 34, .w = 32, .h = 30 };
}

/// Widget identifiers; kept apart from those of the other tabs.
const clear_id = 100;
const digit_id_base = 110;

/// Where one feature map sits in the atlas.
const MapSlot = struct { x: u16, y: u16 };

/// What is shown for one layer.
const LayerView = struct {
    /// Offset of this layer's values in `values`.
    offset: usize,
    /// Largest absolute value in the layer, for scaling brightness.
    scale: f32,
    /// conv and max_pool: index of the first feature map in `map_slots`
    /// and how many are shown.
    first_map: usize,
    map_count: usize,
};

pub const ActivationsView = struct {
    allocator: std.mem.Allocator,
    renderer: *c.SDL_Renderer,
    drawing: *Drawing,
    session: *ModelSession,

    atlas: *c.SDL_Texture,
    atlas_pixels: []u32,
    saliency_texture: *c.SDL_Texture,

    /// A copy of every layer's outputs for the current drawing.
    values: []f32 = &.{},
    layers: [max_layers]LayerView = undefined,
    layer_count: usize = 0,
    map_slots: [max_maps]MapSlot = undefined,

    /// What the display was last computed for.
    seen_version: ?u32 = null,
    seen_generation: ?u32 = null,
    seen_explained: ?usize = null,

    probabilities: [digit_count]f32 = @splat(0),
    predicted: usize = 0,
    /// The digit the user asked to have explained; null follows the prediction.
    chosen: ?usize = null,

    pub fn init(
        allocator: std.mem.Allocator,
        renderer: *c.SDL_Renderer,
        drawing: *Drawing,
        session: *ModelSession,
    ) !ActivationsView {
        const atlas = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            atlas_size,
            atlas_size,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(atlas);
        const saliency = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            side,
            side,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(saliency);
        const pixels = try allocator.alloc(u32, atlas_size * atlas_size);
        @memset(pixels, 0xFF000000);

        return .{
            .allocator = allocator,
            .renderer = renderer,
            .drawing = drawing,
            .session = session,
            .atlas = atlas,
            .atlas_pixels = pixels,
            .saliency_texture = saliency,
        };
    }

    pub fn deinit(self: *ActivationsView) void {
        self.allocator.free(self.values);
        self.allocator.free(self.atlas_pixels);
        c.SDL_DestroyTexture(self.saliency_texture);
        c.SDL_DestroyTexture(self.atlas);
    }

    /// The digit whose evidence is shown.
    fn explained(self: *const ActivationsView) usize {
        return self.chosen orelse self.predicted;
    }

    /// Only called while the tab is visible.
    pub fn handleEvent(self: *ActivationsView, event: *const c.SDL_Event, ui: *const Ui) void {
        if (event.type == c.SDL_KEYDOWN and !ui.hasFocus() and event.key.keysym.sym == c.SDLK_c) self.drawing.clear();
        self.drawing.handleEvent(event, canvas_rect);
    }

    /// White for positive values, blue for negative ones, on black.
    fn shade(value: f32, scale: f32) u32 {
        const strength = @min(@abs(value) / @max(scale, 1e-12), 1.0);
        const tint: Color = if (value >= 0) theme.text else theme.class_a;
        const r: u32 = @intFromFloat(@as(f32, @floatFromInt(tint.r)) * strength);
        const g: u32 = @intFromFloat(@as(f32, @floatFromInt(tint.g)) * strength);
        const b: u32 = @intFromFloat(@as(f32, @floatFromInt(tint.b)) * strength);
        return 0xFF000000 | (r << 16) | (g << 8) | b;
    }

    fn shadeColor(value: f32, scale: f32) Color {
        const pixel = shade(value, scale);
        return .{ .r = @truncate(pixel >> 16), .g = @truncate(pixel >> 8), .b = @truncate(pixel) };
    }

    /// Runs the network on the drawing and copies out everything shown.
    fn refresh(self: *ActivationsView) void {
        const net = &(self.session.net orelse {
            self.layer_count = 0;
            return;
        });
        self.seen_version = self.drawing.version;
        self.seen_generation = self.session.generation;

        var total: usize = 0;
        for (net.layers) |layer| total += layer.outputs;
        if (self.values.len != total) {
            self.allocator.free(self.values);
            self.values = self.allocator.alloc(f32, total) catch {
                self.values = &.{};
                self.layer_count = 0;
                return;
            };
        }

        net.forward(&self.drawing.input, 0.0, .Inference);
        if (net.outputSize() == digit_count) @memcpy(&self.probabilities, net.output());
        self.predicted = net.predict();

        // Copy the outputs of every layer, and draw the feature maps.
        var offset: usize = 0;
        var map_index: usize = 0;
        var atlas_x: usize = 0;
        var atlas_y: usize = 0;
        self.layer_count = net.layers.len;
        for (net.layers, 0..) |layer, i| {
            const values = self.values[offset..][0..layer.outputs];
            @memcpy(values, layer.activations);
            var scale: f32 = 0;
            for (values) |value| scale = @max(scale, @abs(value));

            var view: LayerView = .{ .offset = offset, .scale = scale, .first_map = map_index, .map_count = 0 };
            const shape = layer.out_shape;
            const is_maps = layer.kind != .dense and shape.width <= atlas_size and shape.height <= atlas_size;
            if (is_maps) {
                // Each layer starts a new row of the atlas.
                const plane = shape.height * shape.width;
                view.map_count = @min(shape.channels, max_maps_per_layer);
                for (0..view.map_count) |channel| {
                    if (atlas_x + shape.width > atlas_size) {
                        atlas_x = 0;
                        atlas_y += shape.height;
                    }
                    if (atlas_y + shape.height > atlas_size) {
                        view.map_count = channel;
                        break;
                    }
                    self.map_slots[map_index] = .{ .x = @intCast(atlas_x), .y = @intCast(atlas_y) };
                    map_index += 1;
                    for (values[channel * plane ..][0..plane], 0..) |value, p| {
                        const x = atlas_x + p % shape.width;
                        const y = atlas_y + p / shape.width;
                        self.atlas_pixels[y * atlas_size + x] = shade(value, scale);
                    }
                    atlas_x += shape.width;
                }
                atlas_x = 0;
                atlas_y += shape.height;
            }
            self.layers[i] = view;
            offset += layer.outputs;
        }
        _ = c.SDL_UpdateTexture(self.atlas, null, self.atlas_pixels.ptr, atlas_size * @sizeOf(u32));

        self.refreshSaliency(net);
    }

    /// Works out how much each pixel of the drawing contributes to the score
    /// of the explained digit: the gradient of that digit's output (before
    /// softmax) with respect to the pixel, times the pixel's value.
    fn refreshSaliency(self: *ActivationsView, net: *Network) void {
        const digit = self.explained();
        self.seen_explained = digit;

        var pixels: [image_size]u32 = @splat(0xFF000000);
        if (net.outputSize() == digit_count and net.input_size == image_size and !self.drawing.blank) {
            var delta: [digit_count]f32 = @splat(0);
            delta[digit] = 1.0;
            net.computeGradientsFromDelta(&delta);
            var gradient: [image_size]f32 = undefined;
            net.inputGradient(&gradient);

            var contribution: [image_size]f32 = undefined;
            var largest: f32 = 0;
            for (&contribution, gradient, self.drawing.input) |*value, g, x| {
                value.* = g * x;
                largest = @max(largest, @abs(value.*));
            }
            for (&pixels, contribution, self.drawing.input) |*pixel, value, x| {
                // Faint gray ink, tinted by how much it counts.
                const base: f32 = 70.0 * x;
                const strength = if (largest > 0) @abs(value) / largest else 0.0;
                const tint: Color = if (value >= 0) theme.class_b else theme.class_a;
                const r: u32 = @intFromFloat(base + (@as(f32, @floatFromInt(tint.r)) - base) * strength);
                const g: u32 = @intFromFloat(base + (@as(f32, @floatFromInt(tint.g)) - base) * strength);
                const b: u32 = @intFromFloat(base + (@as(f32, @floatFromInt(tint.b)) - base) * strength);
                pixel.* = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }
        _ = c.SDL_UpdateTexture(self.saliency_texture, null, &pixels, side * @sizeOf(u32));
    }

    // ---- drawing ----

    pub fn draw(self: *ActivationsView, ui: *Ui) void {
        if (self.seen_version != self.drawing.version or self.seen_generation != self.session.generation) {
            self.refresh();
        } else if (self.seen_explained != self.explained()) {
            if (self.session.net) |*net| {
                // The gradients need the activations of this drawing.
                net.forward(&self.drawing.input, 0.0, .Inference);
                self.refreshSaliency(net);
            }
        }
        self.drawInputCard(ui);
        self.drawLayersCard(ui);
    }

    fn drawInputCard(self: *ActivationsView, ui: *Ui) void {
        var buffer: [64]u8 = undefined;

        ui.panel(left_card, theme.panel, theme.border);
        ui.headingWithHelp(left_x, 70, "Input", &help.evidence);
        self.drawing.drawCanvas(ui, canvas_rect);
        if (ui.button(clear_id, clear_button_rect, "Clear", .secondary, !self.drawing.blank)) self.drawing.clear();

        const have_model = self.session.net != null and self.layer_count > 0;
        const digit = self.explained();
        const title = std.fmt.bufPrint(&buffer, "Evidence for \"{d}\"", .{digit}) catch "";
        ui.text(left_x, 410, if (have_model) title else "Evidence", .small, theme.text_dim);

        var dst: c.SDL_Rect = .{ .x = saliency_rect.x, .y = saliency_rect.y, .w = saliency_rect.w, .h = saliency_rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.saliency_texture, null, &dst);
        ui.strokeRect(saliency_rect.inset(-1), theme.border);

        // Choose which digit to explain. Clicking the chosen one again goes
        // back to following the prediction.
        for (0..digit_count) |d| {
            const label = std.fmt.bufPrint(&buffer, "{d}", .{d}) catch "";
            const selected = have_model and d == digit;
            if (ui.toggle(digit_id_base + @as(u32, @intCast(d)), digitButtonRect(d), label, selected, have_model)) {
                self.chosen = if (self.chosen == d) null else d;
            }
        }

        ui.fillRect(.{ .x = left_x, .y = 614, .w = 10, .h = 10 }, theme.class_b);
        ui.text(left_x + 16, 610, "ink that speaks for this digit", .small, theme.text_dim);
        ui.fillRect(.{ .x = left_x, .y = 634, .w = 10, .h = 10 }, theme.class_a);
        ui.text(left_x + 16, 630, "ink that speaks against it", .small, theme.text_dim);
        ui.text(
            left_x,
            652,
            if (self.chosen == null) "Showing the predicted digit" else "Click it again to follow the prediction",
            .small,
            theme.text_disabled,
        );
    }

    fn layerTitle(layer: Network.Layer, is_output: bool, buffer: []u8) []const u8 {
        if (is_output) return "Output: the probability of each digit";
        const shape = layer.out_shape;
        return switch (layer.kind) {
            .dense => std.fmt.bufPrint(buffer, "Dense: {d} neurons, {s}", .{ layer.outputs, layer.activation.label() }),
            .conv => std.fmt.bufPrint(buffer, "Convolution: {d} filters of {d} x {d}, {s}, each giving a {d} x {d} map", .{
                shape.channels,           layer.kernel, layer.kernel,
                layer.activation.label(), shape.height, shape.width,
            }),
            .max_pool => std.fmt.bufPrint(buffer, "Max pooling: {d} maps of {d} x {d}", .{ shape.channels, shape.height, shape.width }),
        } catch "";
    }

    fn drawLayersCard(self: *ActivationsView, ui: *Ui) void {
        var buffer: [128]u8 = undefined;

        ui.panel(right_card, theme.panel, theme.border);
        ui.headingWithHelp(layers_area.x, 70, "Layers", &help.layers);

        const net = &(self.session.net orelse {
            ui.textCentered(layers_area, "Train or load a model on the Digits tab", .body, theme.text_disabled);
            return;
        });
        if (self.layer_count != net.layers.len or self.values.len == 0) return;

        if (self.drawing.blank) {
            ui.textRight(right_card.x + right_card.w - 20, 76, "Draw a digit on the left", .small, theme.text_disabled);
        } else if (net.outputSize() == digit_count) {
            const summary = std.fmt.bufPrint(&buffer, "Prediction: {d}  ({d:.1}%)", .{
                self.predicted,
                100.0 * self.probabilities[self.predicted],
            }) catch "";
            ui.textRight(right_card.x + right_card.w - 20, 74, summary, .body, theme.text);
        }

        // Share the height between the layers: feature maps get twice the
        // room of a row of neurons.
        var total_weight: f32 = 0;
        for (net.layers) |layer| total_weight += if (layer.kind == .dense) 1.0 else 2.0;
        const available: f32 = @floatFromInt(layers_area.h);

        var hovered_layer: ?usize = null;
        var hovered_unit: usize = 0;
        var hovered_value: f32 = 0;

        var y: i32 = layers_area.y;
        for (net.layers, 0..) |layer, i| {
            const is_output = i + 1 == net.layers.len;
            const view = self.layers[i];
            const weight: f32 = if (layer.kind == .dense) 1.0 else 2.0;
            const block_height: i32 = @intFromFloat(available * weight / total_weight);
            const content: Rect = .{ .x = layers_area.x, .y = y + 20, .w = layers_area.w, .h = @max(block_height - 28, 4) };
            ui.text(layers_area.x, y, layerTitle(layer, is_output, &buffer), .small, theme.text_dim);
            const values = self.values[view.offset..][0..layer.outputs];

            if (is_output and layer.outputs == digit_count) {
                // One box per digit, brighter the more probable.
                const box_h = @min(content.h, 40);
                for (values, 0..) |value, digit| {
                    const box: Rect = .{ .x = content.x + @as(i32, @intCast(digit)) * 54, .y = content.y, .w = 50, .h = box_h };
                    ui.fillRect(box, shadeColor(value, 1.0));
                    ui.strokeRect(box, if (digit == self.predicted and !self.drawing.blank) theme.accent else theme.border);
                    const label = std.fmt.bufPrint(&buffer, "{d}", .{digit}) catch "";
                    ui.textCentered(box, label, .small, if (value > 0.5) theme.background else theme.text_dim);
                    if (box.contains(ui.mouse_x, ui.mouse_y)) {
                        hovered_layer = i;
                        hovered_unit = digit;
                        hovered_value = value;
                    }
                }
            } else if (view.map_count > 0) {
                // The largest whole-number magnification at which all maps fit.
                const shape = layer.out_shape;
                const map_w: i32 = @intCast(shape.width);
                const map_h: i32 = @intCast(shape.height);
                const count: i32 = @intCast(view.map_count);
                const gap = 3;
                // Small maps may be enlarged more, up to about 64 pixels a side.
                var magnification: i32 = std.math.clamp(@divTrunc(64, @max(map_w, map_h)), 1, 12);
                var columns: i32 = 1;
                while (magnification >= 1) : (magnification -= 1) {
                    columns = @max(@divTrunc(content.w + gap, map_w * magnification + gap), 1);
                    const rows = @divTrunc(count + columns - 1, columns);
                    if (rows * (map_h * magnification + gap) - gap <= content.h) break;
                }
                magnification = @max(magnification, 1);
                columns = @max(@divTrunc(content.w + gap, map_w * magnification + gap), 1);
                const plane = shape.height * shape.width;
                for (0..view.map_count) |channel| {
                    const index: i32 = @intCast(channel);
                    const rect: Rect = .{
                        .x = content.x + @mod(index, columns) * (map_w * magnification + gap),
                        .y = content.y + @divTrunc(index, columns) * (map_h * magnification + gap),
                        .w = map_w * magnification,
                        .h = map_h * magnification,
                    };
                    if (rect.y + rect.h > content.y + content.h) break;
                    const slot = self.map_slots[view.first_map + channel];
                    var src: c.SDL_Rect = .{ .x = slot.x, .y = slot.y, .w = map_w, .h = map_h };
                    var dst: c.SDL_Rect = .{ .x = rect.x, .y = rect.y, .w = rect.w, .h = rect.h };
                    _ = c.SDL_RenderCopy(self.renderer, self.atlas, &src, &dst);
                    if (rect.contains(ui.mouse_x, ui.mouse_y)) {
                        hovered_layer = i;
                        hovered_unit = channel;
                        // Report the strongest response anywhere in the map.
                        hovered_value = 0;
                        for (values[channel * plane ..][0..plane]) |value| {
                            if (@abs(value) > @abs(hovered_value)) hovered_value = value;
                        }
                        ui.strokeRect(rect.inset(-1), theme.text);
                    }
                }
            } else {
                // One square per neuron, as large as fits.
                const count: i32 = @intCast(layer.outputs);
                var cell: i32 = 18;
                var columns: i32 = 1;
                while (cell >= 3) : (cell -= 1) {
                    columns = @max(@divTrunc(content.w, cell + 1), 1);
                    const rows = @divTrunc(count + columns - 1, columns);
                    if (rows * (cell + 1) <= content.h) break;
                }
                cell = @max(cell, 3);
                columns = @max(@divTrunc(content.w, cell + 1), 1);
                for (values, 0..) |value, unit| {
                    const index: i32 = @intCast(unit);
                    const rect: Rect = .{
                        .x = content.x + @mod(index, columns) * (cell + 1),
                        .y = content.y + @divTrunc(index, columns) * (cell + 1),
                        .w = cell,
                        .h = cell,
                    };
                    if (rect.y + rect.h > content.y + content.h) break;
                    ui.fillRect(rect, shadeColor(value, view.scale));
                    if (cell >= 8) ui.strokeRect(rect, theme.control);
                    if (rect.contains(ui.mouse_x, ui.mouse_y)) {
                        hovered_layer = i;
                        hovered_unit = unit;
                        hovered_value = value;
                        ui.strokeRect(rect.inset(-1), theme.text);
                    }
                }
            }
            y += block_height;
        }

        // Details of whatever is under the pointer.
        const info_y = right_card.y + right_card.h - 30;
        if (hovered_layer) |i| {
            const layer = net.layers[i];
            const is_output = i + 1 == net.layers.len;
            const info = if (is_output)
                std.fmt.bufPrint(&buffer, "Digit {d}: probability {d:.1}%", .{ hovered_unit, 100.0 * hovered_value })
            else if (layer.kind == .dense)
                std.fmt.bufPrint(&buffer, "Layer {d}, neuron {d}: output {d:.3}", .{ i + 1, hovered_unit + 1, hovered_value })
            else
                std.fmt.bufPrint(&buffer, "Layer {d}, map {d}: strongest response {d:.3}", .{ i + 1, hovered_unit + 1, hovered_value });
            ui.text(layers_area.x, info_y, info catch "", .small, theme.text);
        } else {
            ui.text(
                layers_area.x,
                info_y,
                "Brighter means a stronger response; blue is negative. Point at a cell for its value.",
                .small,
                theme.text_disabled,
            );
        }
    }
};
