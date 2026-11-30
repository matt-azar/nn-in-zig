//! The digit the user is drawing, shared by the tabs that show it: the
//! canvas, the 28x28 image the networks see, and the textures for both.
const std = @import("std");
const c = @import("sdl");
const nn = @import("nn");
const canvas_mod = @import("canvas.zig");
const Canvas = canvas_mod.Canvas;
const preprocess = @import("preprocess.zig");
const ui_mod = @import("ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

pub const image_side = canvas_mod.image_side;
pub const image_size = canvas_mod.image_size;

pub const Drawing = struct {
    allocator: std.mem.Allocator,
    renderer: *c.SDL_Renderer,
    canvas: *Canvas,
    canvas_texture: *c.SDL_Texture,
    preview_texture: *c.SDL_Texture,

    stroking: bool = false,
    last_x: i32 = 0,
    last_y: i32 = 0,

    /// What the networks see: the canvas downscaled to 28x28 and centered,
    /// as pixels and as input values in [0, 1].
    preview: [image_size]u8 = @splat(0),
    input: [image_size]f32 = @splat(0),
    blank: bool = true,
    /// Changes whenever the drawing changes.
    version: u32 = 0,

    pub fn init(allocator: std.mem.Allocator, renderer: *c.SDL_Renderer) !Drawing {
        const canvas_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            canvas_mod.size,
            canvas_mod.size,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(canvas_texture);

        const preview_texture = c.SDL_CreateTexture(
            renderer,
            c.SDL_PIXELFORMAT_ARGB8888,
            c.SDL_TEXTUREACCESS_STREAMING,
            image_side,
            image_side,
        ) orelse return error.SdlFailed;
        errdefer c.SDL_DestroyTexture(preview_texture);

        const canvas = try allocator.create(Canvas);
        canvas.init();

        return .{
            .allocator = allocator,
            .renderer = renderer,
            .canvas = canvas,
            .canvas_texture = canvas_texture,
            .preview_texture = preview_texture,
        };
    }

    pub fn deinit(self: *Drawing) void {
        self.allocator.destroy(self.canvas);
        c.SDL_DestroyTexture(self.preview_texture);
        c.SDL_DestroyTexture(self.canvas_texture);
    }

    pub fn clear(self: *Drawing) void {
        self.canvas.clear();
    }

    /// Ends a stroke in progress, e.g. when the tab showing the canvas is left.
    pub fn stopStroke(self: *Drawing) void {
        self.stroking = false;
    }

    /// Feed every event through this while the canvas is visible at `rect`
    /// (which may be smaller or larger than the canvas itself).
    pub fn handleEvent(self: *Drawing, event: *const c.SDL_Event, rect: Rect) void {
        switch (event.type) {
            c.SDL_MOUSEBUTTONDOWN => if (event.button.button == c.SDL_BUTTON_LEFT and
                rect.contains(event.button.x, event.button.y))
            {
                self.stroking = true;
                self.last_x = toCanvas(event.button.x - rect.x, rect.w);
                self.last_y = toCanvas(event.button.y - rect.y, rect.h);
                self.canvas.stamp(self.last_x, self.last_y);
            },
            c.SDL_MOUSEBUTTONUP => if (event.button.button == c.SDL_BUTTON_LEFT) {
                self.stroking = false;
            },
            c.SDL_MOUSEMOTION => if (self.stroking) {
                const x = toCanvas(event.motion.x - rect.x, rect.w);
                const y = toCanvas(event.motion.y - rect.y, rect.h);
                self.canvas.stroke(self.last_x, self.last_y, x, y);
                self.last_x = x;
                self.last_y = y;
            },
            else => {},
        }
    }

    fn toCanvas(offset: i32, shown_size: i32) i32 {
        return @divTrunc(offset * canvas_mod.size, @max(shown_size, 1));
    }

    /// Call once per frame: brings the textures and the network input up to
    /// date with the canvas.
    pub fn update(self: *Drawing) void {
        if (!self.canvas.dirty) return;
        self.canvas.dirty = false;
        _ = c.SDL_UpdateTexture(self.canvas_texture, null, &self.canvas.pixels, canvas_mod.size * @sizeOf(u32));

        self.canvas.downscale(&self.preview);
        // MNIST digits are centered by their center of mass.
        preprocess.centerByMass(&self.preview);
        nn.normalize(&self.preview, &self.input);
        self.blank = self.canvas.isBlank();

        var pixels: [image_size]u32 = undefined;
        for (self.preview, &pixels) |value, *pixel| {
            const v: u32 = value;
            pixel.* = 0xFF000000 | (v << 16) | (v << 8) | v;
        }
        _ = c.SDL_UpdateTexture(self.preview_texture, null, &pixels, image_side * @sizeOf(u32));
        self.version +%= 1;
    }

    /// Draws the canvas, with a hint while it is empty.
    pub fn drawCanvas(self: *Drawing, ui: *Ui, rect: Rect) void {
        var dst: c.SDL_Rect = .{ .x = rect.x, .y = rect.y, .w = rect.w, .h = rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.canvas_texture, null, &dst);
        ui.strokeRect(rect.inset(-1), theme.border);
        if (self.blank) ui.textCentered(rect, "Draw here with the mouse", .small, theme.text_disabled);
    }

    /// Draws the 28x28 network input.
    pub fn drawPreview(self: *Drawing, ui: *Ui, rect: Rect) void {
        var dst: c.SDL_Rect = .{ .x = rect.x, .y = rect.y, .w = rect.w, .h = rect.h };
        _ = c.SDL_RenderCopy(self.renderer, self.preview_texture, null, &dst);
        ui.strokeRect(rect.inset(-1), theme.border);
    }
};
