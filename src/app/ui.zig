//! A small immediate-mode widget layer on top of SDL2: every frame the
//! application calls a function per widget, which both draws it and reports
//! whether it was used.
const std = @import("std");
const c = @import("sdl");

pub const Color = @import("color.zig").Color;
const rich_text = @import("rich_text.zig");

pub const theme = struct {
    pub const background = Color.rgb(0x15171c);
    pub const panel = Color.rgb(0x1f232b);
    pub const border = Color.rgb(0x343a46);
    pub const text = Color.rgb(0xe6e9ef);
    pub const text_dim = Color.rgb(0x9099a8);
    pub const text_disabled = Color.rgb(0x5d6470);
    pub const accent = Color.rgb(0x3d8bfd);
    pub const accent_hover = Color.rgb(0x5a9dff);
    pub const accent_pressed = Color.rgb(0x2f6fd0);
    pub const control = Color.rgb(0x2b303a);
    pub const control_hover = Color.rgb(0x363c48);
    pub const control_pressed = Color.rgb(0x242830);
    pub const danger = Color.rgb(0xd9534f);
    pub const danger_hover = Color.rgb(0xe36a66);
    pub const danger_pressed = Color.rgb(0xb8423f);
    pub const field = Color.rgb(0x14161a);
    pub const success = Color.rgb(0x4cc38a);
    pub const warning = Color.rgb(0xf0a04b);
    pub const track = Color.rgb(0x2b303a);
    pub const selected = Color.rgb(0x25406b);
    /// The two classes of the 2D classifier, and negative / positive weights.
    pub const class_a = Color.rgb(0x3d8bfd);
    pub const class_b = Color.rgb(0xf0843c);
    /// The arrow showing the next training step on a loss surface.
    pub const step = Color.rgb(0xff3d7f);
};

pub const Rect = struct {
    x: i32,
    y: i32,
    w: i32,
    h: i32,

    pub fn contains(self: Rect, px: i32, py: i32) bool {
        return px >= self.x and px < self.x + self.w and py >= self.y and py < self.y + self.h;
    }

    pub fn inset(self: Rect, amount: i32) Rect {
        return .{ .x = self.x + amount, .y = self.y + amount, .w = self.w - 2 * amount, .h = self.h - 2 * amount };
    }

    fn toSdl(self: Rect) c.SDL_Rect {
        return .{ .x = self.x, .y = self.y, .w = self.w, .h = self.h };
    }
};

/// A typeface at a size. The last three are for mathematics; see `rich_text`.
pub const Font = enum(u3) { small, body, heading, display, script, body_italic, script_italic };
const font_count = std.enums.values(Font).len;
const font_pixel_sizes = [font_count]c_int{ 13, 16, 22, 34, 12, 16, 12 };
const font_is_italic = [font_count]bool{ false, false, false, false, false, true, true };

/// How far the ink of ordinary text reaches above and below the baseline.
/// Less than the height of a line, which leaves room for accents.
const Ink = struct { ascent: i32, descent: i32 };

pub const ButtonKind = enum { primary, secondary, danger };

/// Which characters a text field accepts.
pub const Charset = enum {
    /// Digits only.
    integer,
    /// Digits and one decimal point.
    decimal,
    /// A list of layers such as "c8, p, 64": digits, commas, spaces and
    /// the letters c, k and p.
    list,
};

/// Contents of a text field.
pub const TextField = struct {
    buffer: [32]u8 = undefined,
    len: usize = 0,

    pub fn init(initial: []const u8) TextField {
        var field: TextField = .{};
        field.set(initial);
        return field;
    }

    pub fn set(self: *TextField, value: []const u8) void {
        self.len = @min(value.len, self.buffer.len);
        @memcpy(self.buffer[0..self.len], value[0..self.len]);
    }

    pub fn slice(self: *const TextField) []const u8 {
        return self.buffer[0..self.len];
    }
};

/// A link shown under "Further reading" in a help popup.
pub const HelpLink = struct {
    label: []const u8,
    url: []const u8,
};

/// One page of a help popup. If it is too long for the window it is shown
/// as several pages, divided between paragraphs.
pub const HelpPage = struct {
    /// Shown under the topic's title; optional.
    heading: ?[]const u8 = null,
    /// Each paragraph is wrapped to the width of the popup.
    /// It may contain mathematics; see `help.zig` for how that is written.
    paragraphs: []const []const u8,
    links: []const HelpLink = &.{},
};

/// The contents of a help popup: one or more pages.
pub const HelpTopic = struct {
    title: []const u8,
    pages: []const HelpPage,
};

const CachedText = struct {
    key: u64,
    texture: *c.SDL_Texture,
    w: i32,
    h: i32,
    last_used: u64,
};

pub const Ui = struct {
    renderer: *c.SDL_Renderer,
    fonts: [font_count]*c.TTF_Font,
    ink: [font_count]Ink,
    /// The nabla sign at the size of each font, drawn when first needed.
    nabla_textures: [font_count]?*c.SDL_Texture = @splat(null),

    // Mouse state for the current frame.
    mouse_x: i32 = 0,
    mouse_y: i32 = 0,
    mouse_down: bool = false,
    mouse_pressed: bool = false,
    mouse_released: bool = false,
    /// Widget the left button went down on, until the button is released.
    active: ?u32 = null,

    // Keyboard state for the current frame.
    typed: [64]u8 = undefined,
    typed_len: usize = 0,
    backspaces: u32 = 0,
    tab_pressed: bool = false,

    /// Text field that has keyboard focus.
    focus: ?u32 = null,
    focus_claimed: bool = false,
    field_ids: [8]u32 = undefined,
    field_count: usize = 0,

    /// The help popup that is open, if any. While it is open it takes all
    /// input; see `beginModal`.
    help: ?*const HelpTopic = null,
    /// The page shown, and how many there are. A page as written is shown as
    /// several if it does not fit the window, so the count is only known
    /// once the popup has been laid out.
    help_page: usize = 0,
    help_page_count: usize = 1,
    /// Set when a link could not be opened; shown in the popup.
    help_link_failed: bool = false,
    /// The real pointer state, kept while it is hidden from the widgets
    /// underneath the popup.
    saved_mouse_x: i32 = 0,
    saved_mouse_y: i32 = 0,
    saved_mouse_down: bool = false,
    saved_mouse_pressed: bool = false,
    saved_mouse_released: bool = false,

    frame: u64 = 0,
    text_cache: [256]?CachedText = @splat(null),

    /// Opens the fonts from the TrueType file at `font_path`.
    pub fn init(renderer: *c.SDL_Renderer, font_path: [*:0]const u8) !Ui {
        var fonts: [font_count]*c.TTF_Font = undefined;
        var ink: [font_count]Ink = undefined;
        for (font_pixel_sizes, font_is_italic, 0..) |pixel_size, italic, i| {
            fonts[i] = c.TTF_OpenFont(font_path, pixel_size) orelse {
                for (fonts[0..i]) |font| c.TTF_CloseFont(font);
                return error.FontNotFound;
            };
            // The font file has no italics of its own, so the upright
            // letters are slanted.
            if (italic) c.TTF_SetFontStyle(fonts[i], c.TTF_STYLE_ITALIC);
            ink[i] = measureInk(fonts[i]);
        }
        return .{ .renderer = renderer, .fonts = fonts, .ink = ink };
    }

    /// Measures the reach of the tallest and deepest common characters.
    fn measureInk(font: *c.TTF_Font) Ink {
        var ink: Ink = .{ .ascent = 0, .descent = 0 };
        for ("(dp") |character| {
            var min_y: c_int = 0;
            var max_y: c_int = 0;
            if (c.TTF_GlyphMetrics(font, character, null, null, &min_y, &max_y, null) != 0) continue;
            ink.ascent = @max(ink.ascent, max_y);
            ink.descent = @max(ink.descent, -min_y);
        }
        if (ink.ascent == 0) ink = .{ .ascent = c.TTF_FontAscent(font), .descent = -c.TTF_FontDescent(font) };
        return ink;
    }

    pub fn deinit(self: *Ui) void {
        for (&self.text_cache) |*slot| {
            if (slot.*) |entry| c.SDL_DestroyTexture(entry.texture);
            slot.* = null;
        }
        for (self.nabla_textures) |texture| c.SDL_DestroyTexture(texture);
        for (self.fonts) |font| c.TTF_CloseFont(font);
    }

    /// Call once per frame before polling events.
    pub fn beginFrame(self: *Ui) void {
        self.frame += 1;
        self.mouse_pressed = false;
        self.mouse_released = false;
        self.typed_len = 0;
        self.backspaces = 0;
        self.tab_pressed = false;
        self.focus_claimed = false;
        self.field_count = 0;
    }

    /// Feed every SDL event of the frame through this.
    pub fn handleEvent(self: *Ui, event: *const c.SDL_Event) void {
        if (self.help != null) {
            // The popup has the keyboard to itself. Mouse events are
            // recorded as usual and used by the popup when it is drawn.
            if (event.type == c.SDL_KEYDOWN) {
                switch (event.key.keysym.sym) {
                    c.SDLK_ESCAPE => self.help = null,
                    c.SDLK_RIGHT, c.SDLK_PAGEDOWN, c.SDLK_SPACE, c.SDLK_RETURN, c.SDLK_KP_ENTER => {
                        if (self.help_page + 1 < self.help_page_count) self.help_page += 1;
                    },
                    c.SDLK_LEFT, c.SDLK_PAGEUP => {
                        if (self.help_page > 0) self.help_page -= 1;
                    },
                    else => {},
                }
                return;
            }
            if (event.type == c.SDL_TEXTINPUT) return;
        }
        switch (event.type) {
            c.SDL_MOUSEMOTION => {
                self.mouse_x = event.motion.x;
                self.mouse_y = event.motion.y;
            },
            c.SDL_MOUSEBUTTONDOWN => if (event.button.button == c.SDL_BUTTON_LEFT) {
                self.mouse_x = event.button.x;
                self.mouse_y = event.button.y;
                self.mouse_down = true;
                self.mouse_pressed = true;
            },
            c.SDL_MOUSEBUTTONUP => if (event.button.button == c.SDL_BUTTON_LEFT) {
                self.mouse_x = event.button.x;
                self.mouse_y = event.button.y;
                self.mouse_down = false;
                self.mouse_released = true;
            },
            c.SDL_TEXTINPUT => {
                const typed = std.mem.sliceTo(&event.text.text, 0);
                const n = @min(typed.len, self.typed.len - self.typed_len);
                @memcpy(self.typed[self.typed_len..][0..n], typed[0..n]);
                self.typed_len += n;
            },
            c.SDL_KEYDOWN => switch (event.key.keysym.sym) {
                c.SDLK_BACKSPACE => self.backspaces += 1,
                c.SDLK_TAB => self.tab_pressed = true,
                c.SDLK_RETURN, c.SDLK_KP_ENTER, c.SDLK_ESCAPE => self.focus = null,
                else => {},
            },
            else => {},
        }
    }

    /// Call once per frame after all widgets have been drawn.
    pub fn endFrame(self: *Ui) void {
        // Clicking anywhere that is not a text field removes keyboard focus.
        if (self.mouse_pressed and !self.focus_claimed) self.focus = null;
        if (self.mouse_released) self.active = null;

        // Tab moves the focus to the next text field.
        if (self.tab_pressed and self.field_count > 0) {
            var next: usize = 0;
            if (self.focus) |focused| {
                for (self.field_ids[0..self.field_count], 0..) |id, i| {
                    if (id == focused) next = (i + 1) % self.field_count;
                }
            }
            self.focus = self.field_ids[next];
        }
    }

    pub fn typedText(self: *const Ui) []const u8 {
        return self.typed[0..self.typed_len];
    }

    pub fn hasFocus(self: *const Ui) bool {
        return self.focus != null;
    }

    // ---- drawing primitives ----

    fn setColor(self: *Ui, color: Color) void {
        _ = c.SDL_SetRenderDrawColor(self.renderer, color.r, color.g, color.b, color.a);
    }

    pub fn clear(self: *Ui, color: Color) void {
        self.setColor(color);
        _ = c.SDL_RenderClear(self.renderer);
    }

    pub fn fillRect(self: *Ui, rect: Rect, color: Color) void {
        self.setColor(color);
        var sdl_rect = rect.toSdl();
        _ = c.SDL_RenderFillRect(self.renderer, &sdl_rect);
    }

    pub fn strokeRect(self: *Ui, rect: Rect, color: Color) void {
        self.setColor(color);
        var sdl_rect = rect.toSdl();
        _ = c.SDL_RenderDrawRect(self.renderer, &sdl_rect);
    }

    pub fn line(self: *Ui, x0: i32, y0: i32, x1: i32, y1: i32, color: Color) void {
        self.setColor(color);
        _ = c.SDL_RenderDrawLine(self.renderer, x0, y0, x1, y1);
    }

    /// The dark underside of a line, which keeps it visible on any
    /// background. Draw the undersides of all pieces of a line first, then
    /// their tops with `lineTop`, so that no piece covers another.
    pub fn lineUnderside(self: *Ui, x0: i32, y0: i32, x1: i32, y1: i32) void {
        const offsets = [_][2]i32{ .{ -1, 0 }, .{ 1, 0 }, .{ 0, -1 }, .{ 0, 2 }, .{ -1, 1 }, .{ 1, 1 } };
        for (offsets) |offset| {
            self.line(x0 + offset[0], y0 + offset[1], x1 + offset[0], y1 + offset[1], theme.background);
        }
    }

    /// The colored top of a line whose underside was drawn with `lineUnderside`.
    pub fn lineTop(self: *Ui, x0: i32, y0: i32, x1: i32, y1: i32, color: Color) void {
        self.line(x0, y0, x1, y1, color);
        self.line(x0, y0 + 1, x1, y1 + 1, color);
    }

    /// Draws an outlined arrow from `from` along (dx, dy), in pixels. An
    /// arrow too short to see is drawn longer and a very long one shorter;
    /// returns the factor by which its length was changed (1 if not at all,
    /// and also if there is nothing to draw).
    pub fn arrow(self: *Ui, from: [2]i32, dx_in: f32, dy_in: f32, color: Color) f32 {
        var dx = dx_in;
        var dy = dy_in;
        const length = @sqrt(dx * dx + dy * dy);
        if (!(length > 1e-9) or !std.math.isFinite(length)) return 1.0;

        const min_length = 26.0;
        const max_length = 150.0;
        const shown = std.math.clamp(length, min_length, max_length);
        const factor = shown / length;
        dx *= factor;
        dy *= factor;
        const tip = [2]i32{ from[0] + @as(i32, @intFromFloat(dx)), from[1] + @as(i32, @intFromFloat(dy)) };

        // The head: two short lines swept back from the tip.
        const head = 10.0;
        const ux = dx / shown;
        const uy = dy / shown;
        const cos: f32 = 0.88;
        const sin: f32 = 0.47;
        var barbs: [2][2]i32 = undefined;
        for ([_]f32{ sin, -sin }, &barbs) |side, *barb| {
            const bx = -(ux * cos - uy * side) * head;
            const by = -(ux * side + uy * cos) * head;
            barb.* = .{ tip[0] + @as(i32, @intFromFloat(bx)), tip[1] + @as(i32, @intFromFloat(by)) };
        }

        self.lineUnderside(from[0], from[1], tip[0], tip[1]);
        for (barbs) |barb| self.lineUnderside(tip[0], tip[1], barb[0], barb[1]);
        self.lineTop(from[0], from[1], tip[0], tip[1], color);
        for (barbs) |barb| self.lineTop(tip[0], tip[1], barb[0], barb[1], color);
        return factor;
    }

    /// The space the name of a landmark takes up beside its dot.
    pub fn landmarkNameWidth(self: *Ui, name: []const u8) i32 {
        return 7 + self.textWidth(name, .small) + 6;
    }

    /// Marks a place with a dot and its name beside it, on the side given,
    /// readable on any background.
    pub fn landmark(self: *Ui, x: i32, y: i32, name: []const u8, side: enum { left, right }) void {
        self.fillRect(.{ .x = x - 4, .y = y - 4, .w = 9, .h = 9 }, theme.background);
        self.fillRect(.{ .x = x - 2, .y = y - 2, .w = 5, .h = 5 }, theme.text);
        const width = self.textWidth(name, .small);
        const height = self.textHeight(.small);
        const left = switch (side) {
            .left => x - self.landmarkNameWidth(name),
            .right => x + 7,
        };
        self.fillRect(.{ .x = left, .y = y - @divTrunc(height, 2) - 1, .w = width + 6, .h = height + 2 }, theme.background);
        self.text(left + 3, y - @divTrunc(height, 2), name, .small, theme.text);
    }

    /// A filled rectangle with a one pixel border.
    pub fn panel(self: *Ui, rect: Rect, fill: Color, border: Color) void {
        self.fillRect(rect, fill);
        self.strokeRect(rect, border);
    }

    // ---- text ----

    fn lookupText(self: *Ui, str: []const u8, font: Font) ?CachedText {
        if (str.len == 0) return null;

        var hasher = std.hash.Wyhash.init(@backingInt(font));
        hasher.update(str);
        const key = hasher.final();

        var oldest: usize = 0;
        var oldest_used: u64 = std.math.maxInt(u64);
        for (&self.text_cache, 0..) |*slot, i| {
            if (slot.*) |*entry| {
                if (entry.key == key) {
                    entry.last_used = self.frame;
                    return entry.*;
                }
                if (entry.last_used < oldest_used) {
                    oldest_used = entry.last_used;
                    oldest = i;
                }
            } else if (oldest_used != 0) {
                // Prefer an empty slot over evicting.
                oldest_used = 0;
                oldest = i;
            }
        }

        var buffer: [256]u8 = undefined;
        const n = @min(str.len, buffer.len - 1);
        @memcpy(buffer[0..n], str[0..n]);
        buffer[n] = 0;

        // Rendered in white; the color is applied when drawing.
        const white: c.SDL_Color = .{ .r = 255, .g = 255, .b = 255, .a = 255 };
        const surface = c.TTF_RenderUTF8_Blended(self.fonts[@backingInt(font)], &buffer, white) orelse return null;
        defer c.SDL_FreeSurface(surface);
        const texture = c.SDL_CreateTextureFromSurface(self.renderer, surface) orelse return null;

        if (self.text_cache[oldest]) |evicted| c.SDL_DestroyTexture(evicted.texture);
        const entry: CachedText = .{
            .key = key,
            .texture = texture,
            .w = surface.*.w,
            .h = surface.*.h,
            .last_used = self.frame,
        };
        self.text_cache[oldest] = entry;
        return entry;
    }

    pub fn textWidth(self: *Ui, str: []const u8, font: Font) i32 {
        const entry = self.lookupText(str, font) orelse return 0;
        return entry.w;
    }

    /// The width of `str` without drawing or caching it.
    pub fn measure(self: *Ui, str: []const u8, font: Font) i32 {
        if (str.len == 0) return 0;
        var buffer: [256]u8 = undefined;
        const n = @min(str.len, buffer.len - 1);
        @memcpy(buffer[0..n], str[0..n]);
        buffer[n] = 0;
        var width: c_int = 0;
        var height: c_int = 0;
        if (c.TTF_SizeUTF8(self.fonts[@backingInt(font)], &buffer, &width, &height) != 0) return 0;
        return width;
    }

    pub fn textHeight(self: *Ui, font: Font) i32 {
        return c.TTF_FontHeight(self.fonts[@backingInt(font)]);
    }

    /// The distance from the top of a line of text to its baseline.
    pub fn fontAscent(self: *const Ui, font: Font) i32 {
        return c.TTF_FontAscent(self.fonts[@backingInt(font)]);
    }

    /// The distance from the baseline to the bottom of a line of text.
    pub fn fontDescent(self: *const Ui, font: Font) i32 {
        return -c.TTF_FontDescent(self.fonts[@backingInt(font)]);
    }

    /// How far the ink of ordinary text reaches above the baseline.
    pub fn inkAscent(self: *const Ui, font: Font) i32 {
        return self.ink[@backingInt(font)].ascent;
    }

    /// How far the ink of ordinary text reaches below the baseline.
    pub fn inkDescent(self: *const Ui, font: Font) i32 {
        return self.ink[@backingInt(font)].descent;
    }

    pub fn fontPixelSize(_: *const Ui, font: Font) i32 {
        return font_pixel_sizes[@backingInt(font)];
    }

    /// Draws text with its top-left corner at (x, y).
    pub fn text(self: *Ui, x: i32, y: i32, str: []const u8, font: Font, color: Color) void {
        const entry = self.lookupText(str, font) orelse return;
        _ = c.SDL_SetTextureColorMod(entry.texture, color.r, color.g, color.b);
        var dst: c.SDL_Rect = .{ .x = x, .y = y, .w = entry.w, .h = entry.h };
        _ = c.SDL_RenderCopy(self.renderer, entry.texture, null, &dst);
    }

    /// The width and height of the nabla sign that goes with `font`.
    fn nablaSize(font: Font) struct { w: i32, h: i32 } {
        const pixel_size: f32 = @floatFromInt(font_pixel_sizes[@backingInt(font)]);
        return .{ .w = @intFromFloat(@round(pixel_size * 0.78)), .h = @intFromFloat(@round(pixel_size * 0.73)) };
    }

    /// Draws the nabla sign (the gradient operator: a triangle standing on
    /// its point) on the baseline at `x`, if `color` is given, and returns
    /// the space it takes. It is drawn here and not taken from the font,
    /// because common fonts, Segoe UI among them, do not have it.
    pub fn nabla(self: *Ui, x: i32, baseline: i32, font: Font, color: ?Color) i32 {
        const size = nablaSize(font);
        const side_gap = 1;
        if (color) |ink_color| {
            if (self.nablaTexture(font)) |texture| {
                _ = c.SDL_SetTextureColorMod(texture, ink_color.r, ink_color.g, ink_color.b);
                var dst: c.SDL_Rect = .{ .x = x + side_gap, .y = baseline - size.h, .w = size.w, .h = size.h };
                _ = c.SDL_RenderCopy(self.renderer, texture, null, &dst);
            }
        }
        return size.w + 2 * side_gap;
    }

    fn nablaTexture(self: *Ui, font: Font) ?*c.SDL_Texture {
        const slot = &self.nabla_textures[@backingInt(font)];
        if (slot.*) |texture| return texture;

        const size = nablaSize(font);
        const surface = c.SDL_CreateRGBSurfaceWithFormat(0, size.w, size.h, 32, c.SDL_PIXELFORMAT_ARGB8888) orelse return null;
        defer c.SDL_FreeSurface(surface);

        // The outline of a triangle with its base at the top, with smooth
        // edges: each pixel is as opaque as the share of it the outline covers.
        const width: f32 = @floatFromInt(size.w);
        const height: f32 = @floatFromInt(size.h);
        const stroke = @as(f32, @floatFromInt(font_pixel_sizes[@backingInt(font)])) / 10.0;
        const side_length = @sqrt(height * height + 0.25 * width * width);
        const samples = 4;
        const pixels: [*]u8 = @ptrCast(surface.*.pixels orelse return null);
        const pitch: usize = @intCast(surface.*.pitch);
        for (0..@intCast(size.h)) |row| {
            const row_pixels: [*]u32 = @ptrCast(@alignCast(pixels + row * pitch));
            for (0..@intCast(size.w)) |column| {
                var covered: u32 = 0;
                for (0..samples) |sub_row| {
                    for (0..samples) |sub_column| {
                        const px = @as(f32, @floatFromInt(column)) + (@as(f32, @floatFromInt(sub_column)) + 0.5) / samples;
                        const py = @as(f32, @floatFromInt(row)) + (@as(f32, @floatFromInt(sub_row)) + 0.5) / samples;
                        // Distances to the left and right sides; negative outside.
                        const from_left = (height * px - 0.5 * width * py) / side_length;
                        const from_right = (height * (width - px) - 0.5 * width * py) / side_length;
                        const depth = @min(py, from_left, from_right);
                        // The left side is drawn heavier, as in print.
                        const on_outline = py < stroke or from_left < 1.5 * stroke or from_right < 0.8 * stroke;
                        if (depth >= 0.0 and on_outline) covered += 1;
                    }
                }
                const alpha: u32 = covered * 255 / (samples * samples);
                row_pixels[column] = (alpha << 24) | 0x00ffffff;
            }
        }

        const texture = c.SDL_CreateTextureFromSurface(self.renderer, surface) orelse return null;
        _ = c.SDL_SetTextureBlendMode(texture, c.SDL_BLENDMODE_BLEND);
        slot.* = texture;
        return texture;
    }

    /// Draws text with its top-right corner at (right, y).
    pub fn textRight(self: *Ui, right: i32, y: i32, str: []const u8, font: Font, color: Color) void {
        self.text(right - self.textWidth(str, font), y, str, font, color);
    }

    /// Draws text centered in `rect`.
    pub fn textCentered(self: *Ui, rect: Rect, str: []const u8, font: Font, color: Color) void {
        const entry = self.lookupText(str, font) orelse return;
        self.text(
            rect.x + @divTrunc(rect.w - entry.w, 2),
            rect.y + @divTrunc(rect.h - entry.h, 2),
            str,
            font,
            color,
        );
    }

    // ---- widgets ----

    /// Returns true in the frame the button is clicked (pressed and released
    /// while the pointer is over it).
    pub fn button(self: *Ui, id: u32, rect: Rect, label: []const u8, kind: ButtonKind, enabled: bool) bool {
        const hovered = enabled and rect.contains(self.mouse_x, self.mouse_y);
        if (hovered and self.mouse_pressed) self.active = id;
        const pressed = hovered and self.mouse_down and self.active == id;
        const clicked = hovered and self.mouse_released and self.active == id;

        const fill = if (!enabled) theme.control_pressed else switch (kind) {
            .primary => if (pressed) theme.accent_pressed else if (hovered) theme.accent_hover else theme.accent,
            .secondary => if (pressed) theme.control_pressed else if (hovered) theme.control_hover else theme.control,
            .danger => if (pressed) theme.danger_pressed else if (hovered) theme.danger_hover else theme.danger,
        };
        self.fillRect(rect, fill);
        if (kind == .secondary or !enabled) self.strokeRect(rect, theme.border);
        self.textCentered(rect, label, .body, if (enabled) theme.text else theme.text_disabled);
        return clicked;
    }

    /// A single-line field that accepts the characters of `charset`.
    /// Click it or press Tab to give it keyboard focus.
    pub fn textField(self: *Ui, id: u32, rect: Rect, field: *TextField, charset: Charset, enabled: bool) void {
        if (enabled and self.field_count < self.field_ids.len) {
            self.field_ids[self.field_count] = id;
            self.field_count += 1;
        }
        if (!enabled and self.focus == id) self.focus = null;

        const hovered = enabled and rect.contains(self.mouse_x, self.mouse_y);
        if (hovered and self.mouse_pressed) {
            self.focus = id;
            self.focus_claimed = true;
        }
        const focused = self.focus == id;

        if (focused) {
            var remaining = self.backspaces;
            while (remaining > 0 and field.len > 0) : (remaining -= 1) field.len -= 1;
            for (self.typedText()) |char| {
                if (field.len >= field.buffer.len - 1) break;
                const accepted = switch (char) {
                    '0'...'9' => true,
                    '.' => charset == .decimal and std.mem.indexOfScalar(u8, field.slice(), '.') == null,
                    ',', ' ', 'c', 'k', 'p' => charset == .list,
                    else => false,
                };
                if (accepted) {
                    field.buffer[field.len] = char;
                    field.len += 1;
                }
            }
        }

        self.fillRect(rect, theme.field);
        self.strokeRect(rect, if (focused) theme.accent else if (hovered) theme.text_dim else theme.border);
        const text_y = rect.y + @divTrunc(rect.h - self.textHeight(.body), 2);
        self.text(rect.x + 10, text_y, field.slice(), .body, if (enabled) theme.text else theme.text_disabled);

        // Blinking caret.
        if (focused and (self.frame / 30) % 2 == 0) {
            const caret_x = rect.x + 11 + self.textWidth(field.slice(), .body);
            self.line(caret_x, rect.y + 7, caret_x, rect.y + rect.h - 8, theme.text);
        }
    }

    /// A button that is drawn highlighted while `selected`; used for choosing
    /// one of a few options. Returns true in the frame it is clicked.
    pub fn toggle(self: *Ui, id: u32, rect: Rect, label: []const u8, selected: bool, enabled: bool) bool {
        const hovered = enabled and rect.contains(self.mouse_x, self.mouse_y);
        if (hovered and self.mouse_pressed) self.active = id;
        const pressed = hovered and self.mouse_down and self.active == id;
        const clicked = hovered and self.mouse_released and self.active == id;

        const fill = if (selected)
            theme.selected
        else if (pressed or !enabled)
            theme.control_pressed
        else if (hovered)
            theme.control_hover
        else
            theme.control;
        self.fillRect(rect, fill);
        self.strokeRect(rect, if (selected) theme.accent else theme.border);
        self.textCentered(rect, label, .body, if (enabled or selected) theme.text else theme.text_disabled);
        return clicked;
    }

    /// A tab in a tab bar. Returns true in the frame it is clicked.
    pub fn tab(self: *Ui, id: u32, rect: Rect, label: []const u8, selected: bool) bool {
        const hovered = rect.contains(self.mouse_x, self.mouse_y);
        if (hovered and self.mouse_pressed) self.active = id;
        const clicked = hovered and self.mouse_released and self.active == id;

        if (hovered and !selected) self.fillRect(rect, theme.panel);
        self.textCentered(rect, label, .body, if (selected) theme.text else theme.text_dim);
        if (selected) {
            self.fillRect(.{ .x = rect.x, .y = rect.y + rect.h - 3, .w = rect.w, .h = 3 }, theme.accent);
        }
        return clicked;
    }

    // ---- help ----

    /// A small "?" that opens the help popup for `topic` when clicked.
    /// Drawn dim so that it stays out of the way.
    pub fn helpIcon(self: *Ui, x: i32, y: i32, topic: *const HelpTopic) void {
        const rect: Rect = .{ .x = x, .y = y, .w = 16, .h = 16 };
        const hovered = rect.inset(-3).contains(self.mouse_x, self.mouse_y);
        self.strokeRect(rect, if (hovered) theme.text_dim else theme.border);
        self.textCentered(rect, "?", .small, if (hovered) theme.text else theme.text_disabled);
        if (hovered and self.mouse_pressed) {
            self.help = topic;
            self.help_page = 0;
            self.help_page_count = 1;
            self.help_link_failed = false;
            self.focus = null;
            self.focus_claimed = true;
        }
    }

    /// Draws a heading followed by a help icon.
    pub fn headingWithHelp(self: *Ui, x: i32, y: i32, title: []const u8, topic: *const HelpTopic) void {
        self.text(x, y, title, .heading, theme.text);
        self.helpIcon(x + self.textWidth(title, .heading) + 10, y + 7, topic);
    }

    /// Draws a label followed by a help icon.
    pub fn labelWithHelp(self: *Ui, x: i32, y: i32, label: []const u8, font: Font, color: Color, topic: *const HelpTopic) void {
        self.text(x, y, label, font, color);
        const offset: i32 = if (font == .small) 0 else 2;
        self.helpIcon(x + self.textWidth(label, font) + 8, y + offset, topic);
    }

    /// Whether a popup is open and has the input to itself.
    pub fn modalOpen(self: *const Ui) bool {
        return self.help != null;
    }

    /// Call before drawing what lies underneath an open popup: hides the
    /// pointer from those widgets so that they neither highlight nor react.
    pub fn beginModal(self: *Ui) void {
        self.saved_mouse_x = self.mouse_x;
        self.saved_mouse_y = self.mouse_y;
        self.saved_mouse_down = self.mouse_down;
        self.saved_mouse_pressed = self.mouse_pressed;
        self.saved_mouse_released = self.mouse_released;
        self.mouse_x = -10000;
        self.mouse_y = -10000;
        self.mouse_down = false;
        self.mouse_pressed = false;
        self.mouse_released = false;
        self.typed_len = 0;
        self.backspaces = 0;
        self.tab_pressed = false;
    }

    const help_previous_id = 990;
    const help_next_id = 991;
    const help_padding = 24;
    const help_paragraph_gap = 10;
    const help_footer_height = 44;

    /// A page as it is shown: a page as written, or one part of it if the
    /// whole does not fit the window.
    const HelpSheet = struct {
        /// Index of the written page in its topic.
        source: usize,
        /// The paragraphs of the written page that are on this sheet.
        first_paragraph: usize,
        paragraph_count: usize = 0,
        /// Whether the links of the written page are on this sheet.
        has_links: bool = false,
        /// Whether an earlier sheet holds the start of the written page.
        continued: bool,
        /// The height of everything on the sheet below the title.
        height: i32,
    };
    const max_help_sheets = 64;

    fn helpHeadingHeight(self: *Ui, page: HelpPage) i32 {
        return if (page.heading != null) self.textHeight(.body) + 10 else 0;
    }

    /// Divides the pages of `topic` into sheets no taller than `max_height`,
    /// starting a new sheet between paragraphs wherever one is full. How
    /// much fits depends on the font, which differs between computers.
    fn helpSheets(self: *Ui, topic: *const HelpTopic, inner: i32, max_height: i32, buffer: *[max_help_sheets]HelpSheet) []const HelpSheet {
        var count: usize = 0;
        for (topic.pages, 0..) |page, source| {
            const heading_height = self.helpHeadingHeight(page);
            var sheet: HelpSheet = .{ .source = source, .first_paragraph = 0, .continued = false, .height = heading_height };
            for (page.paragraphs, 0..) |paragraph, i| {
                const height = self.wrapped(paragraph, inner, 0, 0, 0, false) + help_paragraph_gap;
                if (sheet.paragraph_count > 0 and sheet.height + height > max_height) {
                    if (count < buffer.len - 1) {
                        buffer[count] = sheet;
                        count += 1;
                    }
                    sheet = .{ .source = source, .first_paragraph = i, .continued = true, .height = heading_height };
                }
                sheet.paragraph_count += 1;
                sheet.height += height;
            }
            if (page.links.len > 0) {
                const height = 6 + self.textHeight(.small) + 6 + @as(i32, @intCast(page.links.len)) * (self.textHeight(.body) + 4);
                if (sheet.paragraph_count > 0 and sheet.height + height > max_height) {
                    if (count < buffer.len - 1) {
                        buffer[count] = sheet;
                        count += 1;
                    }
                    sheet = .{ .source = source, .first_paragraph = page.paragraphs.len, .continued = true, .height = heading_height };
                }
                sheet.has_links = true;
                sheet.height += height;
            }
            if (count < buffer.len) {
                buffer[count] = sheet;
                count += 1;
            }
        }
        return buffer[0..count];
    }

    /// Opens `url` in the user's web browser.
    fn openLink(self: *Ui, url: []const u8) void {
        var buffer: [512]u8 = undefined;
        if (url.len >= buffer.len) {
            self.help_link_failed = true;
            return;
        }
        @memcpy(buffer[0..url.len], url);
        buffer[url.len] = 0;
        self.help_link_failed = c.SDL_OpenURL(&buffer) != 0;
    }

    /// Call after drawing what lies underneath: draws the popup on top and
    /// handles its buttons and links.
    pub fn endModal(self: *Ui, window_width: i32, window_height: i32) void {
        self.mouse_x = self.saved_mouse_x;
        self.mouse_y = self.saved_mouse_y;
        self.mouse_down = self.saved_mouse_down;
        self.mouse_pressed = self.saved_mouse_pressed;
        self.mouse_released = self.saved_mouse_released;
        const topic = self.help orelse return;
        if (topic.pages.len == 0) {
            self.help = null;
            return;
        }

        // Dim everything else.
        _ = c.SDL_SetRenderDrawBlendMode(self.renderer, c.SDL_BLENDMODE_BLEND);
        self.fillRect(.{ .x = 0, .y = 0, .w = window_width, .h = window_height }, .{ .r = 0, .g = 0, .b = 0, .a = 150 });
        _ = c.SDL_SetRenderDrawBlendMode(self.renderer, c.SDL_BLENDMODE_NONE);

        const width = @min(700, window_width - 40);
        const inner = width - 2 * help_padding;
        const title_height = self.textHeight(.heading) + 14;

        // Everything around the text of a sheet.
        const frame_height = help_padding + title_height + help_footer_height + help_padding;
        var sheet_buffer: [max_help_sheets]HelpSheet = undefined;
        const sheets = self.helpSheets(topic, inner, window_height - 16 - frame_height, &sheet_buffer);
        self.help_page_count = sheets.len;
        self.help_page = @min(self.help_page, sheets.len - 1);
        const sheet = sheets[self.help_page];
        const page = topic.pages[sheet.source];

        // The popup is as tall as its longest sheet, so that the buttons do
        // not move when the page is turned.
        var body_height: i32 = 0;
        for (sheets) |each| body_height = @max(body_height, each.height);
        const height = @min(frame_height + body_height, window_height - 16);

        const panel_rect: Rect = .{
            .x = @divTrunc(window_width - width, 2),
            .y = @divTrunc(window_height - height, 2),
            .w = width,
            .h = height,
        };
        self.panel(panel_rect, theme.panel, theme.text_dim);

        // A click outside the popup closes it.
        if (self.mouse_pressed and !panel_rect.contains(self.mouse_x, self.mouse_y)) {
            self.help = null;
            return;
        }

        const x = panel_rect.x + help_padding;
        const right = panel_rect.x + width - help_padding;
        const footer_y = panel_rect.y + height - help_padding - 30;
        // Text that does not fit above the footer is not drawn.
        const limit = footer_y - 8;
        var y = panel_rect.y + help_padding;

        self.text(x, y, topic.title, .heading, theme.text);
        if (sheets.len > 1) {
            var buffer: [32]u8 = undefined;
            const position = std.fmt.bufPrint(&buffer, "Page {d} of {d}", .{ self.help_page + 1, sheets.len }) catch "";
            self.textRight(right, y + 8, position, .small, theme.text_dim);
        }
        y += title_height;

        if (page.heading) |heading| {
            var buffer: [160]u8 = undefined;
            const shown = if (sheet.continued) std.fmt.bufPrint(&buffer, "{s} (continued)", .{heading}) catch heading else heading;
            self.text(x, y, shown, .body, theme.accent_hover);
            y += self.helpHeadingHeight(page);
        }
        for (page.paragraphs[sheet.first_paragraph..][0..sheet.paragraph_count]) |paragraph| {
            y += self.wrapped(paragraph, inner, x, y, limit, true) + help_paragraph_gap;
        }

        // Links open in the web browser.
        var hovered_url: ?[]const u8 = null;
        if (sheet.has_links) {
            y += 6;
            if (y + self.textHeight(.small) <= limit) self.text(x, y, "Further reading", .small, theme.text_dim);
            y += self.textHeight(.small) + 6;
            const line_height = self.textHeight(.body) + 4;
            for (page.links) |link| {
                if (y + line_height <= limit) {
                    const link_width = self.measure(link.label, .body);
                    const link_rect: Rect = .{ .x = x, .y = y, .w = link_width, .h = line_height - 2 };
                    const hovered = link_rect.contains(self.mouse_x, self.mouse_y);
                    self.text(x, y, link.label, .body, if (hovered) theme.text else theme.accent_hover);
                    if (hovered) {
                        self.line(x, y + line_height - 4, x + link_width, y + line_height - 4, theme.text);
                        hovered_url = link.url;
                        if (self.mouse_pressed) self.openLink(link.url);
                    }
                }
                y += line_height;
            }
        }

        // Footer: page buttons on the left, a hint or the link's address on the right.
        if (sheets.len > 1) {
            if (self.button(help_previous_id, .{ .x = x, .y = footer_y, .w = 100, .h = 30 }, "Previous", .secondary, self.help_page > 0)) {
                self.help_page -= 1;
            }
            const has_next = self.help_page + 1 < sheets.len;
            if (self.button(help_next_id, .{ .x = x + 108, .y = footer_y, .w = 100, .h = 30 }, "Next", .secondary, has_next)) {
                self.help_page += 1;
            }
        }
        const hint_y = footer_y + 8;
        if (self.help_link_failed) {
            self.textRight(right, hint_y, "Could not open the web browser", .small, theme.warning);
        } else if (hovered_url) |url| {
            self.textRight(right, hint_y, url, .small, theme.text_dim);
        } else {
            self.textRight(right, hint_y, "Esc or a click outside closes this", .small, theme.text_disabled);
        }
    }

    /// An equation on a line of its own starts this far from the left edge.
    const help_equation_indent = 28;
    const help_equation_padding = 3;
    const help_line_spacing = 3;

    /// Lays out `paragraph` in lines of at most `max_width` pixels, drawing
    /// them at (x, y) if `draw_it` is set. Lines that would end below
    /// `limit` are not drawn. Returns the height used. `$...$` encloses
    /// mathematics, and a paragraph that starts with `$$` is one equation.
    fn wrapped(self: *Ui, paragraph: []const u8, max_width: i32, x: i32, y: i32, limit: i32, draw_it: bool) i32 {
        if (std.mem.startsWith(u8, paragraph, "$$")) {
            const equation = std.mem.trim(u8, paragraph[2..], " ");
            const box = rich_text.math(self, equation, .display, 0, 0, null);
            const height = box.ascent + box.descent + 2 * help_equation_padding;
            if (draw_it and y + height <= limit) {
                _ = rich_text.math(self, equation, .display, x + help_equation_indent, y + help_equation_padding + box.ascent, theme.text);
            }
            return height;
        }

        var height: i32 = 0;
        // The line being filled is `paragraph[line_start..line_end]`.
        var line_start: usize = 0;
        var line_end: usize = 0;
        var position: usize = 0;
        while (nextWord(paragraph, &position)) |word| {
            if (line_end > line_start and rich_text.line(self, paragraph[line_start..word.end], 0, 0, null).w > max_width) {
                // The word does not fit: finish the line without it.
                height += self.wrappedLine(paragraph[line_start..line_end], x, y + height, limit, draw_it);
                line_start = word.start;
            } else if (line_end == line_start) {
                line_start = word.start;
            }
            line_end = word.end;
        }
        if (line_end > line_start) height += self.wrappedLine(paragraph[line_start..line_end], x, y + height, limit, draw_it);
        return height;
    }

    /// The next word of `paragraph` at or after `position.*`. Words are
    /// separated by spaces, except that mathematics is never split.
    fn nextWord(paragraph: []const u8, position: *usize) ?struct { start: usize, end: usize } {
        var start = position.*;
        while (start < paragraph.len and paragraph[start] == ' ') start += 1;
        if (start == paragraph.len) return null;
        var end = start;
        var in_math = false;
        while (end < paragraph.len and (in_math or paragraph[end] != ' ')) : (end += 1) {
            if (paragraph[end] == '$') in_math = !in_math;
        }
        position.* = end;
        return .{ .start = start, .end = end };
    }

    /// Draws one line of a paragraph with its top at `y`, if `draw_it` is
    /// set and it ends above `limit`. Returns its height, which is more than
    /// that of plain text if it holds tall mathematics.
    fn wrappedLine(self: *Ui, content: []const u8, x: i32, y: i32, limit: i32, draw_it: bool) i32 {
        const box = rich_text.line(self, content, 0, 0, null);
        const extra_above = box.ascent - self.fontAscent(.body);
        const extra_below = box.descent - self.fontDescent(.body);
        const height = self.textHeight(.body) + help_line_spacing + extra_above + extra_below;
        if (draw_it and y + height <= limit) {
            _ = rich_text.line(self, content, x, y + extra_above + self.fontAscent(.body), theme.text);
        }
        return height;
    }

    /// `fraction` is clamped to [0, 1].
    pub fn progressBar(self: *Ui, rect: Rect, fraction: f32, fill: Color) void {
        self.fillRect(rect, theme.track);
        const clamped = std.math.clamp(fraction, 0.0, 1.0);
        const filled: i32 = @intFromFloat(@as(f32, @floatFromInt(rect.w)) * clamped);
        if (filled > 0) self.fillRect(.{ .x = rect.x, .y = rect.y, .w = filled, .h = rect.h }, fill);
    }
};
