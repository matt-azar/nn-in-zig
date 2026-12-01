//! Typesets text that contains mathematics: superscripts, subscripts and
//! fractions are drawn as such, and variables are set in italics.
//!
//! Mathematics is written in a small subset of TeX:
//!
//!     e^z  e^{−z}        superscript: one character, or a group in braces
//!     w_1  η_{t+1}       subscript, likewise
//!     \frac{1}{1 + e^{−z}}   a fraction
//!     \nabla             the gradient sign, which many fonts lack
//!     {...}              a group; the braces are not drawn
//!
//! Everything else is drawn as written, spaces included. A letter standing
//! alone, and every lowercase Greek letter, is a variable and is set in
//! italics. Two or more letters in a row are a name or a word, such as tanh
//! or "if", and stay upright.
const std = @import("std");
const ui_mod = @import("ui.zig");
const Ui = ui_mod.Ui;
const Font = ui_mod.Font;
const Color = ui_mod.Color;

/// The space a piece of text takes: its width, and how far it reaches above
/// and below the baseline.
pub const Box = struct {
    w: i32 = 0,
    ascent: i32 = 0,
    descent: i32 = 0,

    fn include(self: *Box, other: Box) void {
        self.ascent = @max(self.ascent, other.ascent);
        self.descent = @max(self.descent, other.descent);
    }
};

pub const Style = enum {
    /// An equation on a line of its own.
    display,
    /// Mathematics within a line of text.
    text,
    /// Superscripts, subscripts and the parts of small fractions.
    script,

    fn upright(self: Style) Font {
        return if (self == .script) .script else .body;
    }

    fn italic(self: Style) Font {
        return if (self == .script) .script_italic else .body_italic;
    }

    /// The style of the numerator and denominator of a fraction in this style.
    fn ofFractionParts(self: Style) Style {
        return if (self == .display) .text else .script;
    }
};

/// Lays out one line of text in which `$...$` encloses mathematics, with its
/// left end at `x` and its baseline at `baseline`. Draws it if `color` is
/// given. Returns the space it takes; the height is at least that of a line
/// of plain text.
pub fn line(ui: *Ui, source: []const u8, x: i32, baseline: i32, color: ?Color) Box {
    var box: Box = .{ .ascent = ui.fontAscent(.body), .descent = ui.fontDescent(.body) };
    var segments = std.mem.splitScalar(u8, source, '$');
    var is_math = false;
    while (segments.next()) |segment| : (is_math = !is_math) {
        if (segment.len == 0) continue;
        if (is_math) {
            const part = math(ui, segment, .text, x + box.w, baseline, color);
            box.include(part);
            box.w += part.w;
        } else {
            if (color) |ink| ui.text(x + box.w, baseline - ui.fontAscent(.body), segment, .body, ink);
            box.w += ui.measure(segment, .body);
        }
    }
    return box;
}

/// Lays out mathematics, with its left end at `x` and its baseline at
/// `baseline`. Draws it if `color` is given. Returns the space it takes.
pub fn math(ui: *Ui, source: []const u8, style: Style, x: i32, baseline: i32, color: ?Color) Box {
    var box: Box = .{};
    var i: usize = 0;
    // Where the last superscript or subscript began, so that one of each on
    // the same symbol are placed above one another.
    var script_x: ?i32 = null;
    while (i < source.len) {
        switch (source[i]) {
            '^', '_' => {
                const raised = source[i] == '^';
                const argument = takeArgument(source, i + 1);
                i = argument.end;
                const size = ui.fontPixelSize(style.upright());
                const shift: i32 = if (raised) -@divTrunc(size * 3, 8) else @divTrunc(size * 3, 16);
                const start = script_x orelse x + box.w;
                var part = math(ui, argument.text, .script, start, baseline + shift, color);
                part.ascent -= shift;
                part.descent += shift;
                box.include(part);
                box.w = @max(box.w, start + part.w + 1 - x);
                script_x = if (script_x == null) start else null;
                continue;
            },
            '\\' => {
                var end = i + 1;
                while (end < source.len and std.ascii.isAlphabetic(source[end])) end += 1;
                if (std.mem.eql(u8, source[i + 1 .. end], "frac")) {
                    const numerator = takeArgument(source, end);
                    const denominator = takeArgument(source, numerator.end);
                    i = denominator.end;
                    const part = fraction(ui, numerator.text, denominator.text, style, x + box.w, baseline, color);
                    box.include(part);
                    box.w += part.w;
                } else if (std.mem.eql(u8, source[i + 1 .. end], "nabla")) {
                    // As in TeX, a space that only ends the name is not drawn.
                    i = if (end < source.len and source[end] == ' ') end + 1 else end;
                    const font = style.upright();
                    const width = ui.nabla(x + box.w, baseline, font, color);
                    box.include(.{ .ascent = ui.inkAscent(font), .descent = 0 });
                    box.w += width;
                } else {
                    // Not a command this understands: skip the backslash and
                    // show the name, so that the mistake is seen.
                    i += 1;
                }
            },
            '{' => {
                const group = takeArgument(source, i);
                i = group.end;
                const part = math(ui, group.text, style, x + box.w, baseline, color);
                box.include(part);
                box.w += part.w;
            },
            '}' => i += 1,
            else => {
                const end = std.mem.indexOfAnyPos(u8, source, i, "^_\\{}") orelse source.len;
                const part = symbols(ui, source, i, end, style, x + box.w, baseline, color);
                i = end;
                box.include(part);
                box.w += part.w;
            },
        }
        script_x = null;
    }
    return box;
}

/// What follows `^`, `_` or a command at `start`: the contents of a group in
/// braces, or else one character. `end` is where the text continues after it.
fn takeArgument(source: []const u8, start: usize) struct { text: []const u8, end: usize } {
    if (start >= source.len) return .{ .text = "", .end = source.len };
    if (source[start] != '{') {
        const end = @min(start + characterLength(source[start]), source.len);
        return .{ .text = source[start..end], .end = end };
    }
    var depth: usize = 0;
    for (source[start..], start..) |byte, i| {
        if (byte == '{') depth += 1;
        if (byte == '}') {
            depth -= 1;
            if (depth == 0) return .{ .text = source[start + 1 .. i], .end = i + 1 };
        }
    }
    // The closing brace is missing: take the rest.
    return .{ .text = source[start + 1 ..], .end = source.len };
}

/// The number of bytes of the UTF-8 character that begins with `first`.
fn characterLength(first: u8) usize {
    return std.unicode.utf8ByteSequenceLength(first) catch 1;
}

/// Whether the character at `i` is a variable, to be set in italics.
fn isVariable(source: []const u8, i: usize) bool {
    const byte = source[i];
    if (std.ascii.isAlphabetic(byte)) {
        const after_letter = i > 0 and std.ascii.isAlphabetic(source[i - 1]);
        const before_letter = i + 1 < source.len and std.ascii.isAlphabetic(source[i + 1]);
        return !after_letter and !before_letter;
    }
    const length = characterLength(byte);
    if (length != 2 or i + 2 > source.len) return false;
    const code_point = std.unicode.utf8Decode2(source[i..][0..2].*) catch return false;
    // Lowercase Greek, alpha to omega.
    return code_point >= 0x03b1 and code_point <= 0x03c9;
}

/// Lays out `source[start..end]`, which holds no markup: runs of variables in
/// italics and everything else upright.
fn symbols(ui: *Ui, source: []const u8, start: usize, end: usize, style: Style, x: i32, baseline: i32, color: ?Color) Box {
    var box: Box = .{};
    var run_start = start;
    while (run_start < end) {
        const italic = isVariable(source, run_start);
        var run_end = run_start;
        while (run_end < end and isVariable(source, run_end) == italic) {
            run_end = @min(run_end + characterLength(source[run_end]), end);
        }
        const font = if (italic) style.italic() else style.upright();
        const run = source[run_start..run_end];
        if (color) |ink| ui.text(x + box.w, baseline - ui.fontAscent(font), run, font, ink);
        // Slanting the letters does not change how far apart they stand, and
        // the measured width of slanted text includes the lean of the last
        // letter, so the upright width is the one to advance by.
        box.w += ui.measure(run, style.upright());
        // The top of a slanted letter leans into an upright one that follows.
        if (italic and run_end < source.len and source[run_end] != ' ') box.w += 1;
        box.include(.{ .ascent = ui.inkAscent(font), .descent = ui.inkDescent(font) });
        run_start = run_end;
    }
    return box;
}

/// Lays out a fraction: the numerator above a bar and the denominator below
/// it, both centered.
fn fraction(ui: *Ui, numerator: []const u8, denominator: []const u8, style: Style, x: i32, baseline: i32, color: ?Color) Box {
    const part_style = style.ofFractionParts();
    const top = math(ui, numerator, part_style, 0, 0, null);
    const bottom = math(ui, denominator, part_style, 0, 0, null);

    const margin = 2;
    const overhang = 3;
    const gap: i32 = if (part_style == .script) 2 else 3;
    const bar_width = @max(top.w, bottom.w) + 2 * overhang;
    // The bar is level with the middle of the parentheses beside it.
    const font = style.upright();
    const bar_y = baseline - @divTrunc(ui.inkAscent(font) - ui.inkDescent(font), 2);
    const top_baseline = bar_y - gap - top.descent;
    const bottom_baseline = bar_y + 1 + gap + bottom.ascent;

    if (color) |ink| {
        const left = x + margin;
        ui.fillRect(.{ .x = left, .y = bar_y, .w = bar_width, .h = 1 }, ink);
        _ = math(ui, numerator, part_style, left + @divTrunc(bar_width - top.w, 2), top_baseline, ink);
        _ = math(ui, denominator, part_style, left + @divTrunc(bar_width - bottom.w, 2), bottom_baseline, ink);
    }
    return .{
        .w = bar_width + 2 * margin,
        .ascent = baseline - (top_baseline - top.ascent),
        .descent = bottom_baseline + bottom.descent - baseline,
    };
}
