//! Drawing a height field as a relief map: banded colors from low to high,
//! a contour line wherever the band changes, and shading as if lit from the
//! upper left. Used for the loss surfaces.
const std = @import("std");
const Color = @import("color.zig").Color;

/// Number of height bands. A contour line is drawn between neighbouring
/// bands, and every `index_contour_every`-th line is drawn stronger.
pub const bands = 20;
pub const index_contour_every = 4;

/// The colors of a relief map, from low (0) to high (1): water, lowland
/// green, yellow, brown, and pale rock at the top.
pub fn color(t: f32) Color {
    const stops = [_]Color{
        Color.rgb(0x1d4e6b), Color.rgb(0x2f7f6a), Color.rgb(0x7fa65a),
        Color.rgb(0xd6c477), Color.rgb(0xb5814b), Color.rgb(0xe9e2d3),
    };
    const position = std.math.clamp(t, 0.0, 1.0) * @as(f32, stops.len - 1);
    const index: usize = @min(@as(usize, @intFromFloat(position)), stops.len - 2);
    const blend = position - @as(f32, @floatFromInt(index));
    const a = stops[index];
    const b = stops[index + 1];
    return .{
        .r = @intFromFloat(@as(f32, @floatFromInt(a.r)) + (@as(f32, @floatFromInt(b.r)) - @as(f32, @floatFromInt(a.r))) * blend),
        .g = @intFromFloat(@as(f32, @floatFromInt(a.g)) + (@as(f32, @floatFromInt(b.g)) - @as(f32, @floatFromInt(a.g))) * blend),
        .b = @intFromFloat(@as(f32, @floatFromInt(a.b)) + (@as(f32, @floatFromInt(b.b)) - @as(f32, @floatFromInt(a.b))) * blend),
    };
}

/// The band a height from 0 to 1 falls in.
pub fn bandOf(height: f32) u8 {
    return @intFromFloat(std.math.clamp(height * bands, 0.0, bands - 1));
}

/// The color of a band: that of the height at its middle.
pub fn bandColor(band: u8) Color {
    return color((@as(f32, @floatFromInt(band)) + 0.5) / bands);
}

/// `c` made darker or lighter by `factor`.
pub fn shade(c: Color, factor: f32) Color {
    return .{
        .r = @intFromFloat(std.math.clamp(@as(f32, @floatFromInt(c.r)) * factor, 0.0, 255.0)),
        .g = @intFromFloat(std.math.clamp(@as(f32, @floatFromInt(c.g)) * factor, 0.0, 255.0)),
        .b = @intFromFloat(std.math.clamp(@as(f32, @floatFromInt(c.b)) * factor, 0.0, 255.0)),
    };
}

fn argb(c: Color) u32 {
    return 0xFF000000 | (@as(u32, c.r) << 16) | (@as(u32, c.g) << 8) | c.b;
}

/// Draws a contour map into `pixels` (ARGB, `width` x `height`, row by row).
/// `heights` is a `res` x `res` grid of values from 0 to 1, row by row from
/// the top; it is interpolated between grid points. `band_buffer` is working
/// space of the same size as `pixels`.
pub fn renderContours(
    heights: []const f32,
    res: usize,
    pixels: []u32,
    band_buffer: []u8,
    width: usize,
    height: usize,
) void {
    std.debug.assert(heights.len == res * res and res >= 2);
    std.debug.assert(pixels.len == width * height and band_buffer.len == pixels.len);

    // First pass: the band and the shaded color of every pixel.
    const cells: f32 = @floatFromInt(res - 1);
    for (0..height) |py| {
        const gy = @as(f32, @floatFromInt(py)) * cells / @as(f32, @floatFromInt(height - 1));
        const row: usize = @min(@as(usize, @intFromFloat(gy)), res - 2);
        const fy = gy - @as(f32, @floatFromInt(row));
        for (0..width) |px| {
            const gx = @as(f32, @floatFromInt(px)) * cells / @as(f32, @floatFromInt(width - 1));
            const column: usize = @min(@as(usize, @intFromFloat(gx)), res - 2);
            const fx = gx - @as(f32, @floatFromInt(column));

            const h00 = heights[row * res + column];
            const h10 = heights[row * res + column + 1];
            const h01 = heights[(row + 1) * res + column];
            const h11 = heights[(row + 1) * res + column + 1];
            const top = h00 + (h10 - h00) * fx;
            const bottom = h01 + (h11 - h01) * fx;
            const h = top + (bottom - top) * fy;

            // Slopes that rise towards the lower right face the light.
            const slope_x = (h10 - h00) * (1.0 - fy) + (h11 - h01) * fy;
            const slope_y = bottom - top;
            const light = std.math.clamp(1.0 + 0.07 * cells * (slope_x + slope_y), 0.72, 1.22);

            const band = bandOf(h);
            const index = py * width + px;
            band_buffer[index] = band;
            pixels[index] = argb(shade(bandColor(band), light));
        }
    }

    // Second pass: darken the pixels where the band changes.
    for (0..height) |py| {
        for (0..width) |px| {
            const index = py * width + px;
            const band = band_buffer[index];
            const right = if (px + 1 < width) band_buffer[index + 1] else band;
            const below = if (py + 1 < height) band_buffer[index + width] else band;
            if (band == right and band == below) continue;
            const upper = @max(band, @max(right, below));
            const strength: f32 = if (upper % index_contour_every == 0) 0.38 else 0.68;
            const pixel = pixels[index];
            const c: Color = .{ .r = @truncate(pixel >> 16), .g = @truncate(pixel >> 8), .b = @truncate(pixel) };
            pixels[index] = argb(shade(c, strength));
        }
    }
}

/// How brightly the point of a height field at grid point (`row`, `column`)
/// is lit, from 0.55 to 1, by a light from the upper left and above.
/// `relative_height` is the height of the field (the distance between
/// heights 0 and 1) divided by its width.
fn brightnessAt(heights: []const f32, res: usize, relative_height: f32, row: usize, column: usize) f32 {
    const left = heights[row * res + (if (column > 0) column - 1 else column)];
    const right = heights[row * res + @min(column + 1, res - 1)];
    const above = heights[(if (row > 0) row - 1 else row) * res + column];
    const below = heights[@min(row + 1, res - 1) * res + column];
    const columns_apart: f32 = if (column == 0 or column == res - 1) 1 else 2;
    const rows_apart: f32 = if (row == 0 or row == res - 1) 1 else 2;
    const spacing = 1.0 / @as(f32, @floatFromInt(res - 1));
    // How steeply the field rises to the right, and upwards.
    const slope_x = relative_height * (right - left) / (columns_apart * spacing);
    const slope_y = relative_height * (above - below) / (rows_apart * spacing);
    // The direction to the light, and the part of it along the direction
    // the surface faces.
    const to_light = [3]f32{ -0.47, 0.47, 0.75 };
    const length = @sqrt(slope_x * slope_x + slope_y * slope_y + 1.0);
    const facing = (-slope_x * to_light[0] - slope_y * to_light[1] + to_light[2]) / length;
    return std.math.clamp(0.4 + 0.83 * facing, 0.55, 1.0);
}

/// Darkens a picture of a height field (`pixels`, as drawn by
/// `renderContours`) where the field faces away from the light. This is
/// for pictures laid over the field in three dimensions; see `brightnessAt`
/// for `relative_height`.
pub fn illuminate(
    heights: []const f32,
    res: usize,
    relative_height: f32,
    pixels: []u32,
    width: usize,
    height: usize,
) void {
    std.debug.assert(heights.len == res * res and res >= 2);
    std.debug.assert(pixels.len == width * height);

    const cells: f32 = @floatFromInt(res - 1);
    for (0..height) |py| {
        const gy = @as(f32, @floatFromInt(py)) * cells / @as(f32, @floatFromInt(height - 1));
        const row: usize = @min(@as(usize, @intFromFloat(gy)), res - 2);
        const fy = gy - @as(f32, @floatFromInt(row));
        for (0..width) |px| {
            const gx = @as(f32, @floatFromInt(px)) * cells / @as(f32, @floatFromInt(width - 1));
            const column: usize = @min(@as(usize, @intFromFloat(gx)), res - 2);
            const fx = gx - @as(f32, @floatFromInt(column));

            // The brightness is interpolated between the grid points around.
            const upper = brightnessAt(heights, res, relative_height, row, column) * (1.0 - fx) +
                brightnessAt(heights, res, relative_height, row, column + 1) * fx;
            const lower = brightnessAt(heights, res, relative_height, row + 1, column) * (1.0 - fx) +
                brightnessAt(heights, res, relative_height, row + 1, column + 1) * fx;
            const pixel = &pixels[py * width + px];
            const c: Color = .{ .r = @truncate(pixel.* >> 16), .g = @truncate(pixel.* >> 8), .b = @truncate(pixel.*) };
            pixel.* = argb(shade(c, upper * (1.0 - fy) + lower * fy));
        }
    }
}

const testing = std.testing;

test "illuminate leaves level ground alone and darkens slopes that face away from the light" {
    const res = 9;
    const size = 64;
    const white = 0xFFC8C8C8;

    var level: [res * res]f32 = @splat(0.5);
    var pixels: [size * size]u32 = @splat(white);
    illuminate(&level, res, 1.0, &pixels, size, size);
    // Level ground gets nearly the full brightness everywhere.
    for (pixels) |pixel| try testing.expect((pixel & 0xFF) >= 0xC0);

    // A plane rising to the lower right faces the light at the upper left;
    // one rising to the upper left faces away from it.
    var towards: [res * res]f32 = undefined;
    var away: [res * res]f32 = undefined;
    for (0..res) |row| {
        for (0..res) |column| {
            towards[row * res + column] = @as(f32, @floatFromInt(row + column)) / (2 * (res - 1));
            away[row * res + column] = 1.0 - towards[row * res + column];
        }
    }
    var dark: [size * size]u32 = @splat(white);
    var bright: [size * size]u32 = @splat(white);
    illuminate(&away, res, 1.0, &dark, size, size);
    illuminate(&towards, res, 1.0, &bright, size, size);
    // A plane is lit evenly: no pixel differs from its neighbours.
    for (dark, bright) |d, b| {
        try testing.expectEqual(dark[0], d);
        try testing.expectEqual(bright[0], b);
    }
    try testing.expect((dark[0] & 0xFF) < (bright[0] & 0xFF));
}

test "a slope is drawn as bands separated by darker lines" {
    // Height rises from left to right.
    const res = 5;
    var heights: [res * res]f32 = undefined;
    for (0..res) |row| {
        for (0..res) |column| heights[row * res + column] = @as(f32, @floatFromInt(column)) / (res - 1);
    }
    const width = 200;
    const height = 20;
    var pixels: [width * height]u32 = undefined;
    var band_buffer: [width * height]u8 = undefined;
    renderContours(&heights, res, &pixels, &band_buffer, width, height);

    // Every band appears, in order, along a row.
    try testing.expectEqual(@as(u8, 0), band_buffer[0]);
    try testing.expectEqual(@as(u8, bands - 1), band_buffer[width - 1]);
    var changes: usize = 0;
    for (1..width) |x| {
        try testing.expect(band_buffer[x] >= band_buffer[x - 1]);
        if (band_buffer[x] != band_buffer[x - 1]) changes += 1;
    }
    try testing.expectEqual(@as(usize, bands - 1), changes);

    // The pixel just before a change of band is darker than its neighbour.
    for (1..width - 1) |x| {
        if (band_buffer[x] != band_buffer[x + 1]) {
            const line_red = (pixels[x] >> 16) & 0xFF;
            const before_red = (pixels[x - 1] >> 16) & 0xFF;
            if (band_buffer[x - 1] == band_buffer[x]) try testing.expect(line_red < before_red);
        }
    }
}

test "bands and colors cover the whole range" {
    try testing.expectEqual(@as(u8, 0), bandOf(-1.0));
    try testing.expectEqual(@as(u8, 0), bandOf(0.0));
    try testing.expectEqual(@as(u8, bands - 1), bandOf(1.0));
    try testing.expectEqual(@as(u8, bands - 1), bandOf(5.0));
    const low = color(0.0);
    const high = color(1.0);
    try testing.expect(high.r > low.r);
}
