//! The loss curve of a background training run.
const std = @import("std");
const Trainer = @import("../trainer.zig").Trainer;
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

/// Smallest loss the chart can show; keeps the logarithm finite.
const min_plotted_loss: f32 = 1e-4;

/// Draws the loss recorded so far by `trainer` inside `chart_rect`.
pub fn draw(ui: *Ui, chart_rect: Rect, trainer: *const Trainer) void {
    var buffer: [48]u8 = undefined;
    ui.panel(chart_rect, theme.field, theme.border);

    const count = trainer.loss_count.load(.acquire);
    if (count == 0) {
        ui.textCentered(chart_rect, "The loss curve appears here during training", .small, theme.text_disabled);
        return;
    }

    const plot = chart_rect.inset(10);

    // The loss drops steeply at first and then slowly, so it is plotted
    // on a logarithmic scale to keep the later progress visible.
    var max_loss: f32 = 0.0;
    var min_loss: f32 = std.math.floatMax(f32);
    for (trainer.loss_points[0..count]) |*point| {
        const value = @max(point.load(.acquire), min_plotted_loss);
        max_loss = @max(max_loss, value);
        min_loss = @min(min_loss, value);
    }
    const log_top = @log(max_loss * 1.1);
    const log_bottom = @min(@log(min_loss * 0.8), log_top - 1.0);

    // Faint vertical lines at the epoch boundaries.
    const epochs = trainer.epochs;
    if (epochs > 1 and epochs <= 20) {
        for (1..epochs) |epoch| {
            const x = plot.x + @divTrunc(plot.w * @as(i32, @intCast(epoch)), @as(i32, @intCast(epochs)));
            ui.line(x, plot.y, x, plot.y + plot.h, theme.control);
        }
    }

    // The x axis spans the whole run, so the curve grows from left to right.
    const expected = @max(trainer.expectedLossPoints(), 2);
    const x_step = @as(f32, @floatFromInt(plot.w)) / @as(f32, @floatFromInt(expected - 1));
    var previous_x: i32 = 0;
    var previous_y: i32 = 0;
    for (trainer.loss_points[0..count], 0..) |*point, i| {
        const value = @max(point.load(.acquire), min_plotted_loss);
        const height = (@log(value) - log_bottom) / (log_top - log_bottom);
        const x = plot.x + @as(i32, @intFromFloat(x_step * @as(f32, @floatFromInt(i))));
        const y = plot.y + plot.h - @as(i32, @intFromFloat(height * @as(f32, @floatFromInt(plot.h))));
        if (i > 0) {
            ui.line(previous_x, previous_y, x, y, theme.accent);
            ui.line(previous_x, previous_y + 1, x, y + 1, theme.accent);
        }
        previous_x = x;
        previous_y = y;
    }

    const latest = trainer.loss_points[count - 1].load(.acquire);
    const latest_text = std.fmt.bufPrint(&buffer, "latest {d:.4}", .{latest}) catch "";
    ui.textRight(chart_rect.x + chart_rect.w - 10, chart_rect.y + 8, latest_text, .small, theme.text);
    ui.textRight(chart_rect.x + chart_rect.w - 10, chart_rect.y + 26, "log scale", .small, theme.text_dim);

    // The learning rate now, or at the end of the run: shows the schedule at work.
    const rate = trainer.current_rate.load(.acquire);
    const rate_text = std.fmt.bufPrint(&buffer, "rate {d:.[1]}", .{ rate, significantDecimals(rate) }) catch "";
    ui.textRight(chart_rect.x + chart_rect.w - 10, chart_rect.y + 44, rate_text, .small, theme.text_dim);
}

/// The number of decimals that shows three significant digits of `value`.
fn significantDecimals(value: f32) usize {
    if (!(value > 0.0) or !std.math.isFinite(value)) return 0;
    const magnitude = @floor(@log10(value));
    return @intFromFloat(std.math.clamp(2.0 - magnitude, 0.0, 12.0));
}
