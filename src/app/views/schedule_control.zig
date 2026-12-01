//! The control for choosing a learning rate schedule: a button that steps
//! through the schedules and, for those that take a number, a field for it.
const std = @import("std");
const Schedule = @import("../schedule.zig").Schedule;
const ui_mod = @import("../ui.zig");
const Ui = ui_mod.Ui;
const Rect = ui_mod.Rect;
const theme = ui_mod.theme;

const button_width = 140;
const field_width = 68;
pub const height = 34;
/// The space the whole control takes, from the left edge of the button.
pub const width = 250;

const Parameter = struct { field: *ui_mod.TextField, symbol: []const u8 };

pub const ScheduleControl = struct {
    kind: Schedule.Kind = Schedule.default,
    // Each schedule keeps its own number while another one is selected.
    exponential_field: ui_mod.TextField = .init("0.9"),
    inverse_time_field: ui_mod.TextField = .init("0.5"),
    plateau_field: ui_mod.TextField = .init("0.5"),

    fn label(kind: Schedule.Kind) []const u8 {
        return switch (kind) {
            .constant => "Constant",
            .exponential => "Exponential",
            .inverse_time => "Inverse time",
            .cosine => "Cosine",
            .plateau => "On plateau",
        };
    }

    /// The field of the selected schedule and the symbol of its number in
    /// the help text, if it takes one.
    fn parameter(self: *ScheduleControl) ?Parameter {
        return switch (self.kind) {
            .constant, .cosine => null,
            .exponential => .{ .field = &self.exponential_field, .symbol = "γ =" },
            .inverse_time => .{ .field = &self.inverse_time_field, .symbol = "k =" },
            .plateau => .{ .field = &self.plateau_field, .symbol = "γ =" },
        };
    }

    /// Draws the control with its top-left corner at (x, y).
    pub fn draw(self: *ScheduleControl, ui: *Ui, button_id: u32, field_id: u32, x: i32, y: i32, enabled: bool) void {
        const button_rect: Rect = .{ .x = x, .y = y, .w = button_width, .h = height };
        if (ui.button(button_id, button_rect, label(self.kind), .secondary, enabled)) {
            const kinds = std.enums.values(Schedule.Kind);
            self.kind = kinds[(@backingInt(self.kind) + 1) % kinds.len];
        }
        const chosen = self.parameter() orelse return;
        const field_rect: Rect = .{ .x = x + width - field_width, .y = y, .w = field_width, .h = height };
        const symbol_y = y + @divTrunc(height - ui.textHeight(.body), 2);
        ui.textRight(field_rect.x - 8, symbol_y, chosen.symbol, .body, if (enabled) theme.text else theme.text_disabled);
        ui.textField(field_id, field_rect, chosen.field, .decimal, enabled);
    }

    /// The schedule as set, or null if its number is missing or out of
    /// range; `requirement` then says what the number has to be.
    pub fn schedule(self: *ScheduleControl) ?Schedule {
        const value: f32 = if (self.parameter()) |chosen|
            std.fmt.parseFloat(f32, chosen.field.slice()) catch return null
        else
            0.0;
        const result: Schedule = switch (self.kind) {
            .constant => .constant,
            .exponential => .{ .exponential = value },
            .inverse_time => .{ .inverse_time = value },
            .cosine => .cosine,
            .plateau => .{ .plateau = value },
        };
        return if (result.valid()) result else null;
    }

    /// What the number of the selected schedule has to be.
    pub fn requirement(self: *const ScheduleControl) []const u8 {
        return switch (self.kind) {
            .constant, .cosine => "",
            .exponential => "The decay factor must be greater than 0 and at most 1.",
            .inverse_time => "The decay k must be from 0 to 100.",
            .plateau => "The plateau factor must be greater than 0 and less than 1.",
        };
    }
};
