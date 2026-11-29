//! Zig wrapper around the SDL2 options/drawing GUI implemented in C.
//! The declarations here must be kept in sync with `gui_options.h`.

pub const GuiOptions = extern struct {
    /// 1 = load, 0 = train new
    load_model: c_int,
    epochs: c_int,
    learning_rate: f32,
    /// 1 = a digit was drawn, 0 = no
    draw_digit: c_int,
    /// 1 = OK (Enter pressed), 0 = closed or ESC
    confirmed: c_int,
    /// filled if draw_digit == 1
    digit_image: [28 * 28]u8,
};

const GUI_OK = 0;
const GUI_ERR_FONT = 2;

extern fn gui_get_user_options(opts: *GuiOptions) c_int;

/// Shows the options window (and the drawing window, if requested) and
/// returns the user's selections.
pub fn getUserOptions() !GuiOptions {
    var opts: GuiOptions = undefined;
    return switch (gui_get_user_options(&opts)) {
        GUI_OK => opts,
        GUI_ERR_FONT => error.FontNotFound,
        else => error.GuiFailed,
    };
}
