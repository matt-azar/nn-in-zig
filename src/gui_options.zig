//! Zig wrapper around the SDL2 options/drawing GUI implemented in C.
const c = @cImport({
    @cInclude("gui_options.h");
});

pub const GuiOptions = c.GuiOptions;

/// Shows the options window (and the drawing window, if requested) and
/// returns the user's selections.
pub fn getUserOptions() !GuiOptions {
    var opts: GuiOptions = undefined;
    return switch (c.gui_get_user_options(&opts)) {
        0 => opts,
        c.GUI_ERR_FONT => error.FontNotFound,
        else => error.GuiFailed,
    };
}
