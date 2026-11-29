#ifndef GUI_OPTIONS_H
#define GUI_OPTIONS_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int load_model;      // 1 = load, 0 = train new
    int epochs;
    float learning_rate;
    int draw_digit;      // 1 = a digit was drawn, 0 = no
    int confirmed;       // 1 = OK (Enter pressed), 0 = closed or ESC
    unsigned char digit_image[28*28]; // filled if draw_digit==1
} GuiOptions;

// Return codes of gui_get_user_options.
#define GUI_OK 0
#define GUI_ERR_SDL 1    // SDL / SDL_ttf / window / renderer setup failed
#define GUI_ERR_FONT 2   // no usable TrueType font was found
#define GUI_ERR_DRAW 3   // the drawing window failed

// Return codes of draw_and_get_image.
#define DRAW_OK 0
#define DRAW_CANCELLED 1 // the user pressed Escape or closed the window
#define DRAW_ERROR 2

/**
 * Show the options window and, if requested, the drawing window.
 * If the user cancels the drawing window, draw_digit is set to 0.
 */
int gui_get_user_options(GuiOptions* out_opts);

/**
 * Let the user draw a digit and store it as a 28x28 grayscale image
 * (white digit on black background, like MNIST).
 */
int draw_and_get_image(unsigned char *out_image);

#ifdef __cplusplus
}
#endif

#endif // GUI_OPTIONS_H
