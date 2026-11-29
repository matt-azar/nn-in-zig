#include "gui_options.h"
#include <SDL.h>
#include <SDL_ttf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FONT_SIZE 20

// Which text field has keyboard focus.
enum { FIELD_NONE = 0, FIELD_EPOCHS = 1, FIELD_LEARNING_RATE = 2 };

/**
 * Open a TrueType font. The NN_FONT environment variable takes precedence;
 * otherwise a few common system locations are tried.
 */
static TTF_Font *open_font(void) {
    static const char *const candidates[] = {
        // Debian / Ubuntu
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        // Fedora
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
        // Arch
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        // macOS
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        // Windows
        "C:\\Windows\\Fonts\\arial.ttf",
    };

    const char *override = getenv("NN_FONT");
    if (override && override[0] != '\0') {
        TTF_Font *font = TTF_OpenFont(override, FONT_SIZE);
        if (font)
            return font;
    }
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        TTF_Font *font = TTF_OpenFont(candidates[i], FONT_SIZE);
        if (font)
            return font;
    }
    return NULL;
}

/**
 * @brief Render text on the screen.
 *
 * @param renderer SDL_Renderer to draw the text on.
 * @param font TTF_Font to use for the text.
 * @param text The text string to render.
 * @param x The x position to render the text.
 * @param y The y position to render the text.
 */
static void render_text(SDL_Renderer *renderer, TTF_Font *font,
                        const char *text, int x, int y) {
    if (text[0] == '\0')
        return;
    SDL_Color color = {255, 255, 255, 255};
    SDL_Surface *surface = TTF_RenderText_Solid(font, text, color);
    if (!surface)
        return;
    SDL_Texture *texture = SDL_CreateTextureFromSurface(renderer, surface);
    if (texture) {
        SDL_Rect dst = {x, y, surface->w, surface->h};
        SDL_RenderCopy(renderer, texture, NULL, &dst);
        SDL_DestroyTexture(texture);
    }
    SDL_FreeSurface(surface);
}

/**
 * Append the characters of `text` that are valid for a numeric field to
 * `target`, never writing more than `capacity` bytes (including the
 * terminator). Text input events may contain several (multi-byte) characters.
 */
static void append_numeric(char *target, size_t capacity, const char *text,
                           int allow_decimal_point) {
    size_t len = strlen(target);
    for (const char *p = text; *p != '\0' && len + 1 < capacity; ++p) {
        int is_digit = *p >= '0' && *p <= '9';
        int is_point =
            allow_decimal_point && *p == '.' && strchr(target, '.') == NULL;
        if (is_digit || is_point) {
            target[len++] = *p;
            target[len] = '\0';
        }
    }
}

int gui_get_user_options(GuiOptions *out_opts) {
    // main() is defined in Zig rather than through SDL_main.
    SDL_SetMainReady();
    if (SDL_Init(SDL_INIT_VIDEO) != 0)
        return GUI_ERR_SDL;
    if (TTF_Init() != 0) {
        SDL_Quit();
        return GUI_ERR_SDL;
    }
    SDL_Window *window =
        SDL_CreateWindow("Program Options", SDL_WINDOWPOS_CENTERED,
                         SDL_WINDOWPOS_CENTERED, 800, 400, 0);
    if (!window) {
        TTF_Quit();
        SDL_Quit();
        return GUI_ERR_SDL;
    }
    SDL_Renderer *renderer = SDL_CreateRenderer(window, -1, 0);
    if (!renderer) {
        SDL_DestroyWindow(window);
        TTF_Quit();
        SDL_Quit();
        return GUI_ERR_SDL;
    }
    TTF_Font *font = open_font();
    if (!font) {
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        TTF_Quit();
        SDL_Quit();
        return GUI_ERR_FONT;
    }

    int running = 1;
    int load_model = 0;
    int draw_digit = 1;
    int confirmed = 0;
    char epoch_str[8] = "5";    // Default epochs
    char lr_str[16] = "0.0016"; // Default learning rate
    int input_field = FIELD_NONE;
    SDL_StartTextInput();
    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_QUIT) {
                running = 0;
            } else if (event.type == SDL_KEYDOWN) {
                switch (event.key.keysym.sym) {
                case SDLK_ESCAPE:
                    running = 0;
                    break;
                case SDLK_RETURN:
                case SDLK_KP_ENTER:
                    confirmed = 1;
                    running = 0;
                    break;
                case SDLK_TAB:
                    // none -> epochs -> learning rate -> none
                    input_field = (input_field + 1) % 3;
                    break;
                case SDLK_BACKSPACE:
                    if (input_field != FIELD_NONE) {
                        char *target = (input_field == FIELD_EPOCHS)
                                           ? epoch_str
                                           : lr_str;
                        size_t len = strlen(target);
                        if (len > 0)
                            target[len - 1] = '\0';
                    }
                    break;
                default:
                    break;
                }
            } else if (event.type == SDL_TEXTINPUT) {
                if (input_field == FIELD_EPOCHS) {
                    append_numeric(epoch_str, sizeof(epoch_str),
                                   event.text.text, 0);
                } else if (input_field == FIELD_LEARNING_RATE) {
                    append_numeric(lr_str, sizeof(lr_str), event.text.text, 1);
                } else {
                    // The number keys only toggle options while no text
                    // field is being edited; otherwise typing "10" epochs
                    // would also change the options.
                    switch (event.text.text[0]) {
                    case '1':
                        load_model = 1;
                        break;
                    case '2':
                        load_model = 0;
                        break;
                    case '3':
                        draw_digit = 1;
                        break;
                    case '4':
                        draw_digit = 0;
                        break;
                    default:
                        break;
                    }
                }
            }
        }
        SDL_SetRenderDrawColor(renderer, 30, 30, 30, 255);
        SDL_RenderClear(renderer);
        render_text(renderer, font, "[1] Load Model", 50, 30);
        render_text(renderer, font, load_model ? "[X]" : "[ ]", 10, 30);
        render_text(renderer, font, "[2] Train New", 50, 60);
        render_text(renderer, font, !load_model ? "[X]" : "[ ]", 10, 60);
        render_text(renderer, font, "Epochs:", 50, 110);
        render_text(renderer, font, epoch_str, 140, 110);
        if (input_field == FIELD_EPOCHS)
            render_text(renderer, font, "<- editing", 230, 110);
        render_text(renderer, font, "Learning Rate:", 50, 150);
        render_text(renderer, font, lr_str, 200, 150);
        if (input_field == FIELD_LEARNING_RATE)
            render_text(renderer, font, "<- editing", 380, 150);
        render_text(renderer, font, "[3] Draw Digit", 50, 200);
        render_text(renderer, font, draw_digit ? "[X]" : "[ ]", 10, 200);
        render_text(renderer, font, "[4] Skip Drawing", 50, 230);
        render_text(renderer, font, !draw_digit ? "[X]" : "[ ]", 10, 230);
        render_text(renderer, font,
                    "Tab: edit Epochs / Learning Rate / done editing", 10,
                    310);
        render_text(renderer, font,
                    "1-4: choose options (while not editing a field)", 10,
                    335);
        render_text(renderer, font, "Enter: OK    Esc: quit", 10, 360);
        SDL_RenderPresent(renderer);
        SDL_Delay(16);
    }
    SDL_StopTextInput();

    out_opts->load_model = load_model;
    out_opts->draw_digit = draw_digit;
    out_opts->epochs = atoi(epoch_str);
    out_opts->learning_rate = (float)atof(lr_str);
    out_opts->confirmed = confirmed;
    memset(out_opts->digit_image, 0, sizeof(out_opts->digit_image));

    // Cleanup options GUI before launching draw GUI
    TTF_CloseFont(font);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    TTF_Quit();
    SDL_Quit();

    // Launch draw GUI if requested
    if (confirmed && draw_digit) {
        switch (draw_and_get_image(out_opts->digit_image)) {
        case DRAW_OK:
            break;
        case DRAW_CANCELLED:
            out_opts->draw_digit = 0;
            break;
        default:
            return GUI_ERR_DRAW;
        }
    }

    return GUI_OK;
}
