#include "gui_options.h"
#include <SDL.h>
#include <stdlib.h>
#include <string.h>

#define WIN_SIZE 280
#define IMG_SIZE 28
#define SCALE (WIN_SIZE / IMG_SIZE)
// Brush radius in window pixels. A diameter of two image pixels roughly
// matches the stroke width of the MNIST digits.
#define BRUSH_RADIUS SCALE

#define INK 0xFFFFFFFFu
#define BACKGROUND 0xFF000000u

/** Paint a filled circle onto the canvas. */
static void stamp(Uint32 *canvas, int cx, int cy) {
    for (int dy = -BRUSH_RADIUS; dy <= BRUSH_RADIUS; ++dy)
        for (int dx = -BRUSH_RADIUS; dx <= BRUSH_RADIUS; ++dx) {
            if (dx * dx + dy * dy > BRUSH_RADIUS * BRUSH_RADIUS)
                continue;
            int px = cx + dx;
            int py = cy + dy;
            if (px >= 0 && px < WIN_SIZE && py >= 0 && py < WIN_SIZE)
                canvas[py * WIN_SIZE + px] = INK;
        }
}

/**
 * Paint a continuous stroke between two points, so that fast mouse movement
 * does not leave gaps.
 */
static void stroke(Uint32 *canvas, int x0, int y0, int x1, int y1) {
    int dx = abs(x1 - x0);
    int dy = abs(y1 - y0);
    int steps = dx > dy ? dx : dy;
    if (steps == 0) {
        stamp(canvas, x0, y0);
        return;
    }
    for (int i = 0; i <= steps; ++i)
        stamp(canvas, x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps);
}

static void clear(Uint32 *canvas) {
    for (int i = 0; i < WIN_SIZE * WIN_SIZE; ++i)
        canvas[i] = BACKGROUND;
}

int draw_and_get_image(unsigned char *out_image) {
    int result = DRAW_ERROR;
    SDL_Window *window = NULL;
    SDL_Renderer *renderer = NULL;
    SDL_Texture *texture = NULL;
    Uint32 *canvas = NULL;

    // main() is defined in Zig rather than through SDL_main.
    SDL_SetMainReady();
    if (SDL_Init(SDL_INIT_VIDEO) != 0)
        return DRAW_ERROR;

    window = SDL_CreateWindow(
        "Draw a digit - Enter: OK, C: clear, Esc: skip", SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED, WIN_SIZE, WIN_SIZE, 0);
    if (!window)
        goto cleanup;

    renderer = SDL_CreateRenderer(window, -1, 0);
    if (!renderer)
        goto cleanup;

    texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_ARGB8888,
                                SDL_TEXTUREACCESS_STREAMING, WIN_SIZE,
                                WIN_SIZE);
    if (!texture)
        goto cleanup;

    canvas = malloc(WIN_SIZE * WIN_SIZE * sizeof(Uint32));
    if (!canvas)
        goto cleanup;
    clear(canvas);

    int running = 1, drawing = 0, submitted = 0;
    int last_x = 0, last_y = 0;
    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
            case SDL_QUIT:
                running = 0;
                break;
            case SDL_MOUSEBUTTONDOWN:
                if (event.button.button == SDL_BUTTON_LEFT) {
                    drawing = 1;
                    last_x = event.button.x;
                    last_y = event.button.y;
                    stamp(canvas, last_x, last_y);
                }
                break;
            case SDL_MOUSEBUTTONUP:
                if (event.button.button == SDL_BUTTON_LEFT)
                    drawing = 0;
                break;
            case SDL_MOUSEMOTION:
                if (drawing) {
                    stroke(canvas, last_x, last_y, event.motion.x,
                           event.motion.y);
                    last_x = event.motion.x;
                    last_y = event.motion.y;
                }
                break;
            case SDL_KEYDOWN:
                switch (event.key.keysym.sym) {
                case SDLK_RETURN:
                case SDLK_KP_ENTER:
                    submitted = 1;
                    running = 0;
                    break;
                case SDLK_ESCAPE:
                    running = 0;
                    break;
                case SDLK_c:
                    clear(canvas);
                    break;
                default:
                    break;
                }
                break;
            default:
                break;
            }
        }
        SDL_UpdateTexture(texture, NULL, canvas, WIN_SIZE * sizeof(Uint32));
        SDL_RenderClear(renderer);
        SDL_RenderCopy(renderer, texture, NULL, NULL);
        SDL_RenderPresent(renderer);
        SDL_Delay(10);
    }

    if (!submitted) {
        result = DRAW_CANCELLED;
        goto cleanup;
    }

    // Downscale to 28x28 by averaging each SCALE x SCALE block.
    for (int i = 0; i < IMG_SIZE; ++i)
        for (int j = 0; j < IMG_SIZE; ++j) {
            int sum = 0;
            for (int dy = 0; dy < SCALE; ++dy)
                for (int dx = 0; dx < SCALE; ++dx) {
                    int y = i * SCALE + dy;
                    int x = j * SCALE + dx;
                    sum += canvas[y * WIN_SIZE + x] & 0xFF;
                }
            out_image[i * IMG_SIZE + j] = (unsigned char)(sum / (SCALE * SCALE));
        }
    result = DRAW_OK;

cleanup:
    free(canvas);
    if (texture)
        SDL_DestroyTexture(texture);
    if (renderer)
        SDL_DestroyRenderer(renderer);
    if (window)
        SDL_DestroyWindow(window);
    SDL_Quit();
    return result;
}
