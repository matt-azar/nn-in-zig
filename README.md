# Neural Network in Zig

Written for Zig 0.17.1. Older Zig versions cannot build it; the language and build system changed incompatibly between releases.

The program implements a simple neural network to classify handwritten digits from the MNIST dataset. It includes a primitive GUI for configuring the neural network's training options and it gives the user the option to draw digits in a popup window for classification. Results are printed to the console.

The program was written and tested on Linux. It also builds on Windows (x86_64). I don't know if it will work without modifications on macOS.

## Requirements

-   Zig 0.17.1
-   Linux: SDL2 and SDL2_ttf development libraries (on Debian/Ubuntu: `sudo apt install libsdl2-dev libsdl2-ttf-dev`)
-   Windows: nothing else. The official prebuilt SDL2 and SDL2_ttf libraries are downloaded automatically on the first build, and the DLLs are placed next to the executable in `zig-out\bin`.
-   A TrueType font. DejaVu Sans and Liberation Sans (Linux) and Arial (Windows, macOS) are found automatically in the usual system locations; to use another font, set the `NN_FONT` environment variable to the path of a `.ttf` file.

## Building and running

Open a terminal in the root directory of the project and run:

```bash
zig build run
```

The build defaults to the `fast` release mode, which turns off Zig's runtime safety checks (bounds, overflow). To keep those checks, use:

```bash
zig build run -Doptimize=safe
```

To run the unit tests:

```bash
zig build test
```

### Windows: if the SDL2 download fails

If `zig build run` stops with an error such as `TlsInitializationFailed` while fetching SDL2, Zig could not make the HTTPS connection on your machine. Download the libraries with PowerShell instead, then build again:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch-sdl2-windows.ps1
```

```powershell
zig build run
```

The script puts the libraries in a `deps` folder in the project root (ignored by git), and the build uses them from there.

## Usage

Upon running the program, a GUI window will appear where you can select a few training parameters for the neural network:

-   `1` / `2`: load the pre-trained model, or train a new one.
-   `3` / `4`: draw a digit for classification, or skip drawing.
-   `Tab`: cycle through editing the number of epochs, editing the learning rate, and no field. The number keys only switch options while no field is being edited.
-   `Enter`: confirm. `Esc`: quit.

In the drawing window, draw with the left mouse button, press `C` to clear, `Enter` to classify the digit, or `Esc` to skip.

After each run the program returns to the options window.

The model is loaded from and saved to "mnist_model.bin" in the project root (despite the name, it is a text file with one number per line). Every time you train the model, it will overwrite this file. Training the model takes less than a minute with a reasonable number of epochs (each epoch takes about 2 seconds on my machine).

## Project layout

-   `src/main.zig`: program flow (training, testing, classifying a drawn digit).
-   `src/nn.zig`: the neural network.
-   `src/mnist_loader.zig`: loader for the MNIST files in `raw/`.
-   `src/preprocess.zig`: centering of drawn digits.
-   `src/gui_options.c`, `src/draw_gui.c`: the SDL2 GUI.

## Todo list

-   Improve the GUI. It's currently written in C using SDL2 and is very primitive.
-   Allow the user to modify the neural network architecture (number of layers, number of neurons per layer, activation functions, etc.).
