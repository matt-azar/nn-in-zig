# Neural Network in Zig

Written for Zig 0.17.1. Older Zig versions cannot build it; the language and build system changed incompatibly between releases.

The program implements a simple neural network to classify handwritten digits from the MNIST dataset. Everything happens in one window: you train or load a model on the left, draw a digit on the right, and the prediction updates as you draw.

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

The window has two halves.

**Model** (left)

-   Set the number of epochs (1 to 100) and the learning rate, then click **Train new model**. Click a field or press `Tab` to edit it; the `-` and `+` buttons step the number of epochs.
-   Training runs in the background. A progress bar and a live loss curve show how it is going, and **Cancel** stops it and keeps the previous model.
-   When training finishes, the accuracy on the 10,000 test images is shown and the model is saved to "mnist_model.bin" in the project root, overwriting the previous one. (Despite the name, it is a text file with one number per line.)
-   **Load saved model** reads that file back. It is also loaded automatically at startup if it exists.

**Draw a digit** (right)

-   Draw with the left mouse button. The bars underneath show the probability the network gives each digit, updated as you draw.
-   "Network input" shows what the network actually sees: the drawing scaled down to 28 x 28 pixels and centered like the MNIST digits.
-   **Clear**, or the `C` key, wipes the canvas.

`Esc` closes the program (or, while a field is being edited, stops editing).

Each epoch takes about 2 seconds on my machine.

## Project layout

-   `src/main.zig`: the application window and program flow.
-   `src/ui.zig`: a small widget layer (buttons, number fields, text) on top of SDL2.
-   `src/canvas.zig`: the drawing canvas.
-   `src/trainer.zig`: training, testing and model loading on a background thread.
-   `src/nn.zig`: the neural network.
-   `src/mnist_loader.zig`: loader for the MNIST files in `raw/`.
-   `src/preprocess.zig`: centering of drawn digits.
-   `src/sdl.h`: the SDL2 headers that the build translates to Zig.

## Todo list

-   Allow the user to modify the neural network architecture (number of layers, number of neurons per layer, activation functions, etc.).
