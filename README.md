# Neural Network in Zig

Written for Zig 0.17.1. (Older Zig versions cannot build it.)

The program implements a small neural network framework: networks built from fully connected, convolution and pooling layers, trained by backpropagation. It comes with a window for trying it out, with three tabs:

-   **Digits**: train a network on the MNIST handwritten digits, then draw a digit and watch the prediction update as you draw.
-   **Weights**: see what each neuron of the first layer has learned, as a picture.
-   **Playground**: watch a tiny network learn to separate two classes of points in the plane.

The program was written and tested on Linux. It also builds on Windows (x86_64). I don't know if it will work without modifications on macOS.

## Requirements

-   Zig 0.17.1
-   Linux: SDL2 and SDL2_ttf development libraries (on Debian/Ubuntu: `sudo apt install libsdl2-dev libsdl2-ttf-dev`)
-   Windows: nothing else. The official prebuilt SDL2 and SDL2_ttf libraries are downloaded automatically on the first build, and the DLLs are placed next to the executable in `zig-out\bin`.
-   A TrueType font. DejaVu Sans and Liberation Sans (Linux) and Arial (Windows, macOS) are found automatically in the usual system locations. To use another font, set the `NN_FONT` environment variable to the path of a `.ttf` file.

## Building and running

Open a terminal in the root directory of the project and run:

```bash
zig build run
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

`Esc` closes the program (or, while a field is being edited, stops editing).

### Digits

**Model** (left)

-   **Hidden layers** is a list of layers, in order. Leave it empty for no hidden layers.
    -   A number is a fully connected layer of that many neurons: `32, 64` is two such layers.
    -   `c8` is a convolution layer with 8 filters and a 3 x 3 kernel; `c8k5` uses a 5 x 5 kernel.
    -   `p` is 2 x 2 max pooling.
    -   Convolution and pooling layers must come before the fully connected ones. A good small convolutional network is `c8, p, c16, p, 64`: it reaches about 98% after three epochs, where `32, 64` reaches about 97% after ten, but each epoch takes roughly thirty times as long.
-   **Activation** cycles through ReLU, Leaky ReLU, Sigmoid and Tanh, and applies to every fully connected and convolution layer.
-   Set the number of epochs (1 to 100) and the learning rate, then click **Train new model**. Click a field or press `Tab` to edit it.
-   Training runs in the background. A progress bar and a live loss curve show how it is going, and **Cancel** stops it and keeps the previous model.
-   When training finishes, the accuracy on the 10,000 test images is shown and the model is saved to `mnist.model` in the project root, overwriting the previous one.
-   **Load saved model** reads that file back, including its layer sizes. It is also loaded automatically at startup. If there is no `mnist.model` yet, the pre-trained `mnist_model.bin` that comes with the repository is used instead.

**Draw a digit** (right)

-   Draw with the left mouse button. The bars underneath show the probability the network gives each digit, updated as you draw.
-   "Network input" shows what the network actually sees: the drawing scaled down to 28 x 28 pixels and centered like the MNIST digits.
-   **Clear**, or the `C` key, wipes the canvas.

### Weights

Each tile is one neuron of the first hidden layer, drawn as a 28 x 28 picture of the weight it gives each input pixel (orange positive, blue negative). After training, many tiles look like strokes or parts of digits. If the first layer is a convolution, each tile is one of its filters instead: the small pattern it looks for across the image. The tiles update live while a model is training, and pointing at one shows its range of weights.

### Playground

A network with two inputs (the x and y of a point) learns to tell two classes of points apart, and the background shows what it currently predicts everywhere.

-   Pick a dataset: **Spiral**, **Circles** or **XOR**.
-   Choose the hidden layers (sizes only: the input here is not an image) and the activation, then press **Start** (or `Space`). **Speed** sets how many passes over the points are trained per frame.
-   **Reset** starts over with new random weights.

Things to try: XOR with no hidden layers (a straight line cannot separate it), or the spiral with Tanh instead of ReLU (much slower to learn).

## The network

The `nn` module in `src/nn/` depends only on the Zig standard library and can be used on its own:

-   Any number of hidden layers, each with its own size and activation: fully connected, convolution (square kernel, stride 1, no padding) and max pooling. A softmax output layer with cross-entropy loss.
-   Stochastic gradient descent, with optional dropout.
-   Single precision (`f32`) with vectorized inner loops. On my PC an MNIST epoch with the default layers takes well under a second.
-   The gradients are verified in the unit tests against numerical derivatives, for every layer type and activation function.
-   Models are saved in a small binary format with a header that records the layers and activations.

## Project layout

The source is split into a library and an application. The library parts have no dependency on SDL2 or on each other's data.

-   `src/nn/`: the neural network library, importable as the `nn` module.
    -   `nn.zig`: layers, the network, training by backpropagation.
    -   `model_file.zig`: the model file format.
-   `src/data/`: datasets, importable as the `data` module.
    -   `mnist_loader.zig`: loader for the MNIST files in `raw/`.
    -   `points.zig`: the generated point sets of the playground.
-   `src/app/`: the window.
    -   `main.zig`: startup, the tab bar and the main loop.
    -   `model_session.zig`: the MNIST model shared by the tabs.
    -   `trainer.zig`: MNIST training, testing and model loading on a background thread.
    -   `playground.zig`: training on the playground's point sets.
    -   `canvas.zig`, `preprocess.zig`: the drawing canvas and the centering of drawn digits.
    -   `ui.zig`: a small widget layer (buttons, text fields, tabs) on top of SDL2.
    -   `views/`: one file per tab.
    -   `sdl.h`: the SDL2 headers that the build translates to Zig.
