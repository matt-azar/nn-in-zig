# Neural Network in Zig

Written for Zig 0.17.1. (Older Zig versions cannot build it.)

The program implements a small neural network framework: networks built from fully connected, convolution and pooling layers, trained by backpropagation. It comes with a window for trying it out, with seven tabs:

-   **Digits**: train a network on the MNIST handwritten digits, then draw a digit and watch the prediction update as you draw.
-   **Weights**: see what each neuron of the first layer has learned, as a picture.
-   **Activations**: see what every layer makes of your drawing, and which ink speaks for or against an answer.
-   **Ideal Digits**: see what each digit looks like to the model.
-   **Autoencoder**: train a network to compress each digit to two numbers and rebuild it, then explore the map of digits it produces.
-   **2D Classifier**: watch a tiny network learn to separate two classes of points in the plane.
-   **Descent**: watch gradient descent find the minimum of a loss surface, drawn in three dimensions.

The program runs on Linux and Windows. I don't know if it will work without modifications on macOS.

## Download (Windows)

To just run it, without installing Zig, download the latest zip from the [releases page](https://github.com/matt-azar/nn-in-zig/releases/latest), extract it, and double-click `nn-in-zig.exe`. The zip contains everything the program needs.

The rest of this page, up to "Usage", is about building it from source.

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

### Packaging and releases

```bash
zig build dist
```

collects the program, the libraries it needs, the MNIST data and the pre-trained model into one folder under `zig-out/`, which can be zipped and given to someone who does not have Zig.

To publish a Windows release, run the **Release** workflow from the repository's Actions tab with a version such as `v1.0.1`. It builds the package on Windows, starts the packaged program to check that it runs (`nn-in-zig --self-test`), and attaches the zip to a new GitHub release.

## Usage

`Esc` closes the program (or, while a field is being edited, stops editing).

Each section has a small `?` next to its heading. Clicking it opens an explanation of what that section shows and the terms it uses, written for readers new to machine learning. The window itself carries no explanatory text; it is all in these popups.

-   Some explanations have several pages: use the **Previous** and **Next** buttons or the arrow keys.
-   Links under "Further reading" open in your web browser.
-   Press `Esc` or click outside the popup to close it.

To add or change the explanations, edit `src/app/help.zig`. The comment at the top of that file shows the format; adding a page is a matter of adding one more block to a topic.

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
-   When training finishes, the accuracy on the 10,000 test images is shown and the model is saved to `mnist.model` in the project root, overwriting the previous one. (Model files are not tracked by git.)
-   **Load saved model** reads that file back, including its layer sizes. It is also loaded automatically at startup. If there is no `mnist.model` yet, the pre-trained `mnist_model.bin` that comes with the repository is used instead.

**Draw a digit** (right)

-   Draw with the left mouse button. The bars underneath show the probability the network gives each digit, updated as you draw.
-   "Network input" shows what the network actually sees: the drawing scaled down to 28 x 28 pixels and centered like the MNIST digits.
-   **Clear**, or the `C` key, wipes the canvas.

### Weights

Each tile is one neuron of the first hidden layer, drawn as a 28 x 28 picture of the weight it gives each input pixel (orange positive, blue negative). After training, many tiles look like strokes or parts of digits. If the first layer is a convolution, each tile is one of its filters instead: the small pattern it looks for across the image. The tiles update live while a model is training, and pointing at one shows its range of weights.

### Activations

Draw a digit on the left (the drawing is shared with the Digits tab) and the right side shows the output of every layer of the current model for it.

-   Fully connected layers are shown as one square per neuron; convolution and pooling layers as one small image per filter (its "feature map"). Brighter means a stronger response, and pointing at a cell shows its value.
-   **Evidence** shows which parts of the drawing matter for one answer: orange ink speaks for the digit, blue ink against it. It normally explains the predicted digit; click another digit to ask "why not this one?".
    -   Each pixel's contribution is the gradient of that digit's output (before softmax) with respect to the pixel, times the pixel's value.

### Ideal Digits

Training adjusts the weights to fit the images. This tab does the reverse: it keeps the weights fixed and adjusts ten images, one per digit, until the model is sure each one shows its digit. Press **Start** (or `Space`) and click any of the ten to see it large, with the model's reading of it.

The results rarely look like digits to a person, even though the model is nearly certain about them. That is the point: the model has learned which pixels separate the digits in its training data, not what a digit is. The images are shown with their brightest pixel as white, because the model is often satisfied by very faint ink.

### Autoencoder

An autoencoder is trained to reproduce its input through a narrow middle layer, the code. Its first half (the encoder) compresses a digit to a few numbers; its second half (the decoder) rebuilds the digit from them.

-   **Encoder layers** is a list of layer sizes, e.g. `128, 32`. The decoder is the same list in reverse. **Code size** is the number of values in the middle.
-   Click **Train autoencoder**. Training runs in the background as on the Digits tab, and the result is saved to `autoencoder.model`, which is loaded automatically at startup.
-   With a code size of 2, the **code space** on the right shows 1,500 test digits as dots, each placed at its two code values and colored by digit. Similar digits end up near each other, although nothing told the network which digit is which. The map updates live while training.
-   Point at the map to decode that position into an image: moving the pointer morphs one digit into another.
-   Below the map are ten test digits and what the autoencoder rebuilds from their codes. Two numbers are not much, so the results are blurry and some digits get confused; a larger code size (try 8) rebuilds them better, but has no map.

Plain gradient descent needs a small learning rate here: the default `0.0003` works, while `0.003` and above collapsed to one average digit when I tried them.

### 2D Classifier

A network with two inputs (the x and y of a point) learns to tell two classes of points apart, and the background shows what it currently predicts everywhere.

-   Pick a dataset: **Spiral**, **Circles** or **XOR**.
-   Choose the hidden layers (sizes only: the input here is not an image) and the activation, then press **Start** (or `Space`). **Speed** sets how many passes over the points are trained per frame.
-   **Step** trains for exactly one pass over the points (one epoch) per click, for watching the boundary change a step at a time.
-   **Reset** starts over with new random weights.
-   **Surface** switches the right side from the decision boundary to the loss surface: the loss as a function of the weights, on a flat slice through the space of all weights, drawn as a contour map (low loss in blue and green, high loss in brown and pale). The slice is chosen to pass through the weights training started from and the weights now. The white line is the path training took between them, seen from above, and the arrow is the next training step: its direction, and how far it will go. The map is recomputed as training moves on.

To see a whole loss surface, and not a slice of one, use the Descent tab.

Things to try: XOR with no hidden layers (a straight line cannot separate it), or the spiral with Tanh instead of ReLU (much slower to learn).

### Descent

Gradient descent on models with only two weights. With two weights the loss is a surface that can be drawn completely, so this tab shows what "descending the loss surface" means: on the left as a contour map seen from above, on the right in three dimensions (drag to rotate).

-   Pick a surface. **Bowl** fits a line to points and has one minimum. **Ravine** fits the same line to points that are not centered around zero, which gives a long narrow valley. **Saddle** is a network with one hidden neuron: two equally good minima with a saddle point between them.
-   **Step** takes one step of gradient descent: the weights move against the gradient, by the learning rate times its size. **Start** (or `Space`) takes steps continuously and **Reset** goes back to the start.
-   The ball is at the current weights, the white line is the path so far and the arrow is the next step.
-   Click or drag on the map to start from somewhere else.

Things to try: a learning rate of `0.9` on the bowl (the steps overshoot and zigzag) and `1.1` (they diverge); the ravine one step at a time, to see descent bounce between the walls while it creeps along the floor; on the saddle, starts above and below the middle of the map, which end in different minima.

## The network

The `nn` module in `src/nn/` depends only on the Zig standard library and can be used on its own:

-   Any number of hidden layers, each with its own size and activation: fully connected, convolution (square kernel, stride 1, no padding) and max pooling.
-   Three kinds of output layer: softmax with cross-entropy for classification, sigmoid with binary cross-entropy for targets between 0 and 1 (such as images), and linear with squared error.
-   Stochastic gradient descent, with optional dropout.
-   Single precision (`f32`) with vectorized inner loops. On my PC an MNIST epoch with the default layers takes well under a second.
-   Gradients with respect to the input as well as the weights, which is what the Activations and Ideal Digits tabs use.
-   The gradients are verified in the unit tests against numerical derivatives, for every layer type, activation function and output layer.
-   Models are saved in a small binary format with a header that records the layers and activations.

## Project layout

The source is split into a library and an application. The library parts have no dependency on SDL2 or on each other's data.

-   `src/nn/`: the neural network library, importable as the `nn` module.
    -   `nn.zig`: layers, the network, training by backpropagation.
    -   `model_file.zig`: the model file format.
-   `src/data/`: datasets, importable as the `data` module.
    -   `mnist_loader.zig`: loader for the MNIST files in `raw/`.
    -   `points.zig`: the generated point sets of the 2D Classifier tab.
-   `src/app/`: the window.
    -   `main.zig`: startup, the tab bar and the main loop.
    -   `model_session.zig`: the MNIST model shared by the tabs.
    -   `trainer.zig`: MNIST training, testing and model loading on a background thread.
    -   `autoencoder.zig`: building autoencoders and running their two halves.
    -   `classifier_2d.zig`: training on the point sets of the 2D Classifier tab.
    -   `loss_surface.zig`: the loss surface of a 2D classifier network.
    -   `descent.zig`: gradient descent on the two-weight models of the Descent tab.
    -   `relief.zig`, `color.zig`: drawing a height field as a contour map.
    -   `drawing.zig`: the digit being drawn, shared by the tabs that show it.
    -   `canvas.zig`, `preprocess.zig`: the drawing canvas and the centering of drawn digits.
    -   `ui.zig`: a small widget layer (buttons, text fields, tabs) on top of SDL2.
    -   `help.zig`: the text of the help popups.
    -   `views/`: one file per tab.
    -   `sdl.h`: the SDL2 headers that the build translates to Zig.
-   `packaging/`: the note and release text that go with the Windows download.
