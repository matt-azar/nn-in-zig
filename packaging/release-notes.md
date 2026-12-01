## Download for Windows

1. Download the `nn-in-zig-...-windows-x64.zip` file below.
2. Extract the whole zip: right-click it and choose **Extract All...**. The program does not work when started from inside the zip.
3. Open the extracted `nn-in-zig` folder and double-click **nn-in-zig.exe**.

Nothing is installed; delete the folder to remove it.

**If Windows shows "Windows protected your PC":** this appears for programs from publishers Windows does not know. Click **More info**, then **Run anyway**.

Needs 64-bit Windows 10 or 11.

## What it is

A program for training small neural networks and seeing how they work. It recognises handwritten digits and has seven tabs to explore; click the small `?` next to any heading for an explanation.

## New in v1.0.2

- The **Descent** tab can now show loss surfaces of real networks: the Spiral, Circles and XOR classifiers and an MNIST digit network. Each is trained on the spot, so every surface is different.
- A small picture next to the surface shows what the model does with the current weights.

## New in v1.0.1

- A **Descent** tab: gradient descent on a loss surface drawn in three dimensions, with a contour map beside it.
- The loss surface on the **2D Classifier** tab is drawn as a contour map and shows the next training step as an arrow.
