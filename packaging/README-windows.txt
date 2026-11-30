Neural Network in Zig
=====================

A program for training small neural networks and seeing how they work.
It recognises handwritten digits and has seven tabs to explore. Click the
small "?" next to any heading for an explanation of what you are looking at.


How to run it
-------------

1. Extract the whole zip file first: right-click it and choose
   "Extract All...". The program does not work when started from inside
   the zip.
2. Open the extracted folder and double-click nn-in-zig.exe.

Nothing is installed. To remove the program, delete the folder.


If Windows shows "Windows protected your PC"
--------------------------------------------

Windows shows this for programs from publishers it does not know.
Click "More info", then "Run anyway".


What is in this folder
----------------------

nn-in-zig.exe              the program
SDL2.dll, SDL2_ttf.dll     libraries it needs; keep them next to it
raw\                       the MNIST handwritten digits it learns from
mnist_model.bin            a network that has already been trained
licenses\                  licences of the included libraries

Networks you train are saved in this folder as mnist.model and
autoencoder.model. They can be deleted at any time.


Source code
-----------

https://github.com/matt-azar/nn-in-zig
