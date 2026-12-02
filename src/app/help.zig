//! The text of the help popups: one topic per section of the window.
//! Written for readers new to machine learning: correct terms, each
//! explained where it first appears.
//!
//! Adding to it
//! ------------
//! A topic has a title and one or more pages. A page has paragraphs and,
//! optionally, a heading and links for further reading:
//!
//!     pub const example: HelpTopic = .{
//!         .title = "Example",
//!         .pages = &.{
//!             .{
//!                 .paragraphs = &.{
//!                     "First paragraph.",
//!                     "Second paragraph.",
//!                 },
//!             },
//!             .{
//!                 .heading = "A second page",
//!                 .paragraphs = &.{"More text."},
//!                 .links = &.{
//!                     .{ .label = "Shown to the reader", .url = "https://example.org/" },
//!                 },
//!             },
//!         },
//!     };
//!
//! - To add a page, add another `.{ ... },` to `.pages`. The popup shows
//!   "Page 1 of 2" and Previous / Next buttons by itself.
//! - Paragraphs are wrapped automatically; write each as one string.
//! - Mathematics within a paragraph goes between dollar signs, and a
//!   paragraph that starts with `$$` is an equation on a line of its own:
//!
//!       "The neuron applies $f$ to $z$:",
//!       "$$ σ(z) = \\frac{1}{1 + e^{−z}}",
//!
//!   `^` and `_` make the next character, or a group in braces, a
//!   superscript or subscript, `\\frac{a}{b}` is a fraction and `\\nabla`
//!   is the gradient sign. Single
//!   letters are set in italics as variables; words and names such as tanh
//!   stay upright. `rich_text.zig` has the details.
//! - A page that is too long for the window is shown as several pages,
//!   divided between paragraphs, with "(continued)" after its heading. So a
//!   page here is a subject, and need not be counted out in lines.
//! - To give a new section its own help, add a topic here and call
//!   `ui.headingWithHelp`, `ui.labelWithHelp` or `ui.helpIcon` with it.
const HelpTopic = @import("ui.zig").HelpTopic;

pub const model: HelpTopic = .{
    .title = "Training a model",
    .pages = &.{
        .{
            .heading = "How training works",
            .paragraphs = &.{
                "A neural network is a function with many adjustable numbers, called weights. This one takes the 784 pixel values of a 28 x 28 image and outputs 10 numbers: the probability it assigns to each digit.",
                "Training finds weights that make those outputs correct. The network is shown the 60,000 MNIST training images one at a time. For each image it computes the loss, a number that is large when the correct digit got a low probability. Backpropagation then computes the gradient: how the loss changes with each weight. Every weight is moved a small step in the direction that lowers the loss. This method is called stochastic gradient descent.",
            },
        },
        .{
            .heading = "The settings and the result",
            .paragraphs = &.{
                "Epochs: the number of passes over the whole training set.",
                "Learning rate: controls the size of each gradient descent step. A higher rate lets the loss converge faster but risks overshooting the minimum.",
                "Rate schedule: how the learning rate is lowered as training goes on. It has its own help.",
                "Activation: a function applied to the output of each neuron. Without one, any stack of layers would behave like a single layer. ReLU, which outputs $max(0, x)$, is the usual choice.",
                "Test accuracy: the share of 10,000 images not used in training that the model classifies correctly. It estimates how well the model does on digits it has not seen.",
            },
            .links = &.{
                .{ .label = "3Blue1Brown: But what is a neural network?", .url = "https://www.3blue1brown.com/lessons/neural-networks/" },
                .{ .label = "3Blue1Brown: Gradient descent, how neural networks learn", .url = "https://www.3blue1brown.com/lessons/gradient-descent/" },
                .{ .label = "Michael Nielsen: Using neural nets to recognize handwritten digits", .url = "http://neuralnetworksanddeeplearning.com/chap1.html" },
                .{ .label = "Wikipedia: Backpropagation", .url = "https://en.wikipedia.org/wiki/Backpropagation" },
                .{ .label = "Wikipedia: MNIST database", .url = "https://en.wikipedia.org/wiki/MNIST_database" },
            },
        },
    },
};

pub const schedule: HelpTopic = .{
    .title = "Learning rate schedule",
    .pages = &.{
        .{
            .heading = "Why the rate changes",
            .paragraphs = &.{
                "The learning rate $η$ is the size of each step of gradient descent. The best size is not the same throughout training.",
                "At the start the weights are far from good ones, and large steps cover the distance quickly. Near the end, large steps jump back and forth across the bottom of the valley without settling into it. A schedule starts with the learning rate you entered, $η_0$, and lowers it as training goes on.",
                "The button steps through five schedules. Most take a number, entered in the field beside the button. Each tab shows the learning rate in use, so the schedule can be watched at work.",
                "Constant. The rate never changes:",
                "$$ η = η_0",
                "This is the simplest choice, and the right one for comparing learning rates with each other.",
            },
        },
        .{
            .heading = "Schedules that follow the clock",
            .paragraphs = &.{
                "These depend only on how far training has come. Time is counted in epochs, written $e$. On the Descent tab it is counted in steps.",
                "Exponential. After every epoch the rate is multiplied by the decay factor $γ$, which is greater than 0 and at most 1. After $e$ epochs:",
                "$$ η = η_0 γ^e",
                "With $γ = 0.9$ the rate falls by a tenth per epoch. A smaller $γ$ lowers it faster, and $γ = 1$ leaves it constant.",
                "Inverse time. The rate is divided by a number that grows steadily, at a pace set by $k$:",
                "$$ η = \\frac{η_0}{1 + k e}",
                "It falls quickly at first and ever more slowly later, so it never gets as close to 0 as the exponential schedule does.",
                "Cosine. The rate follows half a cosine wave from $η_0$ down to 0. $t$ is the time so far and $T$ the time the wave takes:",
                "$$ η = \\frac{η_0}{2} (1 + cos(π t / T))",
                "It falls fastest halfway and levels off at the end.",
            },
        },
        .{
            .heading = "A schedule that follows the loss",
            .paragraphs = &.{
                "On plateau. The rate stays where it is for as long as the loss keeps falling, and is lowered when the descent levels off. The other schedules lower the rate whether or not that helps. This one reacts to what training is doing.",
                "How it works here: the loss is averaged over a stretch of training. An average counts as progress if it is at least 1% below the lowest average so far. After two averages in a row without progress, the rate is multiplied by the factor $γ$, which is 0.5 unless you change it.",
                "Optimizers such as AdaGrad, RMSProp and Adam go further. They keep a separate rate for every weight and set it from the sizes of that weight's recent gradients. This program uses plain gradient descent, with one rate for all weights.",
            },
        },
        .{
            .heading = "On each tab",
            .paragraphs = &.{
                "Digits and Autoencoder. Training has a set number of epochs, each a pass over 60,000 images, so a few epochs are a whole run. The cosine wave spans the run: $T$ is the number of epochs, and the rate changes after every image. On plateau averages the loss over every 20,000 images. These averages are noisy, because each is taken over different images, so the rate is sometimes lowered a little early.",
                "2D Classifier. An epoch is a pass over only 400 points, and training runs for hundreds of them until you stop it. The numbers to enter are therefore much gentler: a decay factor of 0.995, not 0.9. On plateau averages the loss over every 10 epochs.",
                "Descent. Time is counted in steps of gradient descent. On plateau averages the loss over every 5 steps. Try it on the bowl with a learning rate of 1.1, which diverges when the rate is constant.",
                "A network on the Descent tab is trained before it is shown. There a step is one epoch for the classifiers of points and 100 images for Digits, and a changed schedule takes effect when you press New run.",
                "On the last two tabs training has no set length, so you enter $T$ yourself. When the wave reaches 0 the rate jumps back to $η_0$ and the wave starts over. This is called a warm restart.",
                "There the schedule and the learning rate can also be changed while training runs. A new learning rate is taken as a new $η_0$, and the schedule carries on. A new schedule starts from the moment it is chosen. Reset starts the schedule over.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Learning rate", .url = "https://en.wikipedia.org/wiki/Learning_rate" },
                .{ .label = "Stanford CS231n: Annealing the learning rate", .url = "https://cs231n.github.io/neural-networks-3/#anneal" },
                .{ .label = "Loshchilov and Hutter: SGDR, stochastic gradient descent with warm restarts", .url = "https://arxiv.org/abs/1608.03983" },
                .{ .label = "Wikipedia: Stochastic gradient descent (adaptive methods)", .url = "https://en.wikipedia.org/wiki/Stochastic_gradient_descent" },
            },
        },
    },
};

pub const hidden_layers: HelpTopic = .{
    .title = "Hidden layers",
    .pages = &.{
        .{
            .paragraphs = &.{
                "The layers between the input (784 pixels) and the output (10 digits). List them in order, separated by commas. Leave the field empty for none.",
                "A number, such as 64, is a fully connected (dense) layer with that many neurons. Each neuron computes a weighted sum of all outputs of the previous layer.",
                "c8 is a convolution layer with 8 filters. A filter is a small grid of weights, 3 x 3 unless stated, that is slid across the image. Its output is a new image, called a feature map, that is bright wherever the filter's pattern occurs. c8k5 uses 5 x 5 filters.",
                "p is 2 x 2 max pooling. It keeps the largest value in each 2 x 2 block, which halves the width and height.",
                "Convolution and pooling layers must come before dense layers.",
                "Examples: \"32, 64\" is two dense layers. \"c4k5, p, 64\", the setting the program starts with, is a small convolutional network: 4 filters of 5 x 5, pooling, then 64 neurons. Convolution is more accurate on images and takes longer to train. \"c8, p, c16, p, 64\" has two convolution layers and is a little more accurate again.",
            },
            .links = &.{
                .{ .label = "Stanford CS231n: Convolutional neural networks", .url = "https://cs231n.github.io/convolutional-networks/" },
                .{ .label = "Wikipedia: Convolutional neural network", .url = "https://en.wikipedia.org/wiki/Convolutional_neural_network" },
                .{ .label = "Wikipedia: Activation function", .url = "https://en.wikipedia.org/wiki/Activation_function" },
            },
        },
    },
};

pub const activation: HelpTopic = .{
    .title = "Activation functions",
    .pages = &.{
        .{
            .heading = "What an activation function is",
            .paragraphs = &.{
                "Each neuron first computes a weighted sum of its inputs plus a bias, $z$. It then applies the activation function $f$ to get its output:",
                "$$ a = f(z)",
                "Without $f$, or with a linear $f$, any stack of layers reduces to a single linear function, however many layers there are. The network could then only fit straight-line relationships. A nonlinear $f$ is what makes additional layers useful.",
                "Training also depends on the derivative $f′(z)$. Backpropagation multiplies the gradient by $f′(z)$ at every layer it passes back through. If $f′(z)$ is close to 0 for most inputs, the gradient shrinks layer by layer and the early layers barely learn. This is the vanishing gradient problem, and it is the main reason some functions work better than others.",
                "The setting here applies to every hidden layer. The output layer always uses softmax.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Activation function", .url = "https://en.wikipedia.org/wiki/Activation_function" },
                .{ .label = "Wikipedia: Vanishing gradient problem", .url = "https://en.wikipedia.org/wiki/Vanishing_gradient_problem" },
            },
        },
        .{
            .heading = "ReLU (rectified linear unit)",
            .paragraphs = &.{
                "$$ f(z) = max(0, z)",
                "$$ f′(z) = 1 if z > 0, otherwise 0",
                "Passes positive values through unchanged and replaces negative values with 0.",
                "The default choice in most networks today. It was proposed for deep networks around 2010 and became standard after the image classifier AlexNet used it in 2012.",
                "Why it works: for positive inputs the derivative is exactly 1, so gradients pass back through many layers without shrinking. It is also cheap to compute, and it makes many outputs exactly 0, which the Activations tab shows as black cells.",
                "Weakness: a neuron whose input is negative for every training example outputs 0 everywhere and has a gradient of 0, so it never changes again. This is called a dead neuron or the dying ReLU problem. A large learning rate makes it more likely.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Rectifier (neural networks)", .url = "https://en.wikipedia.org/wiki/Rectifier_(neural_networks)" },
            },
        },
        .{
            .heading = "Leaky ReLU",
            .paragraphs = &.{
                "$$ f(z) = z if z > 0, otherwise αz        (here α = 0.01)",
                "$$ f′(z) = 1 if z > 0, otherwise α",
                "Like ReLU, but negative inputs are multiplied by a small slope $α$ instead of being set to 0.",
                "Introduced in 2013 to fix dead neurons: because the derivative is never 0, a neuron with negative input still receives a small gradient and can recover.",
                "In practice its results are usually close to those of ReLU. It is used where dead neurons are a known problem, and it is common in generative adversarial networks.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Rectifier (neural networks)", .url = "https://en.wikipedia.org/wiki/Rectifier_(neural_networks)" },
            },
        },
        .{
            .heading = "Sigmoid (logistic function)",
            .paragraphs = &.{
                "$$ σ(z) = \\frac{1}{1 + e^{−z}}",
                "$$ σ′(z) = σ(z) (1 − σ(z)) ≤ \\frac{1}{4}",
                "An S-shaped curve that maps any number to a value between 0 and 1.",
                "Historical role: the standard activation from the 1980s, when backpropagation became widely used, until about 2010. It is a smooth version of the on/off step function of the earliest artificial neurons, and smoothness is what gradient descent needs.",
                "Why it is no longer used in hidden layers: its derivative is at most $\\frac{1}{4}$ and is close to 0 when $|z|$ is large (the neuron saturates). Gradients therefore shrink quickly from layer to layer. Its outputs are also all positive rather than centred on 0, which slows gradient descent.",
                "Where it is still used: in output layers that must produce a probability between 0 and 1, such as the pixels of this program's autoencoder, and inside recurrent networks such as the LSTM.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Sigmoid function", .url = "https://en.wikipedia.org/wiki/Sigmoid_function" },
            },
        },
        .{
            .heading = "Tanh (hyperbolic tangent)",
            .paragraphs = &.{
                "$$ tanh(z) = \\frac{e^z − e^{−z}}{e^z + e^{−z}}",
                "$$ tanh′(z) = 1 − tanh^2(z) ≤ 1",
                "A rescaled sigmoid: $tanh(z) = 2σ(2z) − 1$. It maps any number to a value between −1 and 1.",
                "Historical role: the recommended replacement for the sigmoid in the 1990s and 2000s. Its outputs are centred on 0 and its derivative reaches 1, so networks using it train faster than with the sigmoid.",
                "It still saturates for large $|z|$, so deep networks using it also suffer from vanishing gradients. ReLU replaced it in most feed-forward networks.",
                "Where it is still used: in recurrent networks such as the LSTM, and where an output limited to a fixed range is wanted. The code layer of this program's autoencoder uses it for that reason.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Hyperbolic functions", .url = "https://en.wikipedia.org/wiki/Hyperbolic_functions" },
            },
        },
    },
};

pub const classifier_2d_layers: HelpTopic = .{
    .title = "Hidden layers",
    .pages = &.{
        .{
            .paragraphs = &.{
                "The layers between the input (the x and y of a point) and the output (one probability per class). List their sizes in order, separated by commas.",
                "Each number is a fully connected (dense) layer with that many neurons. Each neuron computes a weighted sum of all outputs of the previous layer and applies the activation function.",
                "More neurons and more layers let the network form more complicated boundaries, and give it more weights to train.",
                "Leave the field empty for no hidden layers. The network can then only separate the classes with a straight line.",
                "The layers can be changed while training is paused. The change takes effect at the next Start or Reset and starts training over.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Universal approximation theorem", .url = "https://en.wikipedia.org/wiki/Universal_approximation_theorem" },
                .{ .label = "Wikipedia: Activation function", .url = "https://en.wikipedia.org/wiki/Activation_function" },
            },
        },
    },
};

pub const loss: HelpTopic = .{
    .title = "Training loss",
    .pages = &.{
        .{
            .paragraphs = &.{
                "The loss measures how wrong the model's outputs are. Training tries to make it small.",
                "For classification the loss is the cross-entropy: minus the logarithm of the probability the model gave the correct answer. A confident correct answer gives a loss near 0. A confident wrong answer gives a large loss.",
                "On the Autoencoder tab the loss is the binary cross-entropy between each output pixel and the matching input pixel, averaged over the pixels.",
                "Each point of the curve is the average loss over 1,000 consecutive training images. Vertical lines mark the end of each epoch.",
                "The vertical axis is logarithmic: equal distances are equal ratios. The curve is noisy because every point comes from different images. Read the trend: it should fall quickly at first, then slowly.",
                "A curve that is flat from the start, or rising, usually means the learning rate is too large.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Cross-entropy", .url = "https://en.wikipedia.org/wiki/Cross-entropy" },
                .{ .label = "Stanford CS231n: Babysitting the learning process", .url = "https://cs231n.github.io/neural-networks-3/" },
                .{ .label = "Wikipedia: Learning rate", .url = "https://en.wikipedia.org/wiki/Learning_rate" },
            },
        },
    },
};

pub const draw: HelpTopic = .{
    .title = "Drawing and prediction",
    .pages = &.{
        .{
            .paragraphs = &.{
                "Draw a digit with the left mouse button. The model classifies it continuously.",
                "Network input: the model does not see the drawing directly. The drawing is reduced to 28 x 28 pixels and shifted so that its centre of mass is in the middle, because the MNIST training images were prepared that way. A model performs worse on inputs that differ from its training data.",
                "Prediction: the output layer applies softmax, which turns its 10 raw outputs into positive numbers that sum to 1. The bars show these numbers. They can be read as the model's probability for each digit. The prediction is the digit with the largest one.",
                "A high probability means the model is confident, not that it is right. Models can be confidently wrong, especially on drawings unlike the training images.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Softmax function", .url = "https://en.wikipedia.org/wiki/Softmax_function" },
                .{ .label = "Wikipedia: MNIST database", .url = "https://en.wikipedia.org/wiki/MNIST_database" },
            },
        },
    },
};

pub const weights: HelpTopic = .{
    .title = "First-layer weights",
    .pages = &.{
        .{
            .paragraphs = &.{
                "A neuron in a dense layer multiplies each of its inputs by a weight and adds the results. A neuron in the first layer has one weight per pixel, so its 784 weights can be drawn as a 28 x 28 image. Each tile is one neuron.",
                "Orange marks positive weights: ink at that pixel raises the neuron's output. Blue marks negative weights: ink there lowers it. Dark means the weight is near zero and the pixel is ignored. Each tile is scaled to its own largest weight.",
                "Before training the weights are random. Training shapes them into detectors for strokes and parts of digits.",
                "If the first layer is a convolution, each tile is one filter instead: a small grid of weights, for example 3 x 3, that is applied at every position of the image.",
                "Only the first layer is shown, because only its weights correspond to pixels. Later layers take the outputs of earlier layers as their inputs.",
                "While a model is training, the tiles show its weights as they change. Point at a tile to see its smallest and largest weight.",
            },
            .links = &.{
                .{ .label = "3Blue1Brown: Analyzing our neural network", .url = "https://www.3blue1brown.com/lessons/neural-network-analysis/" },
                .{ .label = "Stanford CS231n: Convolutional neural networks", .url = "https://cs231n.github.io/convolutional-networks/" },
            },
        },
    },
};

pub const evidence: HelpTopic = .{
    .title = "Input and evidence",
    .pages = &.{
        .{
            .paragraphs = &.{
                "The drawing is the same one as on the Digits tab. Draw on either. It is reduced to 28 x 28 pixels and centred before the model sees it.",
                "Evidence shows how much each pixel of the network input contributes to the model's score for one digit. This kind of picture is called a saliency map or attribution map.",
                "Orange ink raises the score of the chosen digit. Blue ink lowers it. Grey ink has little effect.",
                "How it is computed: backpropagation gives the gradient of the digit's score with respect to each input pixel, which is how much the score would change if that pixel changed. The score is the output before softmax, called the logit. The gradient is multiplied by the pixel's value. The method is known as gradient times input.",
                "The predicted digit is explained unless you click another digit. Click the chosen digit again to return to the prediction.",
                "This is an approximation. It describes the model's behaviour near this particular drawing, not a general rule.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Saliency map", .url = "https://en.wikipedia.org/wiki/Saliency_map" },
                .{ .label = "Distill: The Building Blocks of Interpretability", .url = "https://distill.pub/2018/building-blocks/" },
                .{ .label = "3Blue1Brown: What is backpropagation really doing?", .url = "https://www.3blue1brown.com/lessons/backpropagation/" },
            },
        },
    },
};

pub const layers: HelpTopic = .{
    .title = "Layer activations",
    .pages = &.{
        .{
            .paragraphs = &.{
                "Each row is one layer of the model, from the first hidden layer at the top to the output at the bottom. It shows the layer's activations: the values it outputs for the current drawing.",
                "Dense layers are shown as one square per neuron. Convolution and pooling layers are shown as one small image per filter, called a feature map. A feature map is bright where that filter's pattern was found in its input.",
                "White is a large positive value, black is zero and blue is negative. Each layer is scaled to its own largest value. Point at a cell to read its value.",
                "The output row shows the probability of each digit.",
                "Early layers respond to simple local features such as edges. Later layers combine these into features that separate the digits. With the ReLU activation, many neurons output exactly zero for any given input.",
            },
            .links = &.{
                .{ .label = "Distill: Feature Visualization", .url = "https://distill.pub/2017/feature-visualization/" },
                .{ .label = "Stanford CS231n: Convolutional neural networks", .url = "https://cs231n.github.io/convolutional-networks/" },
            },
        },
    },
};

pub const ideal_digits: HelpTopic = .{
    .title = "Ideal digits",
    .pages = &.{
        .{
            .heading = "What it does",
            .paragraphs = &.{
                "Training changes the weights so that the model's output matches the label of each image. Here the weights stay fixed and the image is changed instead.",
                "There is one image per digit, starting empty. At every step, backpropagation computes the gradient of the loss for that digit with respect to the pixels, and each pixel is moved a small step to lower the loss. Pixel values are kept between 0 and 1. This is gradient descent on the input, also called activation maximization.",
                "The result is an input that the model classifies as that digit with high confidence. It usually does not look like a digit.",
            },
        },
        .{
            .heading = "Reading the result",
            .paragraphs = &.{
                "The reason: the model was trained only to separate the ten classes of the training images. It has no general notion of what a digit looks like. Many inputs that mean nothing to a person lie well inside the region the model assigns to a class. Inputs constructed to exploit this are called adversarial examples.",
                "Model's reading: the probabilities the model outputs for the selected image. The percentage under each small image is the model's probability that it shows its own digit. Click a small image to select it.",
                "Brightness is scaled so that the brightest pixel of each image is white, because the model is often satisfied by very faint ink.",
                "Different models produce different images. Train another model on the Digits tab and compare. Space starts and pauses.",
            },
            .links = &.{
                .{ .label = "Distill: Feature Visualization", .url = "https://distill.pub/2017/feature-visualization/" },
                .{ .label = "Wikipedia: Adversarial machine learning", .url = "https://en.wikipedia.org/wiki/Adversarial_machine_learning" },
            },
        },
    },
};

pub const autoencoder: HelpTopic = .{
    .title = "Autoencoder",
    .pages = &.{
        .{
            .heading = "What it is",
            .paragraphs = &.{
                "An autoencoder is a network trained to output its own input. It is useful because its middle layer, called the code or bottleneck, is small: the network has to compress the image into a few numbers and reconstruct the image from them.",
                "Encoder: the layers from the input to the code. Decoder: the layers from the code to the output. Here the decoder mirrors the encoder.",
                "No labels are used. The target for each image is the image itself. Learning without labels is called unsupervised learning.",
                "Encoder layers: the sizes of the dense layers before the code. Code size: the number of values in the code. A smaller code forces stronger compression and gives blurrier reconstructions. A code size of 2 enables the map on the right.",
                "Test loss per pixel: the binary cross-entropy between output and input pixels, averaged over the pixels of the 10,000 test images. Lower is better.",
                "The learning rate has to be small here. Each image has 784 target values instead of one, so the gradients are larger than in classification.",
            },
        },
        .{
            .heading = "Why it is useful",
            .paragraphs = &.{
                "Reproducing the input is not the goal. The goal is what the network has to learn in order to do it: a short description of each input that keeps what matters. That description, and the two halves of the network, have several uses.",
                "Dimensionality reduction: the code is a compact representation of the data, learned from the data. A two-number code can be plotted, as on this tab. Unlike principal component analysis, a classical method that can only find straight-line structure, an autoencoder can follow curved structure.",
                "Learning without labels: labelling data is expensive, and unlabelled data is plentiful. An encoder trained on unlabelled data produces features that a classifier can then learn from with far fewer labelled examples.",
                "Anomaly detection: an autoencoder reconstructs well only inputs like those it was trained on. A large reconstruction error marks an input as unusual. This is used to flag faulty parts, fraudulent transactions and equipment failures.",
                "Denoising: if the input is corrupted with noise and the target is the clean original, the network learns to remove the noise.",
                "Generation: the decoder turns codes into data, so new codes give new data. Variational autoencoders are built for this. Current image generators use an autoencoder to work on small codes instead of full images.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Autoencoder", .url = "https://en.wikipedia.org/wiki/Autoencoder" },
                .{ .label = "Wikipedia: Dimensionality reduction", .url = "https://en.wikipedia.org/wiki/Dimensionality_reduction" },
                .{ .label = "Wikipedia: Anomaly detection", .url = "https://en.wikipedia.org/wiki/Anomaly_detection" },
                .{ .label = "Wikipedia: Variational autoencoder", .url = "https://en.wikipedia.org/wiki/Variational_autoencoder" },
            },
        },
    },
};

pub const code_space: HelpTopic = .{
    .title = "Code space",
    .pages = &.{
        .{
            .paragraphs = &.{
                "With a code size of 2, the encoder turns every image into two numbers, which can be used as a position. Each dot is one of 1,500 test images, placed at its code. The colour is its true digit, which the network was never told.",
                "Images that look alike get similar codes, so digits form clusters. Digits whose clusters overlap are ones the autoencoder cannot tell apart using two numbers.",
                "Generated: the decoder applied to the position under the pointer. Positions between clusters decode to blends of digits. The code layer uses the tanh activation, so both values lie between -1 and 1, which are the edges of the map.",
                "Test digits and Rebuilt: ten test images and the decoder's reconstruction from their codes. The differences show what the code failed to keep.",
                "A low-dimensional representation learned in this way is called an embedding or a latent space.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Latent space", .url = "https://en.wikipedia.org/wiki/Latent_space" },
                .{ .label = "Wikipedia: Dimensionality reduction", .url = "https://en.wikipedia.org/wiki/Dimensionality_reduction" },
            },
        },
    },
};

pub const classifier_2d: HelpTopic = .{
    .title = "2D classifier",
    .pages = &.{
        .{
            .paragraphs = &.{
                "A classification problem small enough to watch. Each point has two input values, its x and y position, and belongs to one of two classes. The network outputs the probability of each class.",
                "Dataset: Spiral, Circles and XOR are standard test problems. None of them can be separated by a straight line.",
                "Activation: the function applied to each neuron's output. ReLU learns these problems quickly. Tanh is much slower on the spiral with this plain form of gradient descent.",
                "Learning rate: the step size of gradient descent. Rate schedule: how the learning rate changes as training goes on; it has its own help. An epoch is one pass over the 400 points. Start trains continuously, at the number of epochs per frame set by Speed. Step trains for exactly one epoch per click, so each change can be examined.",
                "Loss: the average cross-entropy over the points. Accuracy: the share of points classified correctly. Both are measured on the points being trained on, so they show how well the network fits these points, not how it would do on new ones.",
                "Reset replaces the weights with new random values. Different starting weights can give a different result. Choosing a dataset generates new points. Space starts and pauses.",
            },
            .links = &.{
                .{ .label = "TensorFlow Playground: a similar tool in the browser", .url = "https://playground.tensorflow.org/" },
                .{ .label = "Wikipedia: Gradient descent", .url = "https://en.wikipedia.org/wiki/Gradient_descent" },
            },
        },
    },
};

pub const boundary: HelpTopic = .{
    .title = "Decision boundary",
    .pages = &.{
        .{
            .paragraphs = &.{
                "The background shows the network's output at every position of the plane. The colour is the predicted class. It is brighter where the predicted probability is closer to 1.",
                "The dark band where the two colours meet is the decision boundary: the positions where both classes get probability 0.5.",
                "Training moves the boundary until the points lie on the side of their own colour.",
                "The shape of the boundary depends on the network. With ReLU it is made of straight segments, and more neurons allow more segments. With Tanh or Sigmoid it is smooth. With no hidden layers it is one straight line.",
                "A boundary that bends around individual points is fitting noise in the data. This is called overfitting.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Decision boundary", .url = "https://en.wikipedia.org/wiki/Decision_boundary" },
                .{ .label = "Wikipedia: Overfitting", .url = "https://en.wikipedia.org/wiki/Overfitting" },
            },
        },
    },
};

pub const loss_surface: HelpTopic = .{
    .title = "Loss surface",
    .pages = &.{
        .{
            .heading = "What the map shows",
            .paragraphs = &.{
                "The loss depends on all the weights of the network. This network has a few hundred, so the loss is a surface over a space with a few hundred dimensions. Training moves through that space towards lower loss.",
                "The picture is a two-dimensional slice of that space. The horizontal axis runs along the straight line from the starting weights (start) to the current weights (now). The vertical axis is a random direction at right angles to it.",
                "It is drawn like a relief map. The height is the loss, on a logarithmic scale. Colors run from blue and green for low loss, through yellow and brown, to pale for high loss. Each contour line joins points of equal loss, and every fourth line is drawn stronger. Lines close together mean the loss changes quickly there: a steep slope. The shading is as if the surface were lit from the upper left.",
                "The white line is the path training took, projected onto the slice. Only its two ends lie exactly in the slice.",
                "The slice is recomputed as the weights change, so the picture shifts during training.",
            },
        },
        .{
            .heading = "The next step",
            .paragraphs = &.{
                "The arrow at the current weights shows the next training step: the direction the weights are about to move and, to scale, how far.",
                "Gradient descent moves the weights against the gradient of the loss, which is the direction of steepest descent. On a contour map that direction crosses the contour lines at right angles, towards lower ground. The length of the step is the learning rate times the size of the gradient, so the steps shrink as the surface flattens near a minimum.",
                "The step shown is for one epoch: the learning rate times the sum of the gradients of all 400 points. Training actually takes 400 smaller steps, one per point, which add up to nearly the same thing.",
            },
        },
        .{
            .heading = "Reading the arrow",
            .paragraphs = &.{
                "Gradient size is the length of the gradient at the current weights: of the loss summed over the 400 points, with respect to all the weights. It shrinks as training nears a minimum. Step length is the learning rate times the gradient size: the full length of the step in weight space. The arrow shows only the part of the step that lies within the slice; the percentage says how large that part is. The rest points in directions the picture cannot show, so the arrow can look as if it does not head straight downhill.",
                "When the step is too short to see, the arrow is drawn longer and the factor is shown below the map.",
                "A region of low loss is called a minimum or a valley. Gradient descent uses only the local slope, so it moves downhill from wherever it starts and can end in different valleys from different starting weights.",
                "The Descent tab shows gradient descent in three dimensions: on models with only two weights, where the whole surface can be drawn, and for networks, whose training is replayed on a slice of their surface.",
            },
            .links = &.{
                .{ .label = "Li et al.: Visualizing the Loss Landscape of Neural Nets", .url = "https://arxiv.org/abs/1712.09913" },
                .{ .label = "Wikipedia: Gradient descent", .url = "https://en.wikipedia.org/wiki/Gradient_descent" },
                .{ .label = "Wikipedia: Contour line", .url = "https://en.wikipedia.org/wiki/Contour_line" },
            },
        },
    },
};

pub const descent: HelpTopic = .{
    .title = "Gradient descent",
    .pages = &.{
        .{
            .heading = "The method",
            .paragraphs = &.{
                "Training a model means finding weights that make its loss small. The loss is a number that measures how far the model's predictions are from the data. It depends on the weights, so it can be written as a function $L(w)$.",
                "If there are two weights, $L(w_1, w_2)$ is a surface: each point on the ground is one pair of weights, and the height above it is the loss with those weights. Training looks for the lowest point.",
                "Gradient descent finds it step by step. The gradient $\\nabla L(w)$ is the direction in which the loss rises fastest at the current weights. Each step moves the weights a short way in the opposite direction:",
                "$$ w ← w − η \\nabla L(w)",
                "$η$ (eta) is the learning rate. The step is long where the surface is steep and short where it is flat, and it is zero where the surface is level, such as at the bottom of a valley.",
                "Networks are trained the same way, with thousands or millions of weights in place of two. The first row of buttons selects models that really have two weights. The second row selects networks. Each is trained here, and its training is then replayed on a slice of its loss surface.",
            },
            .links = &.{
                .{ .label = "3Blue1Brown: Gradient descent, how neural networks learn", .url = "https://www.3blue1brown.com/lessons/gradient-descent/" },
                .{ .label = "Wikipedia: Gradient descent", .url = "https://en.wikipedia.org/wiki/Gradient_descent" },
            },
        },
        .{
            .heading = "Reading the views",
            .paragraphs = &.{
                "The contour map on the left and the surface on the right show the same thing. On the map each line joins weights with equal loss. Drag the surface to turn it.",
                "Colors run from blue and green for low loss, through yellow and brown, to pale for high loss. The height is the loss on a compressed (logarithmic) scale, so that the floor of a valley is not flattened by the much larger losses at the edges.",
                "The ball, and the filled square on the map, mark the current weights. The hollow square is where descent started and the white line is the path taken since. The arrow is the next step. For a model with two weights it points straight downhill, which on the map is across the contour lines at right angles. (The Ravine map shows $w_1$ and $w_2$ at different scales, so there the angle is not quite a right one.)",
                "The box at the top left shows the gradient at the current weights, and it changes with every step. $\\nabla L$ has one number per weight: how fast the loss rises when that weight grows. $|\\nabla L|$ is its size, the steepness of the surface there. The step is the learning rate $η$ times that. A network's gradient has one number for each of its weights, so for a network only its size is shown.",
                "The small picture at the top right shows the model itself with the current weights: what the ball's position means. Watch it while the ball moves. As the loss falls, the model fits its data better.",
                "Step takes one step. Start takes steps continuously (Space does the same). Reset returns to the start. For a model with two weights, click or drag on the map to start from somewhere else.",
            },
        },
        .{
            .heading = "Models with two weights",
            .paragraphs = &.{
                "These three are small enough that the whole loss surface is shown, with nothing left out. The small picture shows the 24 data points and the model's prediction as a line. The loss is the mean squared error: the average squared distance, measured vertically, from the points to the line.",
                "Bowl. Linear regression: a straight line $y = w_1 x + w_2$ is fitted to points whose $x$ values are spread around zero. $w_1$ is the slope of the line and $w_2$ its height. The surface is a bowl with one minimum, and descent goes almost straight to it.",
                "Ravine. The same line is fitted to points whose $x$ values lie between 0.5 and 2.5. Now a steeper line can be made to fit almost as well by lowering it, so there is a long, narrow valley of weights that fit nearly equally well. Descent jumps from wall to wall and moves along the floor slowly. Centering the inputs around zero turns the ravine back into the bowl, which is one reason inputs are normalized before training.",
                "Saddle. The model is $y = w_2 tanh(w_1 x)$: a network with one hidden neuron. Its surface has two minima that are equally good, because reversing the sign of both weights gives the same predictions. Between them, at the origin, is a saddle point: level ground that is not a minimum. Which minimum descent reaches depends on where it starts.",
            },
            .links = &.{
                .{ .label = "Wikipedia: Linear regression", .url = "https://en.wikipedia.org/wiki/Linear_regression" },
                .{ .label = "Wikipedia: Saddle point", .url = "https://en.wikipedia.org/wiki/Saddle_point" },
            },
        },
        .{
            .heading = "Network surfaces",
            .paragraphs = &.{
                "Spiral, Circles and XOR are the classifiers of the 2D Classifier tab: a network with 354 weights that learns to separate two classes of points. Digits is a network with 12,730 weights that reads the handwritten digits of the MNIST dataset.",
                "A surface over that many weights cannot be drawn, so a slice of it is shown: the loss on a flat plane through the space of all the weights. The program trains the network once, from random starting weights, by the same stochastic gradient descent as on the other tabs, and records the weights along the way.",
                "The plane is then laid through the weights training started from (the hollow square) and the weights it ended with (marked end). Two points leave a plane free to turn about the line between them. It is turned to the side on which the route strayed farthest from that line, so that it holds as much of the route as a plane can.",
                "Every place on the surface is one complete set of weights for the network, and its height is the loss of the network with those weights on its training data. Nothing is drawn from a formula. The network is trained when you select the surface. New run trains another, from new random weights, so the surface is different every time.",
                "Learning rate and Rate schedule are those of this training. Change them and press New run to train with them.",
                "For Digits, the network is trained on 10,000 images for two epochs, and the loss shown is measured on 400 of them.",
            },
            .links = &.{
                .{ .label = "Li et al.: Visualizing the Loss Landscape of Neural Nets", .url = "https://arxiv.org/abs/1712.09913" },
            },
        },
        .{
            .heading = "The route of training",
            .paragraphs = &.{
                "The white line is the route the weights of the network really took, and Start replays it. Each step is one epoch of training for the classifiers of points, and 100 images for Digits.",
                "The small picture shows the network as it was at that moment: the region it assigns to each class of points, or its answers for nine digits (green if right, red if wrong). Loss and Accuracy are those of that network on its training data.",
                "The route does not lie in the plane. Training moves the weights in all 354 or 12,730 directions at once, and a plane has two. What is drawn is the shadow of the route: for each moment, the place on the plane nearest to the weights the network had. Only the start and the end are exactly on the plane.",
                "So the ground under the ball is not quite the ground training stood on. Loss is the loss the network really had. On plane is the loss at the ball's place on the surface. The two agree at the start and at the end and differ in between. Where the line seems to cross a rise, training did not climb it: it went around, outside the plane.",
                "The note beside the heading says how much of the route the plane holds: of the route's squared distance from the end, the share that lies along the plane. The closer to 100%, the more faithful the picture.",
                "The arrow is the next recorded step. It does not have to point downhill on the surface, for the same reason, and because training corrects the weights after every single point or image. Each correction suits that one example, so the route wobbles.",
            },
        },
        .{
            .heading = "The learning rate",
            .paragraphs = &.{
                "The learning rate decides how far each step goes, and it has to suit the surface.",
                "Too small, and descent is slow: try 0.01 on the bowl.",
                "Larger, and a step can cross the bottom of the valley and land on the opposite slope. Descent then zigzags. Try 0.9 on the bowl.",
                "Too large, and each step lands higher than the last. The loss grows without limit: descent has diverged. Try 1.1 on the bowl.",
                "The limit is set by the steepest direction of the surface. In the ravine the steep walls force a small learning rate, which is then far too small for the flat floor. This is the main weakness of plain gradient descent. Methods such as momentum and Adam were developed to deal with it.",
                "On the two-weight models the learning rate can be changed while descent runs. A network is trained before it is shown, so there a changed learning rate takes effect when you press New run.",
                "Rate schedule changes the learning rate from step to step. It has its own help.",
            },
            .links = &.{
                .{ .label = "Distill: Why Momentum Really Works", .url = "https://distill.pub/2017/momentum/" },
                .{ .label = "Wikipedia: Learning rate", .url = "https://en.wikipedia.org/wiki/Learning_rate" },
            },
        },
    },
};
