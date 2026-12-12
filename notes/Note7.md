# Neural Networks

```{admonition} In this chapter
:class: tip
How artificial neurons combine into networks, how backpropagation and modern optimisers train them, how to stop them overfitting, and how convolutional networks process spectra and images.
```

## Why neural networks?

In the first half of the course, we decided which features a model should see, and the model learned how to weigh them. A neural network goes a step further. It is built from many simple units arranged in layers, and each layer learns to combine the outputs of the layer before it into new, more useful quantities. In effect, the network learns its own features.

This idea, scaled up to millions or billions of parameters, underlies almost every recent advance in AI: image recognition, speech recognition, large language models and, in materials science, graph networks and machine-learning interatomic potentials. This chapter covers the foundations that all of these share.

## The artificial neuron

A single artificial neuron does something very simple. It takes inputs $x_1, \dots, x_d$, computes a weighted sum plus a bias, exactly like the linear model, and passes the result through a non-linear activation function $\sigma$:

$$h = \sigma(\mathbf{w} \cdot \mathbf{x} + b).$$

The activation function is the crucial ingredient. Common choices are the rectified linear unit, $\text{ReLU}(z) = \max(0, z)$, which passes positive values and blocks negative ones; the sigmoid, which squeezes values into the range 0 to 1; the hyperbolic tangent, which squeezes them into $-1$ to 1; and smooth variants of ReLU such as SiLU. ReLU and its relatives are the default in most modern networks because they are cheap and train well.

```{admonition} Worked example: one neuron
:class: note
Inputs $\mathbf{x} = (1.0, 2.0, -1.0)$, weights $\mathbf{w} = (0.5, -0.2, 0.3)$, bias $b = 0.1$. The weighted sum is

$$z = 0.5 - 0.4 - 0.3 + 0.1 = -0.1.$$

With a ReLU activation the output is $h = \max(0, -0.1) = 0$: this neuron is silent for this input. With a sigmoid it would be $\sigma(-0.1) \approx 0.48$.
```

```{figure} figures/n7_neuron.png
:width: 85%

A single artificial neuron: a weighted sum of the inputs plus a bias, passed through an activation function.
```

## From neurons to networks

Place many neurons side by side, each with its own weights but the same inputs, and you have a layer. Feed the outputs of one layer into the next, and you have a multilayer perceptron (MLP), the basic feedforward neural network. The input layer receives the features, one or more hidden layers transform them, and the output layer produces the prediction: a single number for regression, or one probability per class for classification.

```{figure} figures/n7_mlp.png
:width: 75%

A multilayer perceptron with four input features, two hidden layers of five neurons and one output. Every neuron is connected to every neuron in the next layer.
```

Without activation functions, a stack of layers would collapse into a single linear model, because a linear function of a linear function is still linear. With them, the network can represent curved, complex relations. In fact, a network with one hidden layer of enough neurons can approximate any reasonable continuous function as closely as we like, a result known as the universal approximation theorem. In practice, deeper networks with several hidden layers learn such functions far more efficiently than very wide shallow ones, which is the origin of the term deep learning.

A network has many parameters. A layer that maps 128 inputs to 64 outputs alone has $128 \times 64 + 64 = 8{,}256$ weights and biases. All of them are learned from data.

## Training: the forward and backward pass

Training a neural network uses the gradient descent of Chapter 5. In the forward pass, a mini-batch of examples flows through the network to produce predictions, and the loss is computed, for instance the mean squared error for regression or the cross-entropy for classification. We then need the gradient of the loss with respect to every weight in the network.

Backpropagation computes these gradients efficiently. The loss depends on the output layer, which depends on the layer before it, and so on back to the input. The chain rule of calculus lets us compute the gradient for the last layer first, then reuse it to compute the gradient for the layer before, and so on, working backwards through the network. The cost of the backward pass is about the same as that of the forward pass, however many weights there are. That efficiency is what makes it possible to train networks with millions of parameters.

Modern libraries such as PyTorch do all of this automatically. They record every operation in the forward pass and, when asked, apply the chain rule backwards to produce all the gradients. This automatic differentiation will reappear in Chapter 9, where it turns a predicted energy into forces on atoms.

## Optimisers, epochs and mini-batches

Plain stochastic gradient descent works, but more refined optimisers usually train faster and more reliably. The most widely used, Adam, keeps a running average of recent gradients and of their sizes, and uses them to adapt the step size for each parameter individually. Its default settings work well for a wide range of problems, which makes it a good first choice.

Training is organised in epochs. In each epoch the training data are shuffled and divided into mini-batches, and the network takes one optimisation step per mini-batch. A typical training run lasts tens to hundreds of epochs. Plotting the training and validation losses after each epoch, the learning curves, is the single most useful diagnostic of how training is going.

## Keeping networks from overfitting

Neural networks have so many parameters that they can easily memorise their training data. Several techniques help them generalise.

Early stopping is the simplest. The validation loss is checked after every epoch; when it has not improved for a set number of epochs, called the patience, training stops and the weights from the best epoch are restored. The learning curves show why this works: the training loss keeps falling, but beyond a certain point the validation loss starts to rise as the network begins to memorise.

Weight decay adds a penalty on large weights to the loss, just like Ridge regression. Dropout randomly switches off a fraction of the neurons at each training step, so that the network cannot rely too heavily on any single neuron and must spread what it learns. At prediction time all neurons are used.

```{figure} figures/n7_learning_curves.png
:width: 80%

Typical learning curves. The training loss keeps falling, while the validation loss reaches a minimum and then rises as the network starts to overfit. Early stopping keeps the weights from the best epoch and stops after the patience window.
```

Finally, more data is the most effective remedy of all, which is why pretrained models, trained once on very large datasets, are so valuable.

```{admonition} Key idea
:class: important
Always plot the training and validation losses. They tell you whether the network is still learning, has converged, or has started to memorise.
```

## Neural networks or trees?

On tabular data of modest size, such as a few thousand compounds described by Magpie features, a carefully tuned tree ensemble is often as accurate as a neural network, or more so, and it is easier to train. Neural networks pay off in two situations: when there is a lot of data, and when the input does not fit naturally into a fixed-length table. Spectra, images, graphs and text are all of this kind. The rest of the course is largely about such inputs.

## Convolutional neural networks

An MLP treats every input as unrelated to every other. For a spectrum or an image, that throws away essential information: neighbouring points belong together, and a peak or an edge means the same thing wherever it appears.

A convolutional neural network (CNN) is built around this insight. Its basic operation, the convolution, slides a small filter, a short list of weights for a 1D signal or a small grid for an image, across the input. At each position it computes a weighted sum of the values under the filter. Where the local pattern resembles the filter, the output is large. A convolutional layer contains many filters, each learning to detect a different pattern, and the same filter weights are used at every position, which makes the layer economical and means a pattern is recognised wherever it occurs.

Stacking convolutional layers builds a hierarchy: early layers detect simple local patterns, such as single peaks or edges, and later layers combine them into more complex ones, such as characteristic groups of peaks or shapes. Pooling layers, which summarise small regions, for example by their maximum, progressively reduce the size of the data. Finally, one or more ordinary dense layers turn the result into a prediction.

```{figure} figures/n7_conv.png
:width: 100%

A one-dimensional convolution. A filter (middle) slides along a noisy signal with two peaks (top). The output (bottom) is large where the signal matches the filter's shape, here at both peaks, regardless of their position.
```

In materials science, CNNs are applied to X-ray diffraction patterns, where they can identify phases or classify crystal systems, to spectra of many kinds, and to microscopy images, where they find grains, defects, particles or phases. They are also an important stepping stone: the graph networks of the next chapter generalise the idea of a local, shared filter from regular grids to the irregular connectivity of atoms in a crystal.

## Key terms

Neuron, activation function, ReLU, sigmoid, layer, hidden layer, multilayer perceptron, universal approximation theorem, deep learning, forward pass, backpropagation, chain rule, automatic differentiation, Adam, epoch, mini-batch, learning curve, early stopping, patience, weight decay, dropout, convolution, filter, convolutional neural network, pooling.

## Check your understanding

1. Why does a network without activation functions reduce to a linear model?
2. How many weights and biases does a layer mapping 132 inputs to 128 outputs have?
3. Explain in your own words why backpropagation is efficient.
4. Sketch the training and validation learning curves of a network that overfits, and mark where early stopping would stop.
5. What does dropout do during training, and what happens at prediction time?
6. You have 2,000 compounds with Magpie features. Would you expect a neural network to beat XGBoost? Explain.
7. Why is a CNN better suited than an MLP to classifying XRD patterns?

## Further reading

- ISLP Chapter 10 (Deep Learning), [An Introduction to Statistical Learning](https://statlearning.com).
- A. D. White, "Deep Learning Overview" and "Standard Layers", [Deep Learning for Molecules and Materials](https://dmol.pub).
- I. Goodfellow, Y. Bengio and A. Courville, [Deep Learning](https://www.deeplearningbook.org) (MIT Press, 2016).
