# Regression

```{admonition} In this chapter
:class: tip
How regression models are trained by gradient descent, why flexible models overfit and how regularisation helps, how decision trees and tree ensembles work, how to tune and interpret them, and how to avoid leakage between similar compounds.
```

## Regression revisited

In Chapter 2 we met the linear model $\hat{y} = \mathbf{w} \cdot \mathbf{x} + b$ and the mean squared error loss. In this chapter we look more closely at how models are trained, what limits them, and how to build models that capture non-linear relations. The running example is the band gap, predicted from composition features.

## Gradient descent

Training means finding the parameters that minimise the loss. For the linear model there is an exact formula, but for almost every other model, including all neural networks, there is not. Instead we search for the minimum step by step.

Picture the loss as a landscape over all possible values of the parameters. The gradient $\nabla L$ is a vector that points in the direction in which the loss increases fastest. To go downhill, we take a small step in the opposite direction:

$$\mathbf{w} \leftarrow \mathbf{w} - \eta \, \nabla L(\mathbf{w}).$$

Repeating this step moves the parameters steadily towards a minimum. This is gradient descent.

The step size $\eta$, called the learning rate, is a delicate choice. Too small, and training takes forever. Too large, and each step overshoots the valley, so the loss jumps around or even grows. In practice the learning rate is chosen by trial, and you will see both failures in the lab.

```{admonition} Worked example: one gradient descent step
:class: note
Take the loss $L(w) = (w - 2)^2$, whose minimum is at $w = 2$. Its gradient is $dL/dw = 2(w - 2)$. Start at $w = -1$ with learning rate $\eta = 0.3$. The gradient there is $2(-1 - 2) = -6$, so

$$w \leftarrow -1 - 0.3 \times (-6) = 0.8.$$

One step has moved $w$ from 3 units away from the minimum to 1.2 units away. With $\eta = 1.1$ the same step would give $w = 5.6$, further away than before.
```

```{figure} figures/n5_gd.png
:width: 100%

Eight steps of gradient descent on the same loss, starting from the blue point, with three learning rates. Too small: slow progress. About right: fast convergence. Too large: each step overshoots and the weight bounces from side to side.
```

For large datasets, computing the gradient over every example at each step is expensive. Stochastic gradient descent estimates the gradient from a small random subset, a mini-batch, at each step. The estimates are noisy, but they are cheap, and on average they point the right way. This is how neural networks are trained.

## From straight lines to curves

A linear model can only represent straight-line trends. A simple way to add flexibility is to include powers of the features as additional features: $x^2$, $x^3$ and so on. The model is still linear in its weights, so it is trained in the same way, but the fitted function can now bend. This is polynomial regression.

More flexibility lets the model fit the training data better. Fit a polynomial of high enough degree, and it will pass through every training point. But between and beyond those points it may oscillate wildly, giving absurd predictions for new materials. This is overfitting in its clearest form.

## The bias-variance trade-off

Prediction error on new data has two main sources besides irreducible noise. Bias is error from assumptions that are too simple: a straight line fitted to a curved trend misses systematically, however much data you have. Variance is error from sensitivity to the particular training examples: a very flexible model fitted to a different sample of data would give a very different curve.

Simple models have high bias and low variance; flexible models have low bias and high variance. As flexibility increases, the training error keeps falling, but the error on new data first falls and then rises again. The best model sits at the bottom of that curve, and the validation set or cross-validation is how we find it.

```{figure} figures/n5_biasvar.png
:width: 80%

Training and test error against model flexibility, averaged over many random samples of noisy data from the same curve. Training error falls steadily. Test error falls, then rises once the model starts fitting noise.
```

## Regularisation

Rather than limiting flexibility by choosing a simpler model, we can keep a flexible model but discourage it from using its flexibility unless the data demand it. This is regularisation. It works by adding a penalty on the size of the weights to the loss.

Ridge regression adds the sum of squared weights:

$$L_{\text{ridge}} = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2 + \alpha \sum_j w_j^2.$$

Lasso regression adds the sum of absolute values:

$$L_{\text{lasso}} = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2 + \alpha \sum_j |w_j|.$$

The strength $\alpha$ sets the balance between fitting the data and keeping the weights small. Both shrink the weights, but they behave differently. Ridge shrinks all weights smoothly. Lasso tends to set many weights exactly to zero, so it also selects features, which is useful when you have many more features than you need.

```{figure} figures/n5_ridge_lasso.png
:width: 100%

How the eight weights of a linear model change as the regularisation strength grows (synthetic data in which only four features truly matter). Ridge shrinks every weight gradually; Lasso sets the unimportant weights to exactly zero.
```

## Decision trees

A decision tree takes a completely different approach. It predicts by asking a series of yes-or-no questions about the features, such as "is the mean electronegativity greater than 2.1?", following one branch or the other until it reaches a leaf. The prediction is the average target value of the training examples in that leaf.

The tree is built greedily. At each step, the algorithm tries every feature and every threshold and chooses the split that most reduces the error in the two resulting groups. It repeats this in each group until a stopping rule is reached, such as a maximum depth.

Trees have attractive properties. They capture non-linear relations and interactions between features naturally. They need no feature scaling, because each question compares a feature with a threshold. And a small tree can be read and understood by a person. Their weakness is that a deep tree overfits badly, and small changes in the data can produce a very different tree.

```{figure} figures/n5_tree.png
:width: 100%

A decision tree of depth two on synthetic data. Left: the two splits divide feature space into three rectangles, and every compound in a rectangle receives the same prediction. Right: the same tree drawn as a sequence of questions.
```

## Tree ensembles

Combining many trees overcomes this weakness. Two strategies dominate.

A random forest trains hundreds of deep trees, each on a random sample of the training data drawn with replacement, and each considering only a random subset of features at every split. The individual trees overfit in different ways, and when their predictions are averaged, much of that error cancels. This strategy of averaging models trained on resampled data is called bagging.

Gradient boosting builds trees one after another. Each new tree, usually a shallow one, is trained to predict the errors left by the ensemble so far, and its prediction is added with a small weight, the learning rate. Step by step, the ensemble corrects its own mistakes. XGBoost and LightGBM are widely used implementations.

On tabular data of the size common in materials science, from hundreds to tens of thousands of examples, tree ensembles are among the most accurate methods available, and they are the standard against which other methods should be compared.

```{admonition} Key idea
:class: important
A single tree is easy to read but unstable. Averaging many trees (random forest) or adding many small corrections (boosting) gives accurate and robust models for tabular data.
```

## Hyperparameters and grid search

Some settings are not learned from the data but must be chosen before training: the regularisation strength $\alpha$, the depth of the trees, the number of trees, the learning rate of boosting. These are hyperparameters. Grid search tries every combination from a list of candidate values, scores each with cross-validation on the training set, and keeps the best. Random search, which samples combinations at random, is often more efficient when there are many hyperparameters. Either way, the test set must not be used.

## Interpreting models

An accurate model is more useful if we understand why it predicts what it does. Interpretation can reveal physical insight, and it can expose models that succeed for the wrong reasons.

Feature importance in tree ensembles measures how much each feature contributes to reducing the error across all splits. It gives a global ranking, but it says nothing about the direction of an effect, and it can be misleading when features are correlated.

SHAP values give a more detailed picture. For each individual prediction, they split the difference between that prediction and the average prediction into a contribution from each feature. The method is based on Shapley values from cooperative game theory, which share a payout fairly among players according to their contributions. For tree ensembles, SHAP values can be computed exactly and efficiently. A summary plot of SHAP values over a dataset shows which features matter most and whether high values of a feature push predictions up or down.

Interpretation shows what the model has learned, not necessarily what is physically true. A feature can appear important simply because it is correlated with the real cause.

## Leakage between similar compounds

Materials datasets often contain close relatives: the same compound in several entries, or compounds of the same elements in different ratios, such as a family of lithium iron oxides. With a random split, relatives end up on both sides, and the model can score well by recognising a family it has already seen. Its test error then overstates how well it would do on genuinely new chemistry.

A group split prevents this. Each compound is assigned to a group, for example its chemical system, and whole groups are placed on one side of the split. The error from a group split is usually higher, and it is the more honest estimate of performance when the goal is to discover materials unlike those already known.

## Outlook: symbolic regression

Tree ensembles are accurate but opaque. Symbolic regression aims for interpretable models by searching for an explicit formula. The SISSO method builds a very large pool of candidate descriptors by combining elemental properties with mathematical operations such as addition, multiplication, exponentials and square roots, then selects the few combinations that best predict the target. The result is a short equation that a scientist can examine and relate to physical mechanisms. The price is usually lower accuracy than a tree ensemble and considerable computing time.

## Key terms

Gradient, gradient descent, learning rate, stochastic gradient descent, mini-batch, polynomial regression, bias, variance, bias-variance trade-off, regularisation, Ridge, Lasso, decision tree, leaf, random forest, bagging, gradient boosting, XGBoost, hyperparameter, grid search, feature importance, SHAP, Shapley value, group split, symbolic regression, SISSO.

## Check your understanding

1. What happens during gradient descent if the learning rate is too large?
2. A polynomial model of degree 10 has a much lower training error and a much higher test error than one of degree 2. Which has higher variance?
3. Why does Lasso tend to produce models that use fewer features than Ridge?
4. Why do decision trees not need feature scaling?
5. Explain in one sentence each how a random forest and gradient boosting combine trees.
6. A SHAP summary plot shows that high values of mean electronegativity increase the predicted band gap. Does this prove that electronegativity causes larger band gaps? Explain.
7. Why is the error from a group split usually higher than from a random split?

## Further reading

- ISLP Chapter 3 (Linear Regression), Chapter 6 (Linear Model Selection and Regularization) and Chapter 8 (Tree-Based Methods), [An Introduction to Statistical Learning](https://statlearning.com).
- S. M. Lundberg and S.-I. Lee, [A unified approach to interpreting model predictions](https://arxiv.org/abs/1705.07874), Advances in Neural Information Processing Systems 30 (2017).
- R. Ouyang, S. Curtarolo, E. Ahmetcik, M. Scheffler and L. M. Ghiringhelli, [SISSO: A compressed-sensing method for identifying the best low-dimensional descriptor in an immensity of offered candidates](https://journals.aps.org/prmaterials/abstract/10.1103/PhysRevMaterials.2.083802), Physical Review Materials 2, 083802 (2018).
