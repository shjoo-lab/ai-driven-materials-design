# Machine Learning Basics

```{admonition} In this chapter
:class: tip
What it means for a machine to learn, the three main kinds of learning problem, the small amount of mathematics we need, and, most importantly, how to judge honestly whether a model is any good.
```

## Learning from examples

Suppose you want a program that estimates the melting point of an element. The traditional approach is to write the rule yourself: perhaps start from a typical value, add something for elements in the middle of the transition series, subtract something for the alkali metals, and so on. You would soon find that every rule has exceptions, and that the program becomes a tangle of special cases.

Machine learning turns this around. Instead of writing the rule, you collect examples, here elements whose melting points are known, and let an algorithm find a rule that reproduces them. If the examples are representative and the algorithm is suitable, the rule it finds will also work for cases it has not seen.

Each example has two parts. The features, written as a vector $\mathbf{x}$, are the quantities we know in advance, such as atomic number, atomic radius and electronegativity. The target $y$ is the quantity we want to predict, here the melting point. A machine-learning model is a function $f$ that takes features and returns a prediction, $\hat{y} = f(\mathbf{x})$. The hat on $\hat{y}$ distinguishes the prediction from the true value $y$. Learning, or training, means choosing $f$ so that $\hat{y}$ is close to $y$ for the examples we have.

```{admonition} Example: one row of training data
:class: note
| Element | Atomic number | Radius (Å) | Electronegativity | Melting point (K) |
|---|---|---|---|---|
| Fe | 26 | 1.40 | 1.83 | 1811 |

The first four columns are the features $\mathbf{x}$; the melting point is the target $y$. A trained model receives only the features of a new element and returns $\hat{y}$.
```

## Three kinds of problem

Machine-learning problems come in three broad families, and recognising which one you face is the first step of any project.

In regression the target is a number on a continuous scale: a band gap in eV, a formation energy in eV per atom, a melting point in kelvin. The question is "how much?".

In classification the target is a category: metal or non-metal, stable or unstable, cubic or tetragonal. The question is "which one?". Many classifiers also return a probability for each category, which is often more useful than the category alone.

Regression and classification are both examples of supervised learning, because every training example comes with the correct answer, as if a supervisor had labelled it.

In unsupervised learning there is no target at all. We have only the features, and we ask the algorithm to find structure in them: groups of similar materials, or a simple two-dimensional map of a high-dimensional dataset. Unsupervised learning is useful for exploring data before we know what questions to ask.

```{figure} figures/n2_problem_types.png
:width: 100%

The three kinds of machine-learning problem. Left: regression predicts a number. Middle: classification predicts a category, separated here by a boundary. Right: unsupervised learning looks for structure, such as groups, without any labels.
```

The course covers all three. Regression comes first, in this chapter and in Chapter 5; classification and unsupervised learning follow in Chapter 6.

## A minimum of mathematics

You need surprisingly little mathematics to start, and what you need is mostly a way of writing things down compactly.

A material described by $d$ features is a vector,

$$\mathbf{x} = (x_1, x_2, \dots, x_d).$$

A dataset of $n$ materials stacks these vectors as the rows of a matrix $\mathbf{X}$ with $n$ rows and $d$ columns, and the targets form a vector $\mathbf{y}$ of length $n$. This is exactly the table you built in the Python lab: one row per element, one column per property.

The dot product of two vectors multiplies them element by element and adds the results,

$$\mathbf{w} \cdot \mathbf{x} = w_1 x_1 + w_2 x_2 + \dots + w_d x_d.$$

It appears everywhere in machine learning, because it is the simplest way to combine many features into one number, with each feature weighted by how much it matters.

Two summary statistics describe a set of numbers $y_1, \dots, y_n$. The mean $\bar{y} = \frac{1}{n}\sum_i y_i$ gives its centre. The standard deviation

$$\sigma = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \bar{y})^2}$$

gives its spread: roughly, how far a typical value lies from the mean. We will use these to put features on a common scale and to judge whether an error is large or small.

Finally, a little probability. Many quantities scatter around their mean in a bell-shaped normal distribution, for which about 68% of values lie within one standard deviation of the mean and about 95% within two. We return to this in Chapter 10, when we put error bars on predictions.

## The linear model

The simplest useful model predicts the target as a weighted sum of the features plus a constant,

$$\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b = \mathbf{w} \cdot \mathbf{x} + b.$$

The weights $w_j$ say how much each feature pushes the prediction up or down, and the bias $b$ shifts all predictions together. Training a linear model means choosing $\mathbf{w}$ and $b$.

To choose them we need a way of scoring how wrong a model is. This score is the loss. The usual loss for regression is the mean squared error,

$$L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2.$$

Squaring makes every error positive and punishes large errors more than small ones. Training finds the weights that make the loss as small as possible. For the linear model this can be done exactly with a formula; for most other models it is done step by step, with the gradient descent you will meet in Chapter 5.

The linear model is limited: it can only represent trends that are straight lines, or flat planes in many dimensions. But it is fast, it is easy to interpret, and it is an essential first step. If a sophisticated model cannot beat a linear one, something is wrong.

```{admonition} Worked example: a linear prediction
:class: note
Suppose a trained model for melting point uses two features, the group number $x_1$ and the period $x_2$, with weights $w_1 = 60$ K, $w_2 = 150$ K and bias $b = 200$ K. For an element in group 8, period 4:

$$\hat{y} = 60 \times 8 + 150 \times 4 + 200 = 480 + 600 + 200 = 1280 \text{ K}.$$

The numbers are made up for illustration, but the arithmetic is exactly what a linear model does.
```

## Fitting is not the same as predicting

Here is the central idea of this chapter. A model that fits its training data well is not necessarily a good model. What we care about is how well it predicts materials it has never seen.

The two can be very different. Imagine a model so flexible that it can memorise every example: given an element it has seen, it returns the stored melting point exactly. Its training error is zero. Given a new element, it has nothing sensible to say. This failure is called overfitting. The model has learned the noise and quirks of its particular examples rather than the underlying pattern.

The opposite failure, underfitting, happens when the model is too simple to capture a real pattern, such as a straight line fitted to a curved trend. Then the error is high on both the training data and new data. Good modelling means finding a model flexible enough to capture the pattern but not so flexible that it memorises noise. We return to this balance, the bias-variance trade-off, in Chapter 5.

```{figure} figures/n2_fitting.png
:width: 100%

The same twelve noisy data points fitted by models of increasing flexibility. A straight line misses the trend (underfitting). A cubic follows it. A polynomial with as many parameters as data points passes through every point but swings wildly between them (overfitting).
```

## Train, validation and test sets

Because training error is a poor guide, we must measure performance on data the model has not seen. The standard practice is to split the data before doing anything else.

The training set, usually the largest part, is used to fit the model. The validation set is used to compare different models and to choose settings, such as how flexible a model should be. The test set is put aside and used only once, at the very end, to report how well the final model performs.

Why three sets rather than two? Every time you look at a result and change something, you learn a little about the data you evaluated on. If you tune a model many times against the test set, you will gradually, without meaning to, choose a model that happens to suit those particular test examples. The reported test error will then be too optimistic. Keeping the test set locked away until the end protects you from fooling yourself.

A common split is about 70% for training, 15% for validation and 15% for testing, but the right proportions depend on how much data you have.

```{figure} figures/n2_splits.png
:width: 100%

Top: a hold-out split. Bottom: 5-fold cross-validation, in which each fold takes a turn as the evaluation set while the model is trained on the other four.
```

## Cross-validation

With small datasets, such as the 80 or so elements in our melting-point example, a single split is risky. Whether a few unusual elements land in the training or the test set can change the result a lot.

k-fold cross-validation reduces this luck. The data are divided into $k$ equal parts, or folds. The model is trained on $k-1$ folds and evaluated on the remaining one, and this is repeated $k$ times so that every fold serves once as the evaluation set. The $k$ scores are then averaged. With $k = 5$, every example is used for evaluation exactly once and for training four times.

Cross-validation gives not only an average score but also a spread. If the five scores are 480, 510, 450, 520 and 490 K, the model is consistent. If they are 200, 900, 350, 700 and 300 K, the average hides a model whose performance depends heavily on which examples it sees. Always report both the mean and the variation.

```{admonition} Key idea
:class: important
Never judge a model by its training error. Judge it on data it has not seen, and keep the test set untouched until the very end.
```

## Measuring error

Several metrics summarise how far predictions are from the truth, and each answers a slightly different question.

The mean absolute error,

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|,$$

is the average size of the error in the units of the target. An MAE of 300 K means predictions are off by 300 K on average. It is the easiest metric to explain to anyone.

The root mean squared error,

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2},$$

is also in the units of the target but gives more weight to large errors. If the RMSE is much larger than the MAE, a few predictions are badly wrong.

The coefficient of determination,

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2},$$

compares the model with the simplest possible prediction, the mean $\bar{y}$. A value of 1 means perfect predictions, 0 means no better than always predicting the mean, and a negative value means worse than the mean. $R^2$ has no units, which makes it convenient for comparing different targets, but it can hide errors that are large in absolute terms.

A parity plot, with true values on one axis and predicted values on the other, shows all of this at a glance. A perfect model puts every point on the diagonal.

```{admonition} Worked example: computing the metrics by hand
:class: note
Three elements have true melting points of 1000, 1500 and 2000 K, and a model predicts 1100, 1400 and 2300 K. The errors are $-100$, $+100$ and $-300$ K.

- MAE $= (100 + 100 + 300)/3 \approx 167$ K.
- RMSE $= \sqrt{(100^2 + 100^2 + 300^2)/3} = \sqrt{36{,}667} \approx 191$ K. It is larger than the MAE because the one large error counts more.
- The mean of the true values is 1500 K, so $\sum (y_i - \bar{y})^2 = 500^2 + 0 + 500^2 = 500{,}000$, and $\sum (y_i - \hat{y}_i)^2 = 110{,}000$. Hence $R^2 = 1 - 110{,}000/500{,}000 = 0.78$.
```

## Always compare with a baseline

A number on its own means little. Is an MAE of 700 K good? It depends on the alternative. The simplest alternative, called a baseline, is a model that ignores the features and always predicts the mean of the training targets. Any model worth using must clearly beat it. In more advanced work, the baseline is often the best existing method, and the question becomes whether a new model improves on it.

```{figure} figures/n2_parity.png
:width: 100%

Parity plots for synthetic melting-point data. Left: the baseline predicts the mean for every element, so all points lie on a horizontal line and $R^2 = 0$. Right: a useful model places points close to the diagonal.
```

## Data leakage

Data leakage occurs when information from the evaluation data sneaks into training, making a model look better than it really is. It is one of the most common errors in published machine-learning work, and it takes many forms. Scaling features using statistics computed from the whole dataset, including the test set, is a subtle example. In materials science, a frequent cause is near-duplicates: the same compound measured twice, or compounds of the same elements in slightly different ratios, ending up on both sides of a split. The model then succeeds by recognising relatives rather than by learning chemistry. We will see how to guard against this with group splits in Chapter 5.

## Key terms

Feature, target, model, prediction, training, regression, classification, supervised learning, unsupervised learning, vector, matrix, dot product, mean, standard deviation, normal distribution, linear model, weight, bias, loss, mean squared error, overfitting, underfitting, training set, validation set, test set, k-fold cross-validation, MAE, RMSE, $R^2$, parity plot, baseline, data leakage.

## Check your understanding

1. For each task, say whether it is regression, classification or unsupervised learning: predicting the bulk modulus of an alloy; deciding whether a compound is magnetic; grouping 10,000 oxides into families of similar chemistry.
2. Write out $\mathbf{w} \cdot \mathbf{x} + b$ for $\mathbf{w} = (2, -1)$, $\mathbf{x} = (3, 4)$ and $b = 5$.
3. A model has a training MAE of 20 K and a test MAE of 600 K. What has probably happened?
4. Explain why tuning a model repeatedly against the test set gives an over-optimistic result.
5. Two models have the same MAE but different RMSE. What does this tell you about their errors?
6. A model has $R^2 = -0.2$ on the test set. Should you use it? Explain.
7. Describe one way data leakage can occur in a materials dataset.

## Further reading

- ISLP Chapter 2 (Statistical Learning) and Chapter 5 (Resampling Methods), [An Introduction to Statistical Learning](https://statlearning.com).
- [scikit-learn user guide: cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).
- S. Kapoor and A. Narayanan, [Leakage and the reproducibility crisis in machine-learning-based science](https://doi.org/10.1016/j.patter.2023.100804), Patterns 4, 100804 (2023).
