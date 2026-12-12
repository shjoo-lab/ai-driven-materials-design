# Classification and Clustering

```{admonition} In this chapter
:class: tip
Four classic classifiers and the ideas behind them, how to evaluate a classifier beyond accuracy, how clustering finds groups without labels, and how dimensionality reduction lets us see high-dimensional materials data.
```

## Classification

In classification the target is a category rather than a number: metal or non-metal, stable or unstable, one of several crystal systems. With two categories we speak of binary classification, and it is common to call one class positive, labelled 1, and the other negative, labelled 0. Most classifiers can also return a probability for each class, and a threshold, usually 0.5, turns that probability into a decision.

The running example is predicting whether a compound is a metal from its composition. We meet four classifiers, each built on a different idea.

## k-nearest neighbours

The simplest idea is to trust the neighbours. To classify a new compound, k-nearest neighbours (kNN) finds the $k$ training compounds whose feature vectors are closest to it, usually by Euclidean distance, and takes a majority vote of their labels. There is no training step at all: the model is the training data.

kNN expresses directly the chemist's intuition that similar materials behave similarly. Its results depend on what "close" means, so features must be standardised, otherwise the features with the largest numbers dominate the distance. The choice of $k$ is a bias-variance trade-off: small $k$ follows the data closely and is sensitive to noise, large $k$ gives smoother but blunter decisions. kNN also becomes slow with very large datasets and struggles in very many dimensions, where all points tend to be far from each other.

```{figure} figures/n6_knn_sigmoid.png
:width: 100%

Left and middle: decision regions of kNN on the same data. With $k = 1$ the boundary follows individual points; with $k = 15$ it is smoother. Right: the sigmoid function used by logistic regression turns any number into a probability.
```

## Logistic regression

Logistic regression is the classification counterpart of linear regression. It computes a weighted sum of the features, $z = \mathbf{w} \cdot \mathbf{x} + b$, exactly as before, and then passes it through the sigmoid function

$$\sigma(z) = \frac{1}{1 + e^{-z}},$$

which squeezes any number into the range from 0 to 1. The result is read as the probability that the compound belongs to the positive class.

Because the target is a category, the squared error is no longer the natural loss. Logistic regression is trained instead by minimising the cross-entropy loss, which heavily penalises confident predictions that turn out to be wrong. The decision boundary, where the probability is exactly 0.5, is a straight line or, in many dimensions, a flat plane. Logistic regression is fast, gives well-behaved probabilities and has interpretable weights, but it cannot capture curved boundaries without extra features.

```{admonition} Worked example: a logistic prediction
:class: note
A model gives $z = \mathbf{w} \cdot \mathbf{x} + b = 1.5$ for a compound. The predicted probability of being a metal is

$$\sigma(1.5) = \frac{1}{1 + e^{-1.5}} = \frac{1}{1 + 0.223} \approx 0.82.$$

With the usual threshold of 0.5, the compound is classified as a metal. A compound with $z = 0$ would sit exactly on the boundary, with probability 0.5.
```

## Decision trees for classification

Decision trees, introduced in Chapter 5, work for classification too. The leaves now hold class labels, or class proportions, instead of average values, and splits are chosen to make each group as pure as possible, that is, as close as possible to containing a single class. Common measures of impurity are the Gini index and entropy. Random forests and gradient boosting extend to classification in the same way as for regression, and they are often the most accurate choice on tabular data.

## Support vector machines

A support vector machine (SVM) looks for the boundary that separates the two classes with the widest possible margin, the empty band between the boundary and the nearest points of each class. Only those nearest points, the support vectors, determine where the boundary lies. A wide margin tends to generalise well to new data. When the classes overlap, a soft margin allows some points on the wrong side, with a penalty controlled by a hyperparameter.

On its own, this boundary is flat. The kernel trick removes that limitation. Imagine mapping every compound into a space with many more dimensions, where a flat boundary can separate classes that were tangled in the original space. Computing such a mapping explicitly would be expensive or impossible. But the SVM only ever needs similarities between pairs of points, and a kernel function computes those similarities directly, as if the mapping had been done. The most common choice, the radial basis function (RBF) kernel, measures similarity by how close two points are, with a length scale that sets how quickly similarity fades with distance. The result is a curved boundary in the original space at modest cost.

```{figure} figures/n6_kernel.png
:width: 100%

The idea behind the kernel trick. Left: in one dimension, class A sits between two groups of class B, so no single threshold separates them. Right: after mapping each point $x$ to $(x, x^2)$, a straight line separates the classes. A kernel achieves the same effect without computing the mapping.
```

Kernels are a recurring idea. The same kernels reappear in Gaussian process regression in Chapter 10, where they describe how strongly the properties of two materials are correlated.

## Evaluating classifiers

Accuracy, the fraction of correct predictions, is the obvious metric, but it can be badly misleading. If 90% of a dataset are metals, a model that always says "metal" scores 90% while learning nothing. Datasets with very unequal classes are called imbalanced, and they are common in materials discovery, where the interesting materials are usually rare.

A confusion matrix shows the full picture. For binary classification it counts four outcomes: true positives (TP), false positives (FP), true negatives (TN) and false negatives (FN). From these, more informative metrics follow.

```{figure} figures/n6_confusion.png
:width: 50%

A confusion matrix for a screening model on 1,000 compounds, of which 50 are positive. TN: true negatives, FP: false positives, FN: false negatives, TP: true positives.
```

Precision asks how many of the predicted positives are real:

$$\text{precision} = \frac{TP}{TP + FP}.$$

Recall asks how many of the real positives were found:

$$\text{recall} = \frac{TP}{TP + FN}.$$

There is usually a trade-off between them, controlled by the decision threshold. A screening study that must not miss any promising candidate cares most about recall; a study in which every false alarm costs an expensive synthesis cares most about precision. The F1 score, the harmonic mean of precision and recall, summarises both in one number.

```{admonition} Worked example: metrics from the confusion matrix
:class: note
From the matrix above:

- accuracy $= (860 + 30)/1000 = 0.89$,
- precision $= 30/(30 + 90) = 0.25$,
- recall $= 30/(30 + 20) = 0.60$,
- F1 $= 2 \times 0.25 \times 0.60/(0.25 + 0.60) \approx 0.35$.

The model finds just over half of the positives, and three out of four of its alarms are false. An accuracy of 89% hides this completely: a model that always predicted "negative" would score 95%.
```

The receiver operating characteristic (ROC) curve shows the trade-off across all thresholds, plotting the true positive rate against the false positive rate. The area under this curve, ROC-AUC, measures how well the model ranks positives above negatives. A value of 0.5 is no better than random guessing and 1.0 is perfect.

## Clustering

In clustering there are no labels. The goal is to find natural groups in the data. The most widely used algorithm is k-means. It places $k$ cluster centres, assigns each point to the nearest centre, moves each centre to the mean of its assigned points, and repeats until the assignments stop changing. The number of clusters $k$ must be chosen in advance, and the result can depend on the starting positions, so the algorithm is usually run several times. k-means works best for compact, roughly spherical groups of similar size.

```{figure} figures/n6_kmeans.png
:width: 100%

k-means with $k = 3$. The crosses are the cluster centres, which start in a poor position and move to the middle of the three groups after a few updates.
```

Clustering finds the strongest structure in the features, which is not necessarily the structure we care about. If we cluster compounds into two groups, there is no guarantee that the groups will correspond to metals and non-metals; they may instead separate light elements from heavy ones. When labels are known, measures such as the adjusted Rand index quantify how well clusters agree with them. This is the central limitation of unsupervised learning, and the reason labelled data are so valuable.

## Dimensionality reduction

A compound described by more than a hundred features lives in a space no one can picture. Dimensionality reduction maps the data to two or three dimensions so that we can look at it.

Principal component analysis (PCA) finds the directions along which the data vary the most, the principal components, and projects the data onto the first few. It is linear, fast and deterministic, and each component is a combination of the original features that can be inspected. Its limitation is that it can only find flat projections, so curved structure in the data may be squashed together.

```{figure} figures/n6_pca.png
:width: 60%

PCA on two correlated features. The first principal component (PC1) points along the direction of largest spread; the second (PC2) is perpendicular to it. Keeping only PC1 reduces two features to one while keeping most of the variation.
```

t-SNE and UMAP are non-linear methods designed for visualisation. Both try to place points that were neighbours in the original space close together on the page. t-SNE does this by matching probability distributions of neighbours in the two spaces; UMAP builds a graph of neighbours and finds a low-dimensional layout that preserves it. They often reveal clusters that PCA hides, and they are common in materials papers for mapping chemical space or the representations learned by neural networks.

They must be read with care. The sizes of clusters and the distances between them on a t-SNE or UMAP plot carry little meaning, because the methods deliberately distort large-scale distances to preserve local neighbourhoods. The picture also depends on settings, such as the perplexity in t-SNE or the number of neighbours in UMAP, and on the random seed. Use these maps to explore and to form hypotheses, and test any pattern you see with a quantitative method.

## Key terms

Binary classification, decision threshold, k-nearest neighbours, Euclidean distance, logistic regression, sigmoid, cross-entropy, Gini index, support vector machine, margin, support vector, kernel trick, RBF kernel, imbalanced data, confusion matrix, precision, recall, F1 score, ROC curve, ROC-AUC, clustering, k-means, adjusted Rand index, dimensionality reduction, PCA, principal component, t-SNE, UMAP.

## Check your understanding

1. Why must features be standardised before using kNN?
2. A logistic regression model gives $z = 1.5$ for a compound. What is the predicted probability of being a metal?
3. Explain the kernel trick in two sentences without equations.
4. In a dataset of 1,000 compounds, 50 are superconductors. A classifier finds 40 of them and also flags 160 non-superconductors. Calculate its precision and recall.
5. For a first screening of candidate battery materials, would you prioritise precision or recall? Explain.
6. Why might k-means clusters not match metal and non-metal labels?
7. Two clusters appear far apart on a UMAP plot. Can you conclude that the compounds in them are very different? Explain.

## Further reading

- ISLP Chapter 4 (Classification), Chapter 9 (Support Vector Machines) and Chapter 12 (Unsupervised Learning), [An Introduction to Statistical Learning](https://statlearning.com).
- M. Wattenberg, F. Viégas and I. Johnson, [How to use t-SNE effectively](https://distill.pub/2016/misread-tsne/), Distill (2016).
- L. McInnes, J. Healy and J. Melville, [UMAP: Uniform manifold approximation and projection for dimension reduction](https://arxiv.org/abs/1802.03426), arXiv:1802.03426 (2018).
