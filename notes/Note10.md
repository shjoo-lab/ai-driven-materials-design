# Uncertainty

```{admonition} In this chapter
:class: tip
Why predictions need error bars, the two kinds of uncertainty, how ensembles and Gaussian processes estimate it, how to check whether error bars can be trusted, and strategies for learning from small datasets.
```

## Why error bars matter

A model predicts that a new compound has a band gap of 2.1 eV. Should you synthesise it? The answer depends on how sure the model is. If the prediction is 2.1 ± 0.2 eV, perhaps yes; if it is 2.1 ± 1.5 eV, the model is telling you very little. A prediction without an uncertainty invites false confidence.

Uncertainty matters especially in materials science for three reasons. Datasets are often small, so models are uncertain almost everywhere. Discovery deliberately looks for materials that are unusual, which are exactly the cases where models are least reliable. And experiments are expensive, so knowing which predictions to trust saves time and money. In the next chapter, uncertainty becomes more than a warning label: it becomes the guide that decides which experiment to do next.

## Two kinds of uncertainty

It helps to distinguish two sources of uncertainty.

Aleatoric uncertainty comes from noise in the data itself. Repeated measurements of a band gap on different samples scatter because of sample quality, measurement technique and analysis. No model can predict more precisely than the data allow, and collecting more data of the same kind does not reduce this uncertainty.

Epistemic uncertainty comes from the model's lack of knowledge. If the training set contains few compounds similar to the one being predicted, many different models would fit the data equally well and disagree about this compound. Epistemic uncertainty shrinks as relevant data are added. It is the kind of uncertainty most useful for guiding discovery, because it tells us where new data would help most.

```{admonition} Key idea
:class: important
A prediction is only as useful as our knowledge of how wrong it might be. Good uncertainty estimates grow away from the training data and are checked for calibration.
```

## Ensembles

The simplest way to estimate epistemic uncertainty is to train several models that differ slightly and see how much they disagree. Where they agree, the data constrain the answer well; where they scatter, they do not. The spread of their predictions, for example the standard deviation, serves as the uncertainty.

A random forest is already an ensemble: each tree is trained on a different random sample of the data, so the spread of the individual tree predictions gives an uncertainty estimate at no extra cost. For neural networks, a deep ensemble trains several networks from different random initialisations, typically five or ten, and combines them. Ensembles are simple and work with almost any model, but their uncertainties are not always well calibrated, and tree ensembles in particular can be overconfident far from the training data, because trees cannot extrapolate beyond the range of targets they have seen.

```{figure} figures/n10_ensemble.png
:width: 85%

Eight models, each fitted to a different random resample of the same data. They agree where data are dense, and fan out in the gap between $x = 4$ and $x = 6$ and beyond $x = 7$. The spread is the ensemble's estimate of epistemic uncertainty.
```

## Gaussian process regression

A Gaussian process (GP) takes a more principled approach. Instead of fitting one function, it defines a probability distribution over functions and updates it in the light of the data.

Before seeing any data, the prior expresses what kind of functions we consider plausible. Its key ingredient is the kernel $k(\mathbf{x}, \mathbf{x}')$, which sets how strongly the outputs at two inputs are correlated. The widely used radial basis function (RBF) kernel,

$$k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\left(-\frac{\lVert \mathbf{x} - \mathbf{x}' \rVert^2}{2\ell^2}\right),$$

says that inputs closer than the length scale $\ell$ should have similar outputs, and that the correlation fades smoothly with distance. The amplitude $\sigma_f$ sets the typical size of variations. This is the same kernel that gave support vector machines their curved boundaries in Chapter 6, now used to describe correlations between material properties.

After seeing the data, the GP gives for every new input a posterior distribution: a mean, which is the prediction, and a variance, which is the uncertainty. Near training points the variance is small; far from them it grows back towards the prior. A noise term in the kernel accounts for aleatoric uncertainty, so the GP need not pass exactly through noisy data.

```{figure} figures/n10_gp.png
:width: 100%

Gaussian process regression. Left: random functions drawn from the prior defined by an RBF kernel. Right: after observing four points, the functions that remain plausible agree near the data and spread out between and beyond them. The shaded band is the 95% interval.
```

The kernel's hyperparameters, such as the length scale and noise level, are learned by maximising the marginal likelihood, a measure of how well the model explains the data that automatically balances fit against complexity. Giving each feature its own length scale, a choice called automatic relevance determination, lets the GP learn which features matter: a short length scale means the output changes quickly with that feature.

GPs work very well for small datasets, from tens to a few thousand points, and their uncertainties are usually more meaningful than those of ensembles. Their main limitation is cost: exact GP training scales with the cube of the number of training points, so they become impractical for very large datasets without approximations.

## Can the error bars be trusted?

An uncertainty estimate is only useful if it means what it claims. A model is well calibrated if its stated uncertainties match its actual errors. For Gaussian error bars, about 68% of true values should lie within one predicted standard deviation of the prediction, and about 95% within two. If only 40% fall within one standard deviation, the model is overconfident; if 95% fall within one, it is underconfident.

Calibration is checked on held-out data, by comparing the expected and observed fractions of points within intervals of different widths. A calibration plot shows the observed fraction against the expected one; a well-calibrated model lies on the diagonal. Poorly calibrated uncertainties can sometimes be corrected by rescaling them using a validation set.

```{admonition} Worked example: checking coverage
:class: note
A model predicts band gaps for 200 test compounds, each with a standard deviation. For 118 of them the true value lies within one standard deviation of the prediction, and for 176 within two. The observed fractions are 59% and 88%, compared with 68% and 95% expected for well-calibrated Gaussian errors. The model is somewhat overconfident: its error bars are too narrow.
```

```{figure} figures/n10_calibration.png
:width: 50%

A calibration plot (schematic). For an overconfident model, fewer true values fall inside the predicted intervals than claimed; for an underconfident model, more do.
```

## Out-of-distribution predictions

A model is on firm ground only near its training data. A compound unlike any in the training set, with different elements, a different structure type or properties outside the training range, is out of distribution. Errors for such compounds can be much larger than the test error suggests, because the test set was drawn from the same distribution as the training set.

The region where a model can be trusted is sometimes called its applicability domain. Good uncertainty estimates help to recognise when a model has left it: for a GP, the variance grows as inputs move away from the training data. A simple practical check is to compute the distance from a new compound to its nearest neighbours in the training set. A careful evaluation might also hold out entire chemical families or the most extreme property values to see how the model fares on genuinely new territory.

## Learning from small data

Most materials properties of practical interest have been measured for only hundreds or thousands of compounds. Several strategies make the most of limited data.

Transfer learning starts from a model trained on a large dataset for a related task, such as the pretrained graph networks of Chapter 8, and adapts it to the small task, either by using its learned representation as features or by fine-tuning it.

Multi-fidelity learning combines data of different quality and cost. Many cheap but less accurate values, such as PBE band gaps, are combined with a few expensive and accurate ones, such as hybrid-functional calculations or experimental measurements. The model learns the broad trend from the cheap data and the systematic correction from the expensive data.

Physical knowledge can be built in, by choosing features grounded in theory or by predicting a correction to a simple physical model rather than the property itself.

And active learning uses the model's uncertainty to decide which new data point would be most informative, so that every new calculation or experiment improves the model as much as possible. This is the starting point of the next chapter.

## Key terms

Uncertainty, aleatoric uncertainty, epistemic uncertainty, ensemble, deep ensemble, Gaussian process, prior, posterior, kernel, RBF kernel, length scale, marginal likelihood, automatic relevance determination, calibration, calibration plot, out of distribution, applicability domain, transfer learning, multi-fidelity learning, active learning.

## Check your understanding

1. Classify each as mainly aleatoric or epistemic: scatter between measurements of the same compound in different laboratories; large errors for compounds containing elements absent from the training set.
2. How does a random forest provide an uncertainty estimate?
3. In a GP with an RBF kernel, what happens to the predicted uncertainty far from all training points?
4. What does a short learned length scale for a feature tell you?
5. On a test set, 85% of true values lie within one predicted standard deviation. Is the model overconfident or underconfident?
6. Why can the test error be misleading for compounds outside the training distribution?
7. Explain how multi-fidelity learning could use PBE and experimental band gaps together.

## Further reading

- A. D. White, "Kernel Learning", [Deep Learning for Molecules and Materials](https://dmol.pub).
- C. E. Rasmussen and C. K. I. Williams, [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/) (MIT Press, 2006).
- J. Görtler, R. Kehlbeck and O. Deussen, [A visual exploration of Gaussian processes](https://distill.pub/2019/visual-exploration-gaussian-processes/), Distill (2019).
- B. Lakshminarayanan, A. Pritzel and C. Blundell, [Simple and scalable predictive uncertainty estimation using deep ensembles](https://arxiv.org/abs/1612.01474), Advances in Neural Information Processing Systems 30 (2017).
