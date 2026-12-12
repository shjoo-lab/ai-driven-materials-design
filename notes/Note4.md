# Representations

```{admonition} In this chapter
:class: tip
Why every material must be turned into numbers before machine learning, what makes a representation good, and three families of representation: composition features, structure features and crystal graphs.
```

## Why representation matters

A machine-learning model only ever sees numbers. It cannot read a chemical formula or look at a crystal structure. Before any learning can happen, each material must be converted into a list of numbers, its representation, sometimes called its descriptor or feature vector.

This step is easy to underestimate. Whatever information the representation leaves out, no model can recover. If two materials with very different properties receive identical representations, no algorithm, however clever, can tell them apart. Experience in materials informatics shows again and again that a better representation often improves results more than a better model.

## What makes a good representation

Several qualities are desirable, and they are worth keeping in mind whenever you design or choose a representation.

It should be unique enough. Materials with different properties should receive different representations. Composition-based features, for example, give the same numbers to all polymorphs of a compound, which is a problem whenever structure matters.

It should be invariant to choices that do not change the material. The order in which atoms are listed in a file is arbitrary, and so are the origin of the unit cell and the orientation of the crystal in space. A representation that changes when we reorder the atoms or rotate the crystal forces the model to learn something physically meaningless.

It should be continuous where the physics is continuous. A small change in a structure, such as slightly stretching a bond, should cause only a small change in the representation.

It should be compact. Every extra feature is another opportunity for a model to find a coincidental pattern, especially when the dataset is small. This problem, that data become sparse as the number of dimensions grows, is called the curse of dimensionality.

And it should be cheap to compute, otherwise it defeats the purpose of fast prediction.

No representation is best in every respect, and the right choice depends on the data and the question.

## Composition features

The simplest representations use only the chemical formula. The most direct is the fraction of each element: a vector with one entry per element in the periodic table, almost all of them zero. Fe$_2$O$_3$ becomes 0.4 in the iron position, 0.6 in the oxygen position and zero elsewhere. This is complete for composition but very sparse, and it tells the model nothing about how elements relate to each other: iron and cobalt are as different as iron and helium.

A more powerful idea is to describe a compound through the properties of its elements. Take an elemental property such as electronegativity, look it up for each element in the compound, and compute statistics weighted by the atomic fractions: the mean, the minimum, the maximum, the range and the average deviation from the mean. For Fe$_2$O$_3$ the weighted mean electronegativity is $(2 \times 1.83 + 3 \times 3.44)/5 \approx 2.80$. Repeating this for many properties, such as atomic number, atomic radius, melting point and the number of valence electrons, produces a rich feature vector.

The Magpie feature set does exactly this, and produces more than a hundred features from a formula. It is implemented in the matminer library and remains a strong baseline for composition-based prediction. Its great advantage is that it encodes chemical knowledge: elements with similar properties give similar features, so the model can generalise from one element to its chemical relatives.

```{admonition} Worked example: fraction-weighted statistics
:class: note
For Al$_2$O$_3$, the atomic fractions are 0.4 (Al) and 0.6 (O). With atomic numbers 13 and 8:

- mean $Z = 0.4 \times 13 + 0.6 \times 8 = 10.0$,
- minimum $Z = 8$, maximum $Z = 13$, range $= 5$,
- average deviation $= 0.4 \times |13 - 10| + 0.6 \times |8 - 10| = 2.4$.

Repeating this for about twenty elemental properties and several statistics gives the full Magpie vector.
```

```{figure} figures/n4_composition.png
:width: 100%

Two composition representations of Fe$_2$O$_3$. Left: element fractions, a sparse vector that is zero for almost every element. Right: three of the many property statistics that make up Magpie-style features, computed with pymatgen data.
```

Composition features also have a clear limit. They cannot distinguish polymorphs, so they cannot explain why diamond and graphite differ.

## Structure features

When structure matters, we need features that describe how the atoms are arranged. Some are global properties of the structure, such as the density, the volume per atom or the packing fraction, the fraction of space filled by atoms treated as spheres. Others describe local environments, such as the number of nearest neighbours of each atom, its coordination number, or the distribution of bond lengths and angles. Others summarise the whole structure as a function, such as the radial distribution function, which records how many atoms are found at each distance from a typical atom.

More sophisticated descriptors of local atomic environments exist, and some of them were designed specifically to satisfy the invariances listed above. They are widely used in machine-learning interatomic potentials, but in this course we let graph networks learn such descriptors instead.

Because a structure can contain any number of atoms, local features must be combined into a fixed-length vector, for example by averaging over atoms or by computing statistics. This step inevitably discards some information.

## Crystal graphs

A graph is a set of nodes connected by edges. It is a natural language for structures. To turn a crystal into a graph, make each atom in the unit cell a node, labelled by its element, and connect two atoms by an edge if they lie within a chosen cutoff radius of each other, counting periodic images. Each edge can carry the distance between the two atoms.

The crystal graph has two attractive properties. It keeps the full connectivity of the structure rather than a summary of it. And it is naturally invariant to the order of atoms, to translations and to rotations, because it records only which atoms are neighbours and how far apart they are.

```{figure} figures/n4_graph.png
:width: 65%

Building a crystal graph in two dimensions. The central atom is joined to the four neighbours inside the cutoff radius (dashed circle). Repeating this for every atom in the unit cell gives the graph.
```

The choice of cutoff matters. Too small, and some atoms are left without neighbours; too large, and every atom is connected to every other, so the graph carries little information while becoming expensive to process. Cutoffs of 4 to 6 Å are typical.

A graph does not have a fixed length, so it cannot be fed directly to the models of the first half of the course. It is the input to graph neural networks, which learn their own features from it. We build such a network in Chapter 8.

```{admonition} Key idea
:class: important
Composition features cannot see structure, structure features summarise it, and a crystal graph keeps it. More information needs more data to exploit, so the best choice depends on how much data you have.
```

## Handcrafted and learned representations

The composition and structure features above are handcrafted: a person decided which quantities to compute. Learned representations are produced by a neural network trained on data, as you will see in Chapters 7 and 8. Learned representations can capture subtle patterns that no one thought to encode, but they need much more data, and they are harder to interpret. With a few hundred or a few thousand examples, handcrafted features and the classical models of Chapters 5 and 6 are often the better choice.

## Preparing features for a model

Two practical steps come before training.

Features usually live on very different scales. Atomic numbers run up to about 100, electronegativities lie between about 0.7 and 4, and densities between less than one and more than 20 g/cm$^3$. Many models, especially those based on distances or on gradient descent, are dominated by the features with the largest values. Standardisation fixes this by transforming each feature to have mean zero and standard deviation one,

$$x' = \frac{x - \mu}{\sigma},$$

where $\mu$ and $\sigma$ are the mean and standard deviation of the feature. Crucially, $\mu$ and $\sigma$ must be computed from the training set only, and then applied unchanged to the validation and test sets. Computing them on the whole dataset is a subtle form of data leakage.

```{admonition} Worked example: standardising one value
:class: note
Suppose the electronegativities in a training set have mean $\mu = 1.80$ and standard deviation $\sigma = 0.60$. Oxygen, with $X = 3.44$, becomes $x' = (3.44 - 1.80)/0.60 \approx 2.73$: it lies about 2.7 standard deviations above the average.
```

```{figure} figures/n4_scaling.png
:width: 100%

Atomic number and electronegativity for elements up to radon, before (left) and after (right) standardisation. After scaling, both features vary over a comparable range.
```

Features may also have missing values, for example an elemental property that is unknown for some elements. The simplest remedy is imputation, filling each gap with the mean or median of that feature in the training set. Sometimes it is better to drop a feature that is mostly missing, or the few materials that lack it. As always, the choice should be deliberate and recorded.

## Key terms

Representation, descriptor, feature vector, invariance, curse of dimensionality, element fractions, elemental property statistics, Magpie, matminer, coordination number, packing fraction, radial distribution function, graph, node, edge, cutoff radius, crystal graph, handcrafted and learned representations, standardisation, imputation.

## Check your understanding

1. Why can composition features not distinguish diamond from graphite?
2. Compute the weighted mean atomic number of Al$_2$O$_3$ (Al: 13, O: 8).
3. Explain why a representation should not change when the atoms in a structure file are listed in a different order.
4. What happens to a crystal graph if the cutoff radius is made very large?
5. Why must the mean and standard deviation used for standardisation come from the training set only?
6. You have 300 materials. Would you choose Magpie features with a random forest or a graph neural network trained from scratch? Explain.

## Further reading

- L. Ward, A. Agrawal, A. Choudhary and C. Wolverton, [A general-purpose machine learning framework for predicting properties of inorganic materials](https://www.nature.com/articles/npjcompumats201628), npj Computational Materials 2, 16028 (2016).
- T. Xie and J. C. Grossman, [Crystal graph convolutional neural networks for an accurate and interpretable prediction of material properties](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.145301), Physical Review Letters 120, 145301 (2018).
- L. Ward et al., [Matminer: An open source toolkit for materials data mining](https://doi.org/10.1016/j.commatsci.2018.05.018), Computational Materials Science 152, 60 (2018).
