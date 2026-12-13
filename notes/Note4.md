# Representations

```{admonition} In this chapter
:class: tip
Why every material must be turned into numbers before machine learning, what makes a representation good, how single elements can be represented, and three families of representation for materials: composition features, structure features and crystal graphs.
```

## Why representation matters

A machine-learning model only ever sees numbers. It cannot read a chemical formula or look at a crystal structure. Before any learning can happen, each material must be converted into a list of numbers, its representation, sometimes called its descriptor or feature vector.

```{figure} figures/n4_pipeline.png
:width: 100%

A model never sees the material itself. A featurizer first turns the formula or structure of Fe$_2$O$_3$ into a fixed list of numbers (here the first few composition features from the worked example below), and only this vector reaches the model.
```

This step is easy to underestimate. Whatever information the representation leaves out, no model can recover. If two materials with very different properties receive identical representations, no algorithm, however clever, can tell them apart. Experience in materials informatics shows again and again that a better representation often improves results more than a better model.

```{figure} figures/n4_overview.png
:width: 100%

One material, SrTiO$_3$, described at four levels of detail. Moving to the right adds information about structure, but each step needs more data to exploit and is harder to interpret.
```

## What makes a good representation

Several qualities are desirable, and they are worth keeping in mind whenever you design or choose a representation.

It should be unique enough. Materials with different properties should receive different representations. Composition-based features, for example, give the same numbers to all polymorphs of a compound, which is a problem whenever structure matters.

It should be invariant to choices that do not change the material. The order in which atoms are listed in a file is arbitrary, and so are the origin of the unit cell and the orientation of the crystal in space. A representation that changes when we reorder the atoms or rotate the crystal forces the model to learn something physically meaningless.

```{figure} figures/n4_invariance.png
:width: 100%

The same four-atom arrangement written down three ways. The coordinates of atom 1 change each time, but the sorted list of interatomic distances is identical. Distances, angles and neighbour counts are invariant quantities; raw coordinates are not.
```

What goes wrong if invariance is broken? Suppose a model is fed raw Cartesian coordinates. A rotated copy of the same crystal arrives as a completely different list of numbers, so the model may predict a different band gap for what is physically the same material. To avoid that, it would have to be shown every possible orientation during training, which wastes data and is never complete. Atom order causes the same problem: if the model reads the atoms position by position, swapping two lines of the structure file changes its input and possibly its output. A representation built from invariant quantities removes the burden altogether, because the model never has to learn what physics already guarantees.

It should be continuous where the physics is continuous. A small change in a structure, such as slightly stretching a bond, should cause only a small change in the representation.

It should be compact. Every extra feature is another opportunity for a model to find a coincidental pattern, especially when the dataset is small. This problem, that data become sparse as the number of dimensions grows, is called the curse of dimensionality.

And it should be cheap to compute, otherwise it defeats the purpose of fast prediction.

No representation is best in every respect, and the right choice depends on the data and the question.

## Representing elements

Every representation of a material is built from representations of its elements, so it is worth starting there. The bluntest option is one-hot encoding: a vector with one slot per element, filled with zeros except for a single one. It tells the model that iron is iron, but nothing more. Every pair of elements is equally different, so iron is as far from cobalt as it is from neon.

A better option describes each element by its measured or calculated properties: atomic number, electronegativity, radius, melting point, number of valence electrons and so on. Elements with similar chemistry now receive similar vectors, and a model trained on iron compounds can transfer some of what it learned to cobalt compounds.

A third option is to let a model discover the vectors itself. These learned element embeddings are produced as a by-product of training on a large dataset. A striking example is mat2vec, whose 200-dimensional word vectors were learned from about 3.3 million materials-science abstracts. Nobody told the algorithm any chemistry, yet elements that appear in similar contexts in the literature end up with similar vectors. Other embeddings are learned by neural networks trained on crystal structures. The graph networks of Chapter 8 work exactly this way: each atom starts from a vector looked up in a table of element embeddings, and the entries of that table are adjusted during training along with the rest of the network. The ElementEmbeddings Python library collects many of these representations so they can be compared side by side.

To compare two element vectors we use the cosine similarity, the cosine of the angle between them: 1 when they point the same way, 0 when they are unrelated and -1 when they point in opposite directions.

```{figure} figures/n4_element_similarity.png
:width: 100%

Cosine similarity between twelve elements in three representations. One-hot vectors (left) see no relationships at all. Property vectors from Magpie (centre, each property standardised over the periodic table) recover clear chemical families: alkali metals, alkaline-earth metals, iron-group metals and anions. The text-learned mat2vec vectors (right) show the same families more faintly. Data from the ElementEmbeddings library.
```

Projecting all the mat2vec vectors onto two dimensions with principal component analysis, a method introduced in Chapter 6, shows that the learned space is organised like a periodic table.

```{figure} figures/n4_element_map.png
:width: 80%

The 200-dimensional mat2vec element embeddings projected onto their first two principal components. Lanthanides, transition metals, alkali metals, halogens and noble gases form distinct groups, although the vectors were learned only from text.
```

```{admonition} Example: from element vectors to a compound vector
:class: note
Once each element has a vector $\mathbf{e}$, a compound needs a single vector. The simplest choice is the fraction-weighted mean. For Fe$_2$O$_3$, $\mathbf{v} = 0.4\,\mathbf{e}_{\text{Fe}} + 0.6\,\mathbf{e}_{\text{O}}$. With property vectors and a few more statistics besides the mean, this is exactly how Magpie features are built, as the next section shows.
```

## Composition features

The simplest representations use only the chemical formula. The most direct is the fraction of each element: a vector with one entry per element in the periodic table, almost all of them zero. Fe$_2$O$_3$ becomes 0.4 in the iron position, 0.6 in the oxygen position and zero elsewhere. This is complete for composition but very sparse, and it tells the model nothing about how elements relate to each other: iron and cobalt are as different as iron and helium.

A more powerful idea is to describe a compound through the properties of its elements. Take an elemental property such as electronegativity, look it up for each element in the compound, and compute statistics weighted by the atomic fractions: the mean, the minimum, the maximum, the range and the average deviation from the mean. For Fe$_2$O$_3$ the weighted mean electronegativity is $(2 \times 1.83 + 3 \times 3.44)/5 \approx 2.80$. Repeating this for many properties, such as atomic number, atomic radius, melting point and the number of valence electrons, produces a rich feature vector.

The Magpie feature set does exactly this for 22 properties and six statistics, and produces more than a hundred features from a formula. It is implemented in the matminer library and remains a strong baseline for composition-based prediction. Its great advantage is that it encodes chemical knowledge: elements with similar properties give similar features, so the model can generalise from one element to its chemical relatives.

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

Building composition features for Fe$_2$O$_3$. Each element's properties are looked up (left, values from pymatgen), then combined into fraction-weighted statistics (right). Every cell on the right becomes one feature.
```

Composition features also have a clear limit. They cannot distinguish polymorphs, so they cannot explain why diamond and graphite differ. The same is true of fraction-weighted element embeddings, however sophisticated the embedding.

## Structure features

When structure matters, we need features that describe how the atoms are arranged. Some are global properties of the structure, such as the density, the volume per atom or the packing fraction, the fraction of space filled by atoms treated as spheres. Others describe local environments, such as the number of nearest neighbours of each atom, its coordination number, or the distribution of bond lengths and angles. Others summarise the whole structure as a function, such as the radial distribution function, which records how many atoms are found at each distance from a typical atom.

```{figure} figures/n4_polymorphs.png
:width: 100%

Diamond and graphite are both pure carbon, so every composition feature is identical. Their local environments are not: four neighbours in a tetrahedron versus three in a plane, at different bond lengths. The radial distribution functions, computed from the two crystal structures with pymatgen, differ from the first peak onward.
```

### Local environment descriptors

Many properties are decided by what each atom sees around it, its local environment, so a large family of descriptors works atom by atom. They form a ladder of increasing detail.

The coordination number is the simplest: count the neighbours within a cutoff distance. Its weakness is that the cutoff is a sharp, somewhat arbitrary line, and an atom just outside it is ignored completely. Voronoi analysis avoids choosing a cutoff. Space is divided into cells, one per atom, each containing all points closer to that atom than to any other, and two atoms count as neighbours if their cells share a face. The face areas can serve as weights, so a distant neighbour sharing only a tiny face counts for little. Pymatgen and matminer provide both, together with statistics of bond lengths and bond angles.

```{figure} figures/n4_local_env.png
:width: 100%

Three ways to describe the environment of the orange atom in a slightly disordered two-dimensional lattice. Left: count neighbours inside a cutoff. Centre: Voronoi cells, with neighbours defined by shared faces. Right: replace each neighbour by a Gaussian blob, giving a smooth neighbour density, the starting point of SOAP.
```

Machine-learning interatomic potentials, the subject of Chapter 9, need more: a descriptor that captures the full three-dimensional arrangement of neighbours, respects the invariances above, and changes smoothly as atoms move so that forces can be computed by differentiation. Two families became standard.

Atom-centred symmetry functions (ACSFs), introduced by Behler and Parrinello in 2007, describe atom $i$ by a set of sums over its neighbours $j$. A radial function has the form

$$G_i = \sum_j e^{-\eta (R_{ij} - R_s)^2} f_c(R_{ij}),$$

where $R_{ij}$ is the distance to neighbour $j$, $\eta$ and $R_s$ set the width and position of a Gaussian probe, and $f_c$ is a cutoff function that falls smoothly to zero at the cutoff radius. Using many values of $\eta$ and $R_s$ gives a vector that records how many neighbours sit at each distance, a smooth atom-by-atom version of the radial distribution function. Angular functions do the same for triplets of atoms. Because only distances and angles enter, the result is automatically invariant to rotation, translation and atom order.

The smooth overlap of atomic positions (SOAP), introduced by Bartók, Kondor and Csányi, starts from the picture on the right of the figure above. A Gaussian is placed on every neighbour, producing a neighbour density around the central atom. This density is expanded in radial functions and spherical harmonics, much like an atomic orbital, and the expansion coefficients are combined into a power spectrum that does not change when the environment is rotated. The resulting vector usually has hundreds of entries.

```{figure} figures/n4_soap.png
:width: 80%

SOAP vectors computed with the DScribe library, averaged over the atoms of each structure and compared with graphite. Rotating graphite leaves the vector unchanged; jiggling or stretching it changes the vector a little, in proportion to the distortion; diamond is far away. This is the behaviour an interatomic potential needs.
```

Modern interatomic potentials such as MACE no longer use fixed descriptors: they learn the description of each environment by message passing, as in Chapter 8. But they are built to keep exactly the same properties, invariance and smoothness, that ACSFs and SOAP were designed around, which is why these descriptors are worth understanding.

Because a structure can contain any number of atoms, local features must be combined into a fixed-length vector, for example by averaging over atoms or by computing statistics. This step inevitably discards some information.

## Crystal graphs

A graph is a set of nodes connected by edges. It is a natural language for structures. To turn a crystal into a graph, make each atom in the unit cell a node, labelled by its element, and connect two atoms by an edge if they lie within a chosen cutoff radius of each other, counting periodic images. Each edge can carry the distance between the two atoms.

The crystal graph has two attractive properties. It keeps the full connectivity of the structure rather than a summary of it. And it is naturally invariant to the order of atoms, to translations and to rotations, because it records only which atoms are neighbours and how far apart they are.

```{figure} figures/n4_graph.png
:width: 65%

Building a crystal graph for a two-dimensional crystal with one A and one B atom per unit cell. Left: atom B is joined to the four A atoms inside the cutoff radius, three of which are periodic images. Right: the resulting graph has only two nodes, but four parallel edges, one for each image. Each node carries a vector for its element, such as an element embedding, and each edge carries its length.
```

The choice of cutoff matters. Too small, and some atoms are left without neighbours; too large, and every atom is connected to every other, so the graph carries little information while becoming expensive to process. Cutoffs of 4 to 6 Å are typical.

A graph does not have a fixed length, so it cannot be fed directly to the models of the first half of the course. It is the input to graph neural networks, which learn their own features from it. We build such a network in Chapter 8.

```{admonition} Key idea
:class: important
Composition features cannot see structure, structure features summarise it, and a crystal graph keeps it. More information needs more data to exploit, so the best choice depends on how much data you have.
```

## Handcrafted and learned representations

The composition and structure features above are handcrafted: a person decided which quantities to compute. Learned representations are produced by a neural network trained on data, as you will see in Chapters 7 and 8. Learned representations can capture subtle patterns that no one thought to encode, but they need much more data, and they are harder to interpret. With a few hundred or a few thousand examples, handcrafted features and the classical models of Chapters 5 and 6 are often the better choice.

The table below summarises the representations in this chapter. The data column is a rough guide to how many labelled materials are typically needed before the representation pays off; one-hot vectors need many because they share no information between elements.

| Representation | Needs structure? | Separates polymorphs? | Typical length | Data needed | Interpretable? |
|---|---|---|---|---|---|
| Element fractions (one-hot) | No | No | about 100 | large | yes |
| Magpie property statistics | No | No | 132 | small (hundreds) | mostly |
| Weighted element embeddings | No | No | 16 to 200 | small (pretrained) | partly |
| Coordination, Voronoi, RDF | Yes | Yes | tens to hundreds | small to moderate | yes |
| SOAP and symmetry functions | Yes | Yes | hundreds to thousands | moderate | no |
| Crystal graph with a GNN | Yes | Yes | learned | large (thousands or more) | hard |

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

Why scaling changes what a model sees. Each point is an element up to radon, described by two features. Left: in raw units atomic number spans about 85 while electronegativity spans about 3, so distances are decided almost entirely by atomic number, and the nearest neighbours of oxygen are simply the elements next to it in the periodic table. Right: after standardisation both features count, and chlorine and bromine, fellow electronegative anion formers, join the list.
```

Features may also have missing values, for example an elemental property that is unknown for some elements. The simplest remedy is imputation, filling each gap with the mean or median of that feature in the training set. Sometimes it is better to drop a feature that is mostly missing, or the few materials that lack it. As always, the choice should be deliberate and recorded.

## Key terms

Representation, descriptor, feature vector, invariance, curse of dimensionality, one-hot encoding, element embedding, mat2vec, cosine similarity, element fractions, elemental property statistics, Magpie, matminer, coordination number, packing fraction, radial distribution function, Voronoi tessellation, atom-centred symmetry functions, SOAP, power spectrum, graph, node, edge, cutoff radius, crystal graph, handcrafted and learned representations, standardisation, imputation.

## Check your understanding

1. Why can composition features not distinguish diamond from graphite?
2. Compute the weighted mean atomic number of Al$_2$O$_3$ (Al: 13, O: 8).
3. Explain why a representation should not change when the atoms in a structure file are listed in a different order.
4. What happens to a crystal graph if the cutoff radius is made very large?
5. Why must the mean and standard deviation used for standardisation come from the training set only?
6. In one-hot encoding, what is the cosine similarity between any two different elements? Why is that a problem?
7. You have 300 materials. Would you choose Magpie features with a random forest or a graph neural network trained from scratch? Explain.

## Further reading

- L. Ward, A. Agrawal, A. Choudhary and C. Wolverton, [A general-purpose machine learning framework for predicting properties of inorganic materials](https://www.nature.com/articles/npjcompumats201628), npj Computational Materials 2, 16028 (2016).
- V. Tshitoyan et al., [Unsupervised word embeddings capture latent knowledge from materials science literature](https://doi.org/10.1038/s41586-019-1335-8), Nature 571, 95 (2019).
- A. Onwuli et al., [Element similarity in high-dimensional materials representations](https://pubs.rsc.org/en/content/articlehtml/2023/dd/d3dd00121k), Digital Discovery (2023).
- J. Behler, [Atom-centered symmetry functions for constructing high-dimensional neural network potentials](https://doi.org/10.1063/1.3553717), Journal of Chemical Physics 134, 074106 (2011).
- A. P. Bartók, R. Kondor and G. Csányi, [On representing chemical environments](https://doi.org/10.1103/PhysRevB.87.184115), Physical Review B 87, 184115 (2013).
- T. Xie and J. C. Grossman, [Crystal graph convolutional neural networks for an accurate and interpretable prediction of material properties](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.145301), Physical Review Letters 120, 145301 (2018).
- L. Ward et al., [Matminer: An open source toolkit for materials data mining](https://doi.org/10.1016/j.commatsci.2018.05.018), Computational Materials Science 152, 60 (2018).
