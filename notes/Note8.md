# Graph Networks

```{admonition} In this chapter
:class: tip
Why fixed-length features limit what models can learn about structure, how graph neural networks pass messages between atoms, what learned representations look like, and how pretrained graph networks are reused.
```

## The limits of fixed-length features

The models of the first half of the course need every material described by the same number of features. Composition features meet this requirement, but they ignore structure. Structure features meet it only by summarising: averaging over atoms, counting neighbours, computing a density. Every summary throws information away, and someone has to decide in advance which summaries matter.

The crystal graph of Chapter 4 keeps the structure: atoms are nodes, neighbours within a cutoff are connected by edges, and each edge carries a distance. Its size varies with the number of atoms, so it cannot be fed to a random forest or an MLP. Graph neural networks (GNNs) are designed to learn directly from such graphs.

## Message passing

Nearly all GNNs used in materials science follow the same pattern, known as message passing. The idea is that each atom learns about its chemical environment by exchanging information with its neighbours, in several rounds.

Each atom $i$ carries a vector $\mathbf{h}_i$, its state or hidden representation. Initially, this is an embedding of its element: a learned vector, one for each element, so that the network itself discovers which elements behave alike.

In each round of message passing, three things happen. First, every neighbour $j$ of atom $i$ computes a message $\mathbf{m}_{ij} = \phi(\mathbf{h}_i, \mathbf{h}_j, \mathbf{e}_{ij})$, where $\mathbf{e}_{ij}$ describes the edge, typically the distance expanded into a smooth set of features, and $\phi$ is a small neural network. Second, atom $i$ aggregates its incoming messages, usually by summing or averaging them. Third, it updates its state using the aggregated message, for example $\mathbf{h}_i \leftarrow \mathbf{h}_i + \sum_j \mathbf{m}_{ij}$. The same networks $\phi$ are used for every atom and every edge, just as a convolutional filter is reused at every position of an image.

After one round, each atom's state reflects its immediate neighbours. After a second round, it also reflects its neighbours' neighbours, because they influenced the messages it received. After $T$ rounds, an atom has, indirectly, gathered information from everything within $T$ steps on the graph. Three to six rounds are common.

```{admonition} Worked example: one round of message passing
:class: note
Use one-number states to keep the arithmetic simple. Atom $i$ has state $h_i = 1.0$ and three neighbours. Suppose the message network returns $m_{i1} = 0.2$, $m_{i2} = 0.5$ and $m_{i3} = -0.1$. Summing the messages and updating gives

$$h_i \leftarrow 1.0 + (0.2 + 0.5 - 0.1) = 1.6.$$

In a real network each state is a vector of, say, 64 numbers and each message is computed by a small neural network, but the sum and update are exactly the same.
```

```{figure} figures/n8_receptive.png
:width: 100%

How far information travels in message passing. The orange atom starts knowing only its own element. After one round it has received messages from its direct neighbours (green); after two rounds, from their neighbours too.
```

Finally, to predict a property of the whole crystal, a readout step combines all atom states into one vector, usually by averaging or summing, and a small MLP maps that vector to the prediction. The whole network, embeddings, message functions and readout, is trained end to end by backpropagation.

```{figure} figures/n8_pipeline.png
:width: 100%

The structure of a graph neural network for crystal properties.
```

## Symmetry built in

Message passing respects the symmetries of physics by construction. Because messages are aggregated by summation or averaging, the order in which atoms are listed has no effect. Because edges carry only distances, translating or rotating the whole crystal changes nothing. These are exactly the invariances asked of a good representation in Chapter 4, but here they are guaranteed by the architecture rather than learned from data. This saves data, because the network does not have to see a structure in every orientation to learn that orientation does not matter.

```{admonition} Key idea
:class: important
A GNN learns its own description of each atom's environment, and the symmetries of physics are built into how it does so.
```

Distances alone do not capture everything. Bond angles, for example, distinguish structures that have identical neighbour distances. Some GNNs therefore include angles explicitly, and the equivariant networks discussed in Chapter 9 go further, passing vectors rather than plain numbers as messages.

## Graph networks in materials science

A succession of GNNs has been developed for crystals. The crystal graph convolutional neural network (CGCNN), published in 2018, showed that a GNN trained on crystal graphs could predict formation energies, band gaps and other properties from Materials Project data with good accuracy. Later models added global state information, bond angles and many refinements; MEGNet and ALIGNN are well-known examples. On standard benchmarks such as Matbench, GNNs are among the most accurate methods for structure-based property prediction when tens of thousands of training examples are available.

They also have weaknesses. They need much more data than tree ensembles on handcrafted features, they take longer to train, and they are harder to interpret. With a few hundred examples, a random forest on Magpie features is often still the better choice.

## Learned representations

The vector produced by the readout, just before the final prediction layer, is the network's own representation of the crystal, often called an embedding. It was learned to be useful for the training task, so crystals with similar target values tend to have similar embeddings.

Visualising embeddings with t-SNE or UMAP, as in Chapter 6, can reveal what the network has learned: whether it groups crystals by chemistry, by structure type or by the target property. Comparing such a map with one made from handcrafted features shows how a learned representation differs. The usual cautions about reading these maps apply.

## Pretrained models and transfer learning

Training a GNN well requires large datasets, but many important properties have only a few hundred measured or computed values. Transfer learning addresses this mismatch. A network is first trained on a large dataset for a related task, such as formation energies or energies and forces for hundreds of thousands of structures. Its learned layers, which now encode a great deal of general chemical and structural knowledge, are then reused for the small task: either by taking its embeddings as input features for a simple model, or by fine-tuning the whole network on the small dataset with a small learning rate.

Large pretrained networks of this kind are sometimes called foundation models. In materials science, the most prominent are machine-learning interatomic potentials trained on very broad DFT datasets, such as the MACE-MP model used in Chapter 9. Their internal atom representations turn out to be useful descriptors for many other properties.

## Key terms

Graph neural network, message passing, hidden state, element embedding, message function, aggregation, update, readout, receptive field, permutation invariance, CGCNN, MEGNet, ALIGNN, Matbench, embedding, transfer learning, fine-tuning, foundation model.

## Check your understanding

1. Why can a crystal graph not be used directly as input to a random forest?
2. Describe the three steps of one round of message passing.
3. After three rounds of message passing, how far on the graph can information have travelled to an atom?
4. Explain why a GNN's prediction does not change if the atoms are listed in a different order.
5. Give an example of structural information that distances alone do not capture.
6. You have 400 measured thermal conductivities. Describe two ways a pretrained GNN could help.
7. Why might a UMAP map of GNN embeddings be ordered by the target property while a map of Magpie features is not?

## Further reading

- A. D. White, "Graph Neural Networks", [Deep Learning for Molecules and Materials](https://dmol.pub).
- B. Sanchez-Lengeling, E. Reif, A. Pearce and A. B. Wiltschko, [A gentle introduction to graph neural networks](https://distill.pub/2021/gnn-intro/), Distill (2021).
- T. Xie and J. C. Grossman, [Crystal graph convolutional neural networks for an accurate and interpretable prediction of material properties](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.145301), Physical Review Letters 120, 145301 (2018).
- P. Reiser et al., [Graph neural networks for materials science and chemistry](https://www.nature.com/articles/s43246-022-00315-6), Communications Materials 3, 93 (2022).
