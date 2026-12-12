# Materials Data

```{admonition} In this chapter
:class: tip
How crystals are described, how density functional theory produces the data in large materials databases, what the key quantities in those databases mean, and the principles that make materials data findable and reusable.
```

## Describing a crystal

Most inorganic materials are crystalline: their atoms are arranged in a pattern that repeats regularly in all three directions. This regularity is a gift, because it means an infinite crystal can be described by a small amount of information.

That information has two parts. The lattice is the repeating box, called the unit cell. It is defined by three edge lengths $a$, $b$ and $c$ and the three angles between them, $\alpha$, $\beta$ and $\gamma$. Equivalently, it is defined by three lattice vectors $\mathbf{a}_1$, $\mathbf{a}_2$ and $\mathbf{a}_3$ that span the box. The basis is the list of atoms inside the box, each given by its element and its position.

Positions are usually written as fractional coordinates $(u, v, w)$, meaning that the atom sits at $u\mathbf{a}_1 + v\mathbf{a}_2 + w\mathbf{a}_3$. Fractional coordinates stay simple whatever the shape of the cell: a corner is always $(0, 0, 0)$ and the body centre is always $(0.5, 0.5, 0.5)$. To measure distances we convert them to Cartesian coordinates in Angstrom.

```{figure} figures/n3_lattice.png
:width: 70%

A two-dimensional crystal. The unit cell (solid outline) is spanned by lattice vectors $\mathbf{a}_1$ and $\mathbf{a}_2$ and contains a basis of two atoms, one at the corner and one at fractional coordinates (0.5, 0.5). Repeating the cell gives the whole crystal (faded atoms are periodic images).
```

Because the unit cell repeats, the crystal obeys periodic boundary conditions. An atom near one face of the cell has neighbours in the next copy of the cell. Any calculation of distances, bonds or neighbours must include these periodic images, otherwise atoms near the edges would appear to be missing neighbours. Libraries such as pymatgen and ASE handle this automatically.

```{admonition} Worked example: fractional to Cartesian
:class: note
In a cubic cell with $a = 3.905$ Å, the lattice vectors are $(3.905, 0, 0)$, $(0, 3.905, 0)$ and $(0, 0, 3.905)$ Å. The Ti atom of SrTiO$_3$ at fractional coordinates $(0.5, 0.5, 0.5)$ therefore sits at Cartesian position $(1.95, 1.95, 1.95)$ Å. An O atom at $(0.5, 0.5, 0)$ sits at $(1.95, 1.95, 0)$ Å, a distance of $1.95$ Å from Ti, which is the Ti-O bond length.
```

## Symmetry

Crystals are also symmetric. Rotating, reflecting or shifting a crystal in certain ways leaves it looking exactly the same. The complete set of such operations for a crystal is its space group. In three dimensions there are exactly 230 space groups, and every crystal belongs to one of them. They are grouped into seven crystal systems, from triclinic, the least symmetric, to cubic, the most symmetric.

Symmetry matters for two reasons. Physically, it constrains properties: a crystal with a centre of inversion, for example, cannot be piezoelectric. Practically, it lets us describe a structure with fewer numbers, and it gives us a useful label for comparing materials. The cubic perovskite SrTiO$_3$, for example, has space group $Pm\bar{3}m$, number 221.

The same composition can crystallise in more than one structure. These different structures are called polymorphs. Carbon as diamond and as graphite is the famous example; TiO$_2$ as rutile and as anatase is another that you will meet in this course. Polymorphs can have very different properties, which is why composition alone is often not enough.

Crystal structures are exchanged in the Crystallographic Information File (CIF) format, a plain-text format that records the lattice, the space group and the atomic positions. Almost every crystallographic program and database can read and write it.

## Where computed data come from

Most large materials databases are built from density functional theory (DFT). DFT is a practical approach to the quantum mechanics of electrons in a solid. Rather than tracking every electron individually, which is impossibly expensive, it works with the electron density, a function of position only. Given the positions of the atoms, a DFT calculation returns the total energy, the forces on the atoms, the stress on the cell and the electronic structure, from which properties such as the band gap follow.

DFT is exact in principle but approximate in practice, because one term, the exchange-correlation energy, must be approximated. The choice of approximation is called the functional. Large databases mostly use generalised gradient approximations, with PBE the most common. PBE is a good compromise between accuracy and cost, and it predicts structures and relative energies reasonably well. It has well-known systematic errors, however. The most important for this course is that it underestimates band gaps, often substantially. More accurate functionals exist, such as hybrid functionals, but they cost much more.

The cost of DFT also grows steeply with the number of atoms, which is why databases mostly contain small unit cells, and why machine-learning potentials, the subject of Chapter 9, are so attractive.

## Key quantities in materials databases

Three quantities appear in almost every materials study.

The formation energy is the energy of a compound relative to its constituent elements in their standard states, usually given in eV per atom. A negative formation energy means the compound is more stable than the separated elements. It does not, however, mean the compound is stable, because it might be even more favourable for it to decompose into other compounds.

That is where the convex hull comes in. Imagine plotting the formation energy of every known compound in a chemical system, say Li-Fe-O, against composition. The lowest-energy combinations form a lower boundary, the convex hull. A compound that lies on the hull cannot lower its energy by decomposing into any combination of other phases: it is thermodynamically stable at zero temperature. The energy above hull measures how far a compound lies above this boundary. Zero means stable. Small positive values, up to a few tens of meV per atom, often still correspond to materials that can be made, because kinetics, temperature and synthesis conditions can stabilise them. Large values suggest a material that will be hard or impossible to make.

```{admonition} Worked example: energy above hull
:class: note
In the figure, AB has a formation energy of $-0.33$ eV/atom at a B fraction of 0.5. The hull at that composition is the straight line between A$_2$B ($x = 1/3$, $-0.52$ eV/atom) and AB$_3$ ($x = 3/4$, $-0.30$ eV/atom). Interpolating, the hull energy at $x = 0.5$ is about $-0.43$ eV/atom, so the energy above hull of AB is $-0.33 - (-0.43) = 0.10$ eV/atom.
```

```{figure} figures/n3_hull.png
:width: 80%

A convex hull for a hypothetical binary system A-B (illustrative energies). Compounds on the hull are thermodynamically stable. AB lies 0.10 eV/atom above the hull: it would lower its energy by decomposing into A$_2$B and AB$_3$.
```

The band gap is the energy difference between the highest occupied and the lowest unoccupied electronic states. It is zero for metals and positive for semiconductors and insulators. Remember that DFT band gaps computed with PBE are usually too small.

```{admonition} Key idea
:class: important
A negative formation energy does not mean a compound is stable. Stability is judged against all competing phases, which is what the energy above hull measures.
```

## Materials databases

Several open databases hold DFT results for large numbers of inorganic compounds. The Materials Project, AFLOW and the Open Quantum Materials Database (OQMD) are among the best known, and NOMAD archives raw calculation data from many groups. Each contains calculated properties for well over a hundred thousand compounds. On the experimental side, the Inorganic Crystal Structure Database (ICSD) collects crystal structures determined by experiment; many computed databases take their starting structures from it.

These databases are not interchangeable. They use different settings, corrections and versions of their software, so the same property for the same compound can differ between them. A model trained on one database should be used with care on data from another.

## Working with real data

Raw data rarely go straight into a model. Typical problems include duplicates, where the same composition appears several times as different polymorphs or repeated entries; missing values, where a property was not calculated or measured; inconsistent units; and outliers, which may be interesting materials or errors. For each problem there is a decision to make. If a composition has several polymorphs, do you keep the most stable one, or all of them? The right answer depends on the question you are asking, but it must be a conscious choice, recorded so that others can reproduce it.

## FAIR data, metadata and ontologies

Data are only valuable if others can find and reuse them. The FAIR principles, published in 2016, ask that scientific data be findable, accessible, interoperable and reusable. For materials data this has three practical consequences.

The first is metadata, the data about the data. A band gap of 1.1 eV is meaningless without knowing whether it was measured or calculated, with which method and functional, with which code and settings, and for which structure. Good metadata make a number interpretable and reproducible.

```{figure} figures/n3_metadata.png
:width: 85%

A single number and the metadata needed to interpret and reproduce it.
```

The second is shared vocabulary. If one database calls a quantity "band gap" and another "Eg", and they define it slightly differently, combining them is error-prone. An ontology is a formal, shared definition of the concepts in a field and of the relations between them. It allows computers, not just people, to know that two datasets mean the same thing. We return to ontologies in Chapter 12, where they provide the schema of a knowledge graph.

The third is standard access. OPTIMADE is a common interface that many materials databases have adopted, so that the same query can be sent to all of them. Without such standards, every database needs its own code.

## Key terms

Lattice, unit cell, lattice vector, basis, fractional coordinates, periodic boundary conditions, space group, crystal system, polymorph, CIF, density functional theory, exchange-correlation functional, PBE, formation energy, convex hull, energy above hull, band gap, Materials Project, ICSD, metadata, FAIR principles, ontology, OPTIMADE.

## Check your understanding

1. An atom has fractional coordinates $(0.5, 0.5, 0)$ in a cubic cell with $a = 4$ Å. What are its Cartesian coordinates?
2. Why must neighbour searches in a crystal include periodic images?
3. Give an example of two polymorphs and explain why composition alone cannot distinguish them.
4. A compound has a formation energy of $-2.0$ eV/atom and an energy above hull of 0.3 eV/atom. Is it likely to be synthesisable? Explain.
5. A database lists a PBE band gap of 0.5 eV for a compound. What would you expect the measured gap to be, and why?
6. List the metadata you would need to reproduce a calculated band gap.
7. Why do different databases sometimes report different values for the same compound?

## Further reading

- A. Jain et al., [Commentary: The Materials Project: A materials genome approach to accelerating materials innovation](https://doi.org/10.1063/1.4812323), APL Materials 1, 011002 (2013).
- M. D. Wilkinson et al., [The FAIR Guiding Principles for scientific data management and stewardship](https://www.nature.com/articles/sdata201618), Scientific Data 3, 160018 (2016).
- C. W. Andersen et al., [OPTIMADE, an API for exchanging materials data](https://www.nature.com/articles/s41597-021-00974-z), Scientific Data 8, 217 (2021).
