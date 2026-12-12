# Interatomic Potentials

```{admonition} In this chapter
:class: tip
The potential energy surface, why DFT is expensive and classical force fields are limited, how machine-learning interatomic potentials combine the strengths of both, what molecular dynamics computes, and how enhanced sampling reaches rare events.
```

## The potential energy surface

For any arrangement of atoms with positions $\mathbf{R} = (\mathbf{r}_1, \dots, \mathbf{r}_N)$, there is a total energy $E(\mathbf{R})$. This function is the potential energy surface (PES). It is a landscape in a space with $3N$ dimensions, and almost everything in atomistic modelling is a question about it.

The force on each atom is the negative slope of the landscape,

$$\mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{r}_i}.$$

Stable structures sit at minima, where all forces vanish. A structure relaxation follows the forces downhill to the nearest minimum. Transition states, the mountain passes between valleys, determine how fast atoms can hop, diffuse or react. And molecular dynamics lets the atoms move across the landscape according to Newton's laws, revealing how a material behaves at finite temperature.

To do any of this, we need a way to compute $E$ and the forces for any arrangement of atoms, many times over.

```{figure} figures/n9_pes.png
:width: 85%

A one-dimensional slice through a potential energy surface (schematic). Minima are stable structures, the maximum between them is a transition state, and the force on an atom points downhill.
```

## Two traditional options

DFT computes energies and forces from quantum mechanics, without fitting to the material in question, and is accurate enough for many purposes. But it is expensive. For standard implementations the cost grows roughly with the cube of the number of electrons, so doubling the size of a system makes each calculation about eight times slower. In practice, DFT molecular dynamics is limited to a few hundred atoms and tens of picoseconds, far too small and short for many important phenomena.

```{figure} figures/n9_scaling.png
:width: 60%

How computational cost grows with system size (schematic, arbitrary units). Doubling the number of atoms multiplies the cost of standard DFT by about eight but that of an MLIP only by about two.
```

Classical force fields write the energy as a simple analytical function of the positions: springs for bonds, angle terms, and pair potentials such as Lennard-Jones for non-bonded interactions. They are fast enough for millions of atoms and nanoseconds or longer. But their functional forms are fixed in advance and their parameters are fitted by hand for particular materials, so they are often inaccurate, and they generally cannot describe bonds breaking and forming.

## Machine-learning interatomic potentials

A machine-learning interatomic potential (MLIP) aims for the best of both: close to the accuracy of the DFT it was trained on, at a cost closer to that of a classical force field.

Almost all MLIPs rest on one physical assumption, locality: the energy of an atom depends mainly on its neighbours within a cutoff radius of typically 5 to 6 Å. The total energy is then written as a sum of atomic contributions,

$$E = \sum_{i=1}^{N} \varepsilon_i,$$

where each $\varepsilon_i$ is predicted by a machine-learning model from the local environment of atom $i$. Because each atom's contribution depends only on its neighbourhood, the cost grows linearly with the number of atoms, and large systems become affordable.

The forces are obtained by differentiating the predicted energy with respect to the atomic positions, using the automatic differentiation of Chapter 7. This guarantees that the forces are consistent with the energy, which is essential for stable molecular dynamics, where energy should be conserved.

An MLIP is trained on a dataset of structures with DFT energies, forces and, for periodic systems, stresses. Forces are especially valuable training data: one structure of $N$ atoms provides one energy but $3N$ force components.

```{admonition} Worked example: force from energy
:class: note
For two atoms with a simple harmonic bond, $E(r) = \tfrac{1}{2} k (r - r_0)^2$, with $k = 10$ eV/Å$^2$ and $r_0 = 2.35$ Å. At $r = 2.45$ Å,

$$F = -\frac{dE}{dr} = -k(r - r_0) = -10 \times 0.10 = -1.0 \text{ eV/Å}.$$

The negative sign means the force pulls the atoms back together. An MLIP does the same calculation, but with a neural network in place of the simple formula and automatic differentiation in place of pencil and paper.
```

The first widely used MLIPs, introduced in 2007, fed handcrafted descriptors of local environments into small neural networks. Most modern MLIPs are graph neural networks, in which message passing, as in Chapter 8, builds the description of each environment.

## Equivariance

When a structure is rotated, its energy does not change: the energy is invariant. Its forces, however, rotate along with it: the forces are equivariant. Early MLIPs handled this by using only invariant inputs such as distances and angles. Equivariant networks, such as NequIP and MACE, go further. They pass messages that are vectors and higher-order tensors, which rotate in a well-defined way, so that every internal quantity transforms correctly under rotation. Building this symmetry into the architecture has made these models markedly more accurate and more data-efficient, and equivariant networks now dominate the field.

## Foundation models

Traditionally, an MLIP was trained for one material or one chemical system, which required generating a new DFT dataset each time. Since around 2022, foundation models have been trained on very large and chemically diverse DFT datasets, such as the relaxation trajectories in the Materials Project. Models such as MACE-MP and CHGNet cover most of the periodic table and can be used out of the box for a wide variety of inorganic materials.

They are not a replacement for care. A foundation model inherits the systematic errors of its training data; models trained on PBE data, for example, tend to slightly overestimate lattice parameters. It may also be unreliable for structures unlike its training data, such as unusual surfaces, defects, or very high pressures. For quantitative work, a common practice is to fine-tune a foundation model on a modest number of DFT calculations for the system of interest, and always to validate it against DFT for a few representative cases.

## Molecular dynamics

Molecular dynamics (MD) integrates Newton's equations of motion. At each time step, the forces give the accelerations, and these update the velocities and positions a small interval later. The time step must be short enough to follow the fastest atomic vibrations, typically 0.5 to 2 femtoseconds, so a nanosecond of simulation needs around a million steps. This is why speed matters so much.

Without further measures, MD conserves the total energy, which corresponds to an isolated system. To simulate a material at a given temperature, a thermostat adds or removes energy to keep the temperature near the target. Barostats do the same for pressure, allowing the cell to change shape and size.

From an MD trajectory we can compute many properties. The radial distribution function shows the structure: sharp peaks for a crystal, broad ones for a liquid or an amorphous solid. The mean squared displacement of atoms over time gives the diffusion coefficient, important for battery electrolytes. Averages of the stress give elastic constants, and the behaviour on heating reveals melting and phase transitions.

## Rare events and enhanced sampling

Many of the most important processes in materials require crossing an energy barrier: an ion hopping between sites in a solid electrolyte, a phase transition, a chemical reaction at a surface. If the barrier is high compared with the thermal energy, a crossing may happen only once in microseconds or longer, far beyond what plain MD can reach even with a fast MLIP.

Enhanced sampling methods address this. They first identify one or a few collective variables, quantities that describe the progress of the event, such as the position of the hopping ion or the volume of the cell. Umbrella sampling runs a series of simulations, each restrained to a different window along the collective variable, and combines them. Metadynamics adds a history-dependent bias that gradually fills the energy valleys the system has already visited, pushing it to explore new regions. Because the bias is known, it can be removed afterwards to recover the free-energy landscape along the collective variable, including the heights of the barriers. These simulations need many long trajectories, which is exactly what MLIPs make affordable.

```{admonition} Key idea
:class: important
An MLIP is only as good as its training data. Use foundation models to explore, and validate important results against DFT for the system you care about.
```

```{figure} figures/n9_metad.png
:width: 100%

The idea of metadynamics (schematic). Small bias potentials are added wherever the system has been, gradually filling the free-energy valley it is trapped in until it can cross the barrier into the next one.
```

## Key terms

Potential energy surface, force, relaxation, transition state, classical force field, machine-learning interatomic potential, locality, cutoff radius, atomic energy contribution, invariance, equivariance, NequIP, MACE, foundation model, fine-tuning, molecular dynamics, time step, thermostat, barostat, radial distribution function, mean squared displacement, rare event, collective variable, umbrella sampling, metadynamics, free-energy landscape.

## Check your understanding

1. Why are forces computed as the derivative of the energy in an MLIP, rather than predicted separately?
2. How does the cost of an MLIP grow with the number of atoms, and why?
3. A structure of 50 atoms is added to a training set. How many energy and force values does it provide?
4. Explain the difference between invariance and equivariance using energy and forces.
5. A foundation model predicts a lattice parameter 0.6% larger than experiment. Suggest a likely reason.
6. Why must the MD time step be about a femtosecond?
7. Explain why plain MD may never observe an ion hop with a high barrier, and how metadynamics helps.

## Further reading

- A. D. White, "Input Data & Equivariances" and "Equivariant Neural Networks", [Deep Learning for Molecules and Materials](https://dmol.pub).
- J. Behler and M. Parrinello, [Generalized neural-network representation of high-dimensional potential-energy surfaces](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.98.146401), Physical Review Letters 98, 146401 (2007).
- I. Batatia et al., [A foundation model for atomistic materials chemistry](https://arxiv.org/abs/2401.00096), arXiv:2401.00096.
- A. Laio and M. Parrinello, [Escaping free-energy minima](https://www.pnas.org/doi/10.1073/pnas.202427399), Proceedings of the National Academy of Sciences 99, 12562 (2002).
