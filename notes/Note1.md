# Data-Driven Materials Design

```{admonition} In this chapter
:class: tip
Why materials discovery is slow, how data and machine learning change the way we search for new materials, what materials data look like, and the basic ideas behind arrays and tables that every later chapter relies on.
```

## Why new materials take so long

Almost every technology you use is limited by a material. The capacity of a phone battery is set by how many lithium ions its electrodes can store. The efficiency of a solar panel depends on how well its semiconductor absorbs sunlight. The fuel economy of an aircraft depends on how light and how heat-resistant its alloys are. Better materials mean better technology, and the demand for them never stops.

Yet finding a new material and bringing it into use has traditionally taken a very long time. When the United States launched the [Materials Genome Initiative](https://obamawhitehouse.archives.gov/blog/2011/06/24/materials-genome-initiative-renaissance-american-manufacturing) in 2011, it noted that moving a material from discovery to a commercial product can take 20 or more years, and set the goal of doubling the speed at which new materials are discovered, developed and manufactured. Part of the reason is simply the size of the search. Even if we restrict ourselves to compounds of three or four elements, the number of possible combinations of elements, ratios and crystal structures is astronomically larger than the number of materials anyone has ever made. Each synthesis and each measurement takes days or weeks. Searching such a space one experiment at a time, guided only by intuition, is slow.

This course is about a different way of searching: one in which data, computation and machine learning help decide what to make and measure next.

## Four ways of doing science

It is useful to think of scientific method as having grown in four stages, sometimes called the four paradigms of science.

For most of history, science was empirical. People observed and measured, and recorded what they found. Mendeleev's periodic table, built from the observed properties of elements, is a triumph of this approach.

From the seventeenth century onwards, science also became theoretical. Laws such as Newton's mechanics and, later, quantum mechanics explained why the observations look the way they do, and could predict new ones.

In the second half of the twentieth century, computers made a third paradigm possible: simulation. Many theoretical equations are too hard to solve with pencil and paper, but they can be solved numerically. For materials, the most important example is density functional theory (DFT), a practical way of solving the quantum mechanics of electrons in a solid. DFT can predict the energy, structure and many properties of a material before anyone has made it.

The fourth paradigm is data-driven science. When experiments and simulations produce data faster than people can analyse them, we need methods that find patterns automatically and use them to make predictions. That is the role of machine learning. The four paradigms do not replace each other. In modern materials research they work together: simulations generate data, machine learning learns from it, theory tells us which patterns make physical sense, and experiments have the final word.

```{figure} figures/n1_paradigms.png
:width: 100%

The four paradigms of science. Each builds on those before it.
```

## AI, machine learning and deep learning

These three terms are often used interchangeably, but they are nested inside one another.

Artificial intelligence (AI) is the broadest term. It covers any technique that makes a computer perform tasks we would associate with intelligence, including systems built from hand-written rules.

Machine learning (ML) is the part of AI in which the computer learns its behaviour from examples rather than from rules written by a programmer. You give an ML model many examples of inputs together with the correct outputs, and it adjusts itself until its predictions match. Almost all of the AI in this course is machine learning.

Deep learning is the part of machine learning that uses neural networks with many layers. It is behind most of the recent progress in AI, from image recognition to large language models, and in materials science it powers graph neural networks and machine-learning interatomic potentials. We meet it in the second half of the course.

A helpful way to remember the relation: every deep-learning model is a machine-learning model, and every machine-learning model is a form of AI, but not the other way round.

```{figure} figures/n1_ai_ml_dl.png
:width: 55%

Deep learning is a part of machine learning, which is a part of artificial intelligence.
```

## From structure to property

Materials scientists often describe their field with a chain of relations. How a material is processed determines its structure; its structure determines its properties; and its properties determine how it performs in an application. Heat-treating a steel changes the arrangement of its grains, which changes its hardness, which decides whether it can be used in a gearbox.

```{figure} figures/n1_psp.png
:width: 100%

The processing-structure-property-performance chain. Most models in this course learn the link from structure or composition to property.
```

Machine learning in materials science usually targets one link of this chain at a time. The most common task, and the one we study most in this course, is the link from composition or structure to property. Given a chemical formula or a crystal structure, can we predict the band gap, the formation energy, the melting point or the conductivity? If we can make such predictions quickly and reliably, we can screen thousands of candidates on a computer and send only the most promising to the laboratory.

```{admonition} Example: why speed matters
:class: note
Suppose each synthesis and measurement takes one week. Testing 1,000 candidate compounds would take about 20 years. If a model can rank the candidates in minutes, and the top 20 contain several good materials, the same discovery might take a few months.
```

The reverse question, starting from a desired property and asking which material has it, is called inverse design. It is harder, and we come back to it near the end of the course.

## What materials data look like

Materials data come from three main sources. Experiments measure real samples, and their results are the ultimate reference, but they are slow to produce and are scattered across many papers and laboratories. Simulations, above all DFT, produce large and consistent datasets; open databases such as the Materials Project now hold calculated properties for well over a hundred thousand inorganic compounds. And the scientific literature itself contains decades of results written as text, tables and figures, which language models are beginning to help us extract.

The data also come in different forms, and each form needs its own tools. Tabular data list one material per row and one property per column, like a spreadsheet; most of the first half of this course works with tables. Crystal structures describe the positions of atoms in a repeating unit cell and need specialised libraries such as pymatgen and ASE. Spectra and images, such as X-ray diffraction patterns and electron micrographs, are signals on a grid. And text, from abstracts to laboratory notebooks, is a sequence of words. Part of the craft of materials informatics is turning each of these forms into numbers that a model can use, a topic we treat carefully in the chapter on representations.

## Data as arrays and tables

Whatever its source, data end up as numbers in a computer, and two structures do almost all of the work.

An array is an ordered collection of numbers of the same type. A one-dimensional array is a vector, such as the atomic masses of the atoms in a formula unit. A two-dimensional array is a matrix, such as a dataset with one row per material and one column per feature. The power of arrays is that operations apply to every element at once. Adding two arrays adds them element by element, and multiplying an array by a number scales every entry. This style of computing, called vectorisation, is both easier to read and much faster than writing a loop, and it is what the NumPy library provides.

```{admonition} Worked example: molar mass as a dot product
:class: note
SrTiO$_3$ contains one Sr (87.62 g/mol), one Ti (47.87 g/mol) and three O (16.00 g/mol). Write the counts as a vector $\mathbf{n} = (1, 1, 3)$ and the atomic masses as $\mathbf{m} = (87.62, 47.87, 16.00)$. The molar mass is their dot product:

$$M = \mathbf{n} \cdot \mathbf{m} = 87.62 + 47.87 + 3 \times 16.00 = 183.49 \text{ g/mol}.$$

In NumPy this is one line, `n @ m`, however many elements the compound has.
```

A table, or data frame, adds labels to a two-dimensional array. Each column has a name and may have its own type, so that one column can hold element symbols, another atomic numbers and another melting points. Tables make it natural to ask questions such as "which elements melt above 3,000 K?" or "what is the average electronegativity in each block of the periodic table?". The Pandas library provides tables in Python.

A few habits make tables much easier to work with. Each row should describe one thing, such as one element or one compound, and each column one property of it. Every number should have a known unit; a melting point of 1,000 means something very different in kelvin and in degrees Celsius. And missing values should be marked as missing rather than filled with zero, because zero is a real value for many properties. A band gap of zero means the material is a metal, which is not at all the same as a band gap that was never measured.

## Look before you model

The most common mistake in data science is to start modelling before looking at the data. A simple plot often reveals more than any model. A histogram shows the range and distribution of a property, and immediately tells you whether a prediction error of 100 K is large or small. A scatter plot of one property against another shows whether a relation exists and whether it is straight or curved. Unusual points, or outliers, may be the most interesting materials in the dataset, or they may be typing errors. Only a closer look can tell.

```{figure} figures/n1_electronegativity.png
:width: 100%

Pauling electronegativity against atomic number for elements up to radon, coloured by block (data from pymatgen). A single plot reveals the periodic pattern that a table of 80 rows hides.
```

It is equally important to ask where each number came from. Was this band gap measured or calculated? If calculated, with which method? Was this melting point measured at normal pressure? Data from different sources can disagree systematically, and a model trained on a mixture of them will inherit the confusion. Good materials informatics starts with a healthy suspicion of data.

## The road ahead

The course follows the path that a materials data project takes. We begin with the tools: Python, arrays and tables. We then learn the core ideas of machine learning and how to judge whether a model is any good. We collect real materials data, turn materials into numbers, and use classical methods for regression, classification and clustering. In the second half we move to neural networks and graph networks, use pretrained interatomic potentials to simulate atoms, learn to attach error bars to predictions, use those error bars to decide which experiment to run next, and finally explore what large language models and agents can do for materials research.

Throughout, keep one question in mind: would you trust this prediction enough to spend a week in the laboratory on it? Learning to answer that question honestly is the real goal of this course.

```{admonition} Key idea
:class: important
Machine learning does not replace chemistry and physics. It works best when data, simulation, theory and experiment are used together, and when every number is questioned before it is trusted.
```

## Key terms

Materials Genome Initiative, four paradigms of science, density functional theory (DFT), artificial intelligence, machine learning, deep learning, processing-structure-property relation, inverse design, tabular data, crystal structure, array, vector, matrix, vectorisation, data frame, missing value, outlier.

## Check your understanding

1. Explain in your own words why searching for new materials by trial and error is slow.
2. Give one example each of empirical, theoretical, computational and data-driven work in materials science.
3. Is a model built from hand-written rules an example of machine learning? Explain.
4. Name the three main sources of materials data and one strength and one weakness of each.
5. Why should a missing band gap not be stored as zero?
6. You are given a table of 5,000 compounds with measured thermal conductivities. List three things you would check before training any model.

## Further reading

- J. Gray, as presented in T. Hey, S. Tansley and K. Tolle (eds.), [The Fourth Paradigm: Data-Intensive Scientific Discovery](https://www.microsoft.com/en-us/research/publication/fourth-paradigm-data-intensive-scientific-discovery/) (Microsoft Research, 2009).
- K. T. Butler, D. W. Davies, H. Cartwright, O. Isayev and A. Walsh, [Machine learning for molecular and materials science](https://www.nature.com/articles/s41586-018-0337-2), Nature 559, 547 (2018).
- ISLP Chapter 2, [An Introduction to Statistical Learning](https://statlearning.com).
