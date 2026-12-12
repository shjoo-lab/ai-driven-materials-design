# LLMs and Agents

```{admonition} In this chapter
:class: tip
What large language models are and how they are built, how to prompt them for reliable structured output, how retrieval and knowledge graphs ground them in sources, and how agents use them to plan and call tools, together with their limits.
```

## Knowledge locked in text

Most of what is known about materials is written in text: millions of papers, theses, patents and laboratory notebooks. Synthesis recipes, measured properties and hard-won failures are scattered across them in free-form sentences, tables and figures. No person can read them all, and the databases of Chapter 3 capture only a small, mostly computational fraction. Large language models (LLMs) offer, for the first time, a practical way to read, extract and reason over this text at scale.

## What a language model is

At heart, a language model predicts the next token in a sequence of text. A token is a word or part of a word; a long or rare word may be split into several tokens. Given the tokens so far, the model outputs a probability for every possible next token, one is chosen, appended, and the process repeats. Everything an LLM does, from answering questions to writing code, is produced this way, one token at a time.

```{figure} figures/n12_tokens.png
:width: 75%

Next-token prediction (probabilities illustrative). The model assigns a probability to every possible next token; a low temperature favours the most likely one.
```

Modern LLMs are built on the transformer architecture. Its central mechanism, attention, lets every token in the input look at every other token and decide how much each one matters for its own representation. This allows the model to connect a pronoun to the noun it refers to, or a measured value to the material it describes, even when they are far apart in the text. Attention is a relative of the message passing in Chapter 8: tokens exchange information with each other, except that every token can attend to every other one rather than only to neighbours.

LLMs are trained in stages. In pretraining, a very large transformer learns to predict the next token on an enormous corpus of text, which forces it to absorb grammar, facts and patterns of reasoning. In later stages, it is trained on examples of instructions and good responses, and refined using human or automated feedback, so that it follows instructions helpfully and declines harmful requests.

Three properties matter for anyone using an LLM. The context window is the maximum amount of text, measured in tokens, that the model can consider at once, including both your input and its answer; anything outside it is invisible to the model. Sampling settings such as the temperature control randomness: low temperatures give more predictable output, which is what we want for data extraction. And, most importantly, an LLM generates plausible text rather than looking facts up. It can produce confident statements, numbers and even references that are wrong or do not exist. This is called hallucination, and it is the main reason why LLM output must be grounded and verified.

## Prompting

The text you give an LLM, the prompt, strongly shapes what it returns. A few principles go a long way.

State the task clearly and specifically, including who the output is for and what form it should take. In zero-shot prompting you give only this description. In few-shot prompting you also include one or more worked examples of input and desired output; the model tends to copy their format and level of detail closely.

For data extraction, ask for structured output, such as JSON with named fields, so that the result can be loaded directly into a table. Many APIs can enforce a format or even a schema.

Say what to do in uncertain cases. Instructing the model to use null when information is missing, and not to guess, noticeably reduces invented values. Asking it to quote the sentence that supports each extracted value makes checking much easier.

````{admonition} Example: an extraction prompt
:class: note
```text
Extract every material property stated in the text below.
Return a JSON list with fields: material, property, value, unit, method.
Use null for anything not stated. Do not guess.

Example
Text: "Sputtered MgO films have a measured band gap of 7.8 eV."
Output: [{"material": "MgO", "property": "band gap", "value": 7.8,
          "unit": "eV", "method": "experiment"}]

Text: "{paragraph}"
Output:
```
````

## Extracting materials data from text

A typical extraction pipeline sends each abstract or paragraph to an LLM with a prompt that defines the fields to extract, such as material, property, value, unit, method and application, and collects the results into a table. This can build in days a dataset that would take months by hand.

Extraction must be evaluated like any other model. A sample of documents is annotated by hand, and the LLM's output is compared with it using the precision and recall of Chapter 6: how many extracted values are correct, and how many correct values were found. Common failure modes include confusing similar compounds, attaching a value to the wrong property, dropping or converting units incorrectly, and extracting values the text mentions only as comparisons with earlier work.

## Retrieval-augmented generation

An LLM cannot read a whole library in one prompt, and what it learned in pretraining may be outdated, incomplete or simply wrong. Retrieval-augmented generation (RAG) addresses both problems. The question is first used to retrieve the few most relevant documents from a collection; these are placed in the prompt, and the model is asked to answer using only them and to cite them.

```{figure} figures/n12_rag.png
:width: 100%

Retrieval-augmented generation. Relevant documents are retrieved first and placed in the prompt, so that the model answers from them and can cite them.
```

Retrieval usually relies on text embeddings: a neural network maps each document and each question to a vector, so that texts with similar meaning have nearby vectors, just as crystals with similar properties had nearby embeddings in Chapter 8. Retrieval then becomes a nearest-neighbour search. Simpler methods based on shared words, such as TF-IDF, also work for small collections.

RAG makes answers traceable and allows a model to use documents it has never seen, such as a group's own reports. It does not eliminate errors: if retrieval misses the relevant document, or the model misreads it, the answer can still be wrong, so the citations should be checked.

## Knowledge graphs and ontologies

Tables are good for one kind of record. Real knowledge connects many kinds of things: materials, structures, properties, measurement methods, synthesis routes, applications and publications. A knowledge graph stores such knowledge as a network of entities connected by typed relations, often written as triples of subject, relation and object, such as (GaN, usedIn, blue LED) or (measurement 17, obtainedBy, photoluminescence).

An ontology is the schema of a knowledge graph. It defines the classes of entities, the relations allowed between them and their meaning. For example, it may state that only a material can have a measurement, and that a measurement must have a property, a value and a unit. The ontology keeps the graph consistent as data arrive from many sources, merges different names for the same concept, and allows data from different groups to be combined, which is the interoperability of the FAIR principles in Chapter 3. Ontologies for materials science are developed by community efforts, so that different projects can share a vocabulary.

```{figure} figures/n12_kg.png
:width: 90%

A small knowledge graph, coloured by ontology class. Each arrow is one triple, such as (GaN, usedIn, blue LED). Measurements are separate nodes so that each can carry its own value, unit and method.
```

Knowledge graphs and LLMs complement each other. LLMs can populate a graph by extracting triples from text, with the ontology constraining what they may extract. In turn, the graph can ground the LLM: instead of retrieving raw text, a system can retrieve the relevant part of the graph, a set of connected facts, and give it to the model as context. This is sometimes called graph retrieval or GraphRAG. Questions that require combining several facts, such as "which wide-gap oxides measured by optical absorption are used as photocatalysts?", become traversals of the graph.

## Agents

An LLM agent is an LLM placed in a loop and given tools. It receives a goal, reasons about what to do, decides to call a tool, such as a database query, a Python function, a simulation or a literature search, reads the result, and decides on the next step, until it judges the goal achieved. A widely used pattern interleaves reasoning steps and tool calls in this way. Modern APIs support tool use directly: the developer describes the available functions, the model returns a structured request to call one, the program executes it and returns the result to the model.

```{figure} figures/n12_agent.png
:width: 70%

The agent loop: plan, act with a tool, observe the result, and plan again until the goal is reached.
```

In materials science, agents are being built that search the literature, query databases, set up and run DFT calculations or MLIP simulations, analyse the results and write summaries. Combined with the autonomous laboratories of Chapter 11, agents can plan experiments, operate instruments through software interfaces and interpret the measurements, with Bayesian optimisation or similar algorithms making the quantitative decisions about what to try next.

## Limits and good practice

LLMs and agents are powerful but fallible, and using them responsibly requires care. Hallucination means that every extracted value and every factual claim should be traceable to a source and spot-checked. Models and their behaviour change between versions, so results should record which model and settings were used, and important pipelines should be tested again after updates. Sending unpublished data to an external service may raise confidentiality issues. Agents that can run code or operate equipment need limits on what they are allowed to do. Above all, important scientific conclusions must be checked by a person who understands the science. Used this way, LLMs and agents can take over much of the tedious work of reading, searching and bookkeeping, leaving more time for thinking.

```{admonition} Key idea
:class: important
Ground every LLM answer in sources, constrain its output with structure, and verify what matters.
```

## Key terms

Large language model, token, next-token prediction, transformer, attention, pretraining, instruction tuning, context window, temperature, hallucination, prompt, zero-shot, few-shot, structured output, information extraction, retrieval-augmented generation, text embedding, knowledge graph, triple, ontology, schema, graph retrieval, agent, tool use, self-driving laboratory.

## Check your understanding

1. Explain in two sentences how an LLM produces a paragraph of text.
2. Why should the temperature be low when extracting data from papers?
3. Write a prompt that extracts the material, property, value and unit from a sentence, including one example and a rule for missing information.
4. How would you measure the accuracy of an LLM extraction pipeline?
5. Explain how RAG reduces hallucination, and one way it can still fail.
6. Write three triples describing the sentence "Anatase TiO$_2$ films prepared by sol-gel show a band gap of 3.2 eV and are used as photocatalysts."
7. What could go wrong if an agent is allowed to run any code it writes, and how would you limit the risk?

## Further reading

- A. D. White, "Attention Layers" and "Deep Learning on Sequences", [Deep Learning for Molecules and Materials](https://dmol.pub).
- A. Vaswani et al., [Attention is all you need](https://arxiv.org/abs/1706.03762), Advances in Neural Information Processing Systems 30 (2017).
- P. Lewis et al., [Retrieval-augmented generation for knowledge-intensive NLP tasks](https://arxiv.org/abs/2005.11401), Advances in Neural Information Processing Systems 33 (2020).
- K. M. Jablonka et al., [14 examples of how LLMs can transform materials science and chemistry](https://pubs.rsc.org/en/content/articlelanding/2023/dd/d3dd00113j), Digital Discovery 2, 1233 (2023).
