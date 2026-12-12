# Materials Discovery

```{admonition} In this chapter
:class: tip
How models are used to decide what to make next: high-throughput screening, active learning, Bayesian optimisation and its acquisition functions, reinforcement learning, and generative models for inverse design.
```

## From prediction to decision

The previous chapters were about predicting properties. But a prediction is rarely the end goal. The real question in materials research is usually "which material should I make or calculate next?". Each synthesis, measurement or DFT calculation costs time and money, and the budget is always limited. This chapter is about using models, and especially their uncertainties, to spend that budget wisely.

## High-throughput screening

The most direct approach is screening. Start with a large list of candidates, for example every compound in a database or every substitution of one element for another in a known structure. Apply a sequence of filters of increasing cost: first cheap rules, such as charge balance; then machine-learning predictions of stability and of the target property; then DFT calculations for the survivors; and finally experiments for a handful of the most promising. Because each stage removes most candidates, the expensive stages see only a few.

```{figure} figures/n11_funnel.png
:width: 85%

A screening funnel (numbers illustrative). Cheap filters remove most candidates so that expensive calculations and experiments are spent only on the most promising ones.
```

Screening works well when the list of candidates is fixed and the models are reliable. It has two weaknesses. It cannot propose candidates that are not on the list, and it does not learn as it goes: the results of the expensive stages are not used to improve the cheap ones.

## Active learning

Active learning closes that loop. Instead of fixing all decisions in advance, it alternates between modelling and measuring:

1. Fit a model, with uncertainty, to all the data collected so far.
2. Use the model to choose the next candidate or batch of candidates.
3. Measure them, by experiment or calculation.
4. Add the results to the data and repeat.

What "choose" means depends on the goal. If the goal is a good model everywhere, the best choice is often the candidate where the model is most uncertain, because that measurement teaches the model the most. This is called uncertainty sampling. Active learning of this kind is widely used to build training sets for machine-learning interatomic potentials, adding structures only where the current potential is unsure.

If the goal is instead to find the best material, for example the highest conductivity, we need a strategy that balances learning about the unknown with exploiting what we already know. That is Bayesian optimisation.

## Bayesian optimisation

Bayesian optimisation (BO) is a strategy for finding the maximum of an expensive function using as few evaluations as possible. It has two ingredients.

The surrogate model approximates the unknown function and, crucially, provides an uncertainty for every candidate. Gaussian processes, from Chapter 10, are the classic choice because their uncertainties are well behaved with little data. Ensembles of trees or neural networks are also used, especially for larger problems.

The acquisition function turns the surrogate's predictions and uncertainties into a single score for each candidate, and the candidate with the highest score is chosen next. Every acquisition function must strike a balance between two urges. Exploitation favours candidates predicted to be good. Exploration favours candidates where the model is uncertain, because a better material might be hiding there. Pure exploitation tends to get stuck refining the first good region it finds; pure exploration wastes the budget on regions that are clearly poor.

Three acquisition functions are common. The upper confidence bound (UCB),

$$\text{UCB}(x) = \mu(x) + \kappa\,\sigma(x),$$

adds a bonus proportional to the uncertainty $\sigma(x)$ to the predicted mean $\mu(x)$, with $\kappa$ setting how adventurous the search is. The probability of improvement (PI) is the probability, according to the model, that a candidate beats the best value found so far, $y^*$. Expected improvement (EI) goes further and asks by how much we expect to beat $y^*$, averaged over the model's uncertainty; for a Gaussian prediction it has a closed form,

$$\text{EI}(x) = (\mu - y^*)\,\Phi(z) + \sigma\,\phi(z), \qquad z = \frac{\mu - y^*}{\sigma},$$

where $\Phi$ and $\phi$ are the cumulative distribution and density of the standard normal distribution. EI is large when the prediction is good, when the uncertainty is large, or both, which gives a natural balance. It is the most widely used acquisition function.

```{admonition} Worked example: choosing with UCB
:class: note
Three candidates have predicted means and uncertainties $(\mu, \sigma) = (5.0, 0.1)$, $(4.0, 1.0)$ and $(3.0, 2.0)$. With $\kappa = 0$ (pure exploitation) the first is chosen. With $\kappa = 2$ the scores are

$$5.0 + 0.2 = 5.2, \qquad 4.0 + 2.0 = 6.0, \qquad 3.0 + 4.0 = 7.0,$$

so the third candidate, poorly predicted but highly uncertain, is chosen. The value of $\kappa$ decides how much the search is willing to gamble.
```

```{figure} figures/n11_bo.png
:width: 100%

Three steps of Bayesian optimisation on a hidden one-dimensional function. Top: the surrogate model and its uncertainty after each experiment. Bottom: expected improvement; the next experiment (dashed line) goes where it is largest. Uncertainty collapses wherever an experiment lands.
```

In practice, BO in materials science must often handle more than one candidate at a time, because laboratories run several syntheses in parallel; batch BO selects a diverse set of candidates in one round. It must also handle constraints, such as a material having to be stable, and several competing objectives, such as high conductivity and low cost. With several objectives there is rarely a single best material, but a set of best compromises, called the Pareto front, which multi-objective BO tries to map.

```{figure} figures/n11_pareto.png
:width: 55%

A Pareto front for two objectives that should both be high. Every grey point is beaten on both objectives by some point on the front; points on the front can only be improved in one objective at the expense of the other.
```

BO has been used to optimise compositions of alloys and perovskites, synthesis conditions, processing parameters and device fabrication, often finding good solutions in tens of experiments where a grid search would need hundreds.

## Reinforcement learning

Reinforcement learning (RL) is a different framework for learning to make decisions. An agent interacts with an environment by taking actions. After each action it observes the new state of the environment and receives a reward. Over many episodes, it learns a policy, a rule for choosing actions in each state, that maximises the total reward it collects.

RL is well suited to problems that involve long sequences of decisions in which the consequences of an action may appear only much later, such as playing a game, controlling a robot or planning a multi-step synthesis route. It has also been used to build structures one atom or fragment at a time. Its main drawback is that it typically needs many thousands of trials to learn a good policy, which in practice requires a fast simulator.

```{figure} figures/n11_rl.png
:width: 60%

The reinforcement-learning loop. The agent acts, and the environment returns a new state and a reward.
```

The contrast with BO is instructive. BO chooses one candidate, or one batch, at a time and is designed to be efficient with tens of very expensive experiments. RL learns a strategy for long sequences of decisions but is hungry for trials. When each experiment is costly and the decision is essentially "which candidate next", BO is usually the right first tool.

## Generative models and inverse design

Everything so far has been forward design: given a material, predict its properties, then search among candidates. Inverse design reverses the direction: given target properties, propose a material that has them. The candidate list is no longer fixed in advance.

Generative models make inverse design possible by learning the distribution of known materials and sampling new ones from it. Variational autoencoders (VAEs) learn to compress structures into points in a continuous latent space and to decode them back; new materials are generated by decoding new points, and the smooth latent space can be searched, for example with BO. Diffusion models, which have driven recent progress in image generation, learn to turn random noise into a realistic crystal step by step, reversing a process that gradually adds noise; they can be conditioned to steer generation towards target properties such as a given band gap or chemical system. Language models trained on text representations of crystal structures generate new structures token by token.

Generated materials must be checked carefully. Are they valid, with sensible bond lengths and charge balance? Are they novel, rather than copies of training examples? Are they stable, close to the convex hull of Chapter 3? Typically a machine-learning interatomic potential relaxes the candidates, a property model screens them, DFT confirms the most promising, and only then are a few attempted in the laboratory. In this sense generative models widen the search space, while screening and Bayesian optimisation decide where to look within it.

```{admonition} Key idea
:class: important
Prediction is not the goal; good decisions are. Uncertainty-aware methods such as Bayesian optimisation turn a model into a strategy for choosing the next experiment.
```

## Closing the loop

The ideas of this chapter come together in autonomous or self-driving laboratories, where robotic synthesis and characterisation are coupled to a decision-making algorithm such as BO. The algorithm proposes experiments, the robots carry them out, the results update the model, and the loop continues without a human choosing each step. Chapter 12 discusses how language models and agents are beginning to coordinate such loops.

## Key terms

High-throughput screening, active learning, uncertainty sampling, Bayesian optimisation, surrogate model, acquisition function, exploration, exploitation, upper confidence bound, probability of improvement, expected improvement, batch BO, Pareto front, reinforcement learning, agent, environment, state, action, reward, policy, inverse design, generative model, variational autoencoder, latent space, diffusion model, validity, novelty, stability, self-driving laboratory.

## Check your understanding

1. What are two weaknesses of a fixed screening funnel that active learning addresses?
2. In uncertainty sampling, which candidate is chosen next, and why?
3. Using UCB with $\kappa = 2$, rank three candidates with $(\mu, \sigma)$ = (5, 0.1), (4, 1.0) and (3, 2.0).
4. Why does expected improvement naturally balance exploration and exploitation?
5. A laboratory can run eight syntheses per day. Why is batch BO useful here?
6. Give one materials problem better suited to RL than to BO, and explain why.
7. List three checks a generated crystal structure should pass before anyone tries to make it.

## Further reading

- A. D. White, "Variational Autoencoder" and "Normalizing Flows", [Deep Learning for Molecules and Materials](https://dmol.pub).
- B. Shahriari, K. Swersky, Z. Wang, R. P. Adams and N. de Freitas, [Taking the human out of the loop: A review of Bayesian optimization](https://ieeexplore.ieee.org/document/7352306), Proceedings of the IEEE 104, 148 (2016).
- R. S. Sutton and A. G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), 2nd edition (MIT Press, 2018).
- C. Zeni et al., [A generative model for inorganic materials design](https://www.nature.com/articles/s41586-025-08628-5), Nature (2025).
