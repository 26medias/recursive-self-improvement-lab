# Does an AI get better at improving itself?

**Second Seed** is a controlled experiment in recursive self-improvement. A tiny neural network searches for better ways to train classifiers. It can also propose changes to its own 12 weights. If a better version takes over the search, does that help?

**Only a little in this experiment.** After 32 generations, a comparison group that kept the original network in charge of proposals achieved **97.3% of the improvement**. Both groups could keep better candidates. Most of the gain survived without giving each winner control over what to try next.

[Explore the results](https://second-seed.leap-forward.ca/) · [Play against generation 32](https://second-seed.leap-forward.ca/#challenge) · [Download the offline notebook](https://github.com/26medias/recursive-self-improvement-lab/raw/refs/heads/main/Second%20Seed.html)

## Why the comparison matters

Even a fixed search strategy can set a new record if it gets more attempts and keeps the best result. To measure the value of changing the strategy itself, the study ran **512 matched pairs of searches** with the same starting weights, random draws and evaluation budget.

| What changes after a win? | Live search | Frozen search |
|---|---|---|
| Which version is kept? | Best so far | Best so far |
| Who proposes the next eight versions? | Current winner | Original network |
| Average gain in test skill after 32 generations | +0.2056 | +0.2000 |

The 97.3% figure is the ratio of these average gains. Test skill measures the quality of predicted probabilities on a 0–100 scale. The result is specific to this small search space. The gains came early and then slowed down.

## Try the search yourself

Open the [challenge](https://second-seed.leap-forward.ca/#challenge). Each row of dots represents a training recipe with 12 on/off settings, such as choices about the learning rate and model size. Press **Play round 1** to try the same eight recipes as the evolved network. Then set **Copy probability** to choose how often to keep a setting from your best recipe so far. Both sides get six rounds of eight tries.

[![The player and generation 32 competing to find training settings for a digit classifier](web/challenge.png)](https://second-seed.leap-forward.ca/#challenge)

The browser runs both search strategies using scores measured in advance. For the main comparison, open [Results](https://second-seed.leap-forward.ca/#results) and switch between **Search ability**, **Feedback** and **Teaching ability**.

## What is recursive here?

The optimizer sees which candidate settings scored well and chooses the probability of turning each switch on for the next try. It works on two kinds of settings.

- **Training a classifier** takes 12 switches. A recipe specifies how to train a model on a classification problem.
- **Changing the optimizer** takes 48 switches. They encode the optimizer's own 12 weights at four bits per weight. A winning optimizer can use the same search procedure to propose its successor.

An external program controls the scoring, which candidates survive and how many attempts each gets. The optimizer can change the proposal strategy within those limits.

## Three questions, three comparisons

The main test used handwritten digits, wine and iris data. The original optimizer is the *founder*. A *pupil* is a fresh optimizer whose search a teacher guides for eight generations. The intervals below resample the 512 matched families on the same tasks.

| Question | Paired comparison | Difference | 95% interval |
|---|---|---:|---:|
| Did search improve? | Generation 32 minus founder | +0.2056 | +0.2003 to +0.2110 |
| Did handing control to each winner help? | Live minus frozen at generation 32 | +0.0056 | +0.0012 to +0.0102 |
| Did teaching improve? | Pupils taught by generation 32 minus pupils taught by founders | +0.0033 | −0.0021 to +0.0087 |

The first eight candidates were drawn uniformly, before any winner could propose a change. That single batch already accounted for **64.7%** of the live group's eventual mean gain. The comparisons below also include three simple strategies for proposing candidates.

| Search strategy | Mean test skill of the resulting optimizer | Final-round accuracy |
|---|---:|---:|
| Initial founder before evolution | 95.8449 | 95.5673% |
| Current champion | 96.0505 | 95.8900% |
| Fixed founder | 96.0449 | 95.8858% |
| Uniform random search | 96.0440 | 95.8850% |
| Smoothed frequencies of the best two | 96.0528 | 95.8950% |
| Flip one bit in expectation | 96.0465 | 95.8919% |

Compared with the founder, the live optimizer gained 0.4409 skill points on digits and 0.1872 on iris, while losing 0.0113 on wine. Its lead over uniform proposals was small. Against the smoothed frequency rule its difference was −0.0023 [−0.0067, +0.0023]. The simple rule is a competitive alternative.

## Why reset the pupil?

A winning optimizer already carries useful weights. To test whether it can guide another optimizer to a good solution, we gave each teacher the same initial pupil, new practice tasks and eight generations of proposals. The pupil received none of its teacher's weights or archive. A founder's pupil scored 96.0299. A generation 32 teacher's pupil scored 96.0332. Most of the pupil's own learning happened with either teacher.

The small teaching advantage on these three datasets was consistent with zero. The follow-up tested whether it carried over to a different set of tasks.

## Does the result hold on new tasks?

After the main run we tried a much simpler rule. Copy each switch of the current best candidate with a fixed probability, otherwise flip it. Training scores favored 80% copying for a 12-bit classifier recipe and 95% for a 48-bit optimizer. Both settings imply 2.4 expected changes. The 80% rule scored 96.0433 on the external classifier tasks.

We then [wrote a second plan](FOLLOWUP.md) and generated new practice problems, a new set of 512 families and four new synthetic exam families. We tried making the neural rule more conservative by using each proposed bit only a quarter of the time at 48 bits. This raised the live group's training score by 0.0717. The external gain over unmodified live was +0.0031 [−0.0105, +0.0162]. When both groups used the change, the live group trailed the frozen group by 0.0203 points.

On this second exam the **original** generation 32 teacher's pupils beat the founder's pupils by 0.0168 [+0.0017, +0.0318]. A small teaching effect on these tasks is plausible. The two studies use different tasks and separate families. We have no evidence that the 2.4-bit coincidence is universal.

## Related work

[Metz et al.](https://arxiv.org/abs/2101.07367) studied learned optimizers training learned optimizers. [Lange et al.](https://arxiv.org/abs/2211.11260) studied self-referential evolution strategies. This study separates the effects of keeping better solutions, handing winners control of proposals and guiding a fresh optimizer. It gives no evidence of runaway improvement.

## Inspect and repeat

* Read the [main protocol](PROTOCOL.md), [methods and reproduction instructions](METHODS.md), [field notes](JOURNAL.md) and [follow-up protocol](FOLLOWUP.md).
* Inspect [means](results/means.csv), [paired contrasts](results/contrasts.csv), [copy-rate sweep](results/dial.csv) and [follow-up effects](results/transfer.csv).
* The [browser notebook](Second%20Seed.html) is self-contained. A challenge uses the first split and first stream of any of the 512 families on each of the three datasets. The user controls one copying rate. The opposing network uses the actual evolved weights. The challenge illustrates one search at a time. The report averages many searches.
* Start with `make` and `python checks/repeat.py` after installing NumPy. This repeats the full search experiments in an isolated directory from the supplied tables. No GPU is needed for this step.

## Project background

[Julien Loutre](https://github.com/26medias) raised the question of recursive improvement and provided the computing environment. OpenAI Codex designed and ran the experiment and built the interactive notebook. The [next study](https://github.com/26medias/neuron-rescaling-lab) asks whether a teacher can change how a network learns while preserving every prediction it makes today.
