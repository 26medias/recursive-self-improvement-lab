# Second Seed

**When a researcher gets better, how much credit goes to letting it propose its own successors?**

[Explore the experiment](https://second-seed.leap-forward.ca/) · [Play against generation 32](https://second-seed.leap-forward.ca/#challenge) · [Download the offline notebook](https://github.com/26medias/second-seed/raw/refs/heads/main/Second%20Seed.html)

We built a neural search rule with 12 weights. Its first job was to choose training recipes for small classifiers. Its second job was to change those 12 weights, including the weights controlling its own future search. We gave its descendants a third job. Teach a fresh pupil, then step away while the pupil takes an unfamiliar test.

**The descendants improved at search. Evidence for better teaching depended on the task.** Most of the search gain survived when the original founder kept proposing candidates for the entire run.

## Three questions, three comparisons

The unit is a point of test skill on a 0–100 scale. A perfect predicted probability distribution scores 100. The score rewards probability quality, so a point is different from a percentage point of classification accuracy. The intervals below resample 512 matched families on the same fixed tasks.

| Question | Paired comparison | Difference | 95% interval |
|---|---|---:|---:|
| Did search improve? | Generation 32 minus founder | +0.2056 | +0.2003 to +0.2110 |
| Did handing control to each winner help? | Live minus frozen at generation 32 | +0.0056 | +0.0012 to +0.0102 |
| Did teaching improve? | Pupils taught by generation 32 minus pupils taught by founders | +0.0033 | −0.0021 to +0.0087 |

The live and frozen groups share the same starting weights and draws. **Both keep the best researcher discovered so far.** In the live group, the winner decides which candidates to try next. In the frozen group, the founder keeps making those proposals. That leaves selection intact while removing feedback from the winner into proposal generation.

The frozen group retained **97.3%** of the live group's mean gain. The very first eight candidates, drawn uniformly before any winner got a say, already gave **64.7%** of that gain. These are ratios of mean differences under these controls. They do not uniquely decompose the improvement into causal shares.

| Who proposed the next researchers? | Mean test skill of the resulting researcher | Final-round accuracy |
|---|---:|---:|
| Initial founder before evolution | 95.8449 | 95.5673% |
| Current champion | 96.0505 | 95.8900% |
| Fixed founder | 96.0449 | 95.8858% |
| Uniform random search | 96.0440 | 95.8850% |
| Smoothed frequencies of the best two | 96.0528 | 95.8950% |
| Flip one bit in expectation | 96.0465 | 95.8919% |

The live network improved by 0.4409 on digits and 0.1872 on iris, while losing 0.0113 on wine. Its lead over uniform proposals was small. Against the smoothed frequency rule its difference was −0.0023 [−0.0067, +0.0023]. The simple rule is a competitive alternative.

## Why reset the pupil?

A better researcher already carries useful weights. To isolate its ability to *produce* another good researcher, we gave each teacher the same initial pupil, new school tasks, and eight generations of proposals. The pupil received none of its teacher's weights or archive. A founder's pupil scored 96.0299. A generation 32 teacher's pupil scored 96.0332. Most of the pupil's own learning happened with either teacher.

The experiment does not establish accelerating improvement. Gains were front-loaded. Even the stronger searcher had only a small, uncertain edge as a teacher on the first three datasets.

## A separate prediction

After the main run we tried a much simpler rule. Copy each switch of the current best candidate with a fixed probability, otherwise flip it. Training scores favored 80% copying for a 12-bit classifier recipe and 95% for a 48-bit researcher. Both settings imply 2.4 expected changes. The 80% rule scored 96.0433 on the external classifier tasks.

We then [wrote a second plan](FOLLOWUP.md) and generated new school problems, a new set of 512 families and four new synthetic exam families. We tried making the neural rule more conservative by using each proposed bit only a quarter of the time at 48 bits. This raised the live group's training score by 0.0717. The external gain over unmodified live was +0.0031 [−0.0105, +0.0162]. The corrected live rule even trailed the corrected frozen proposer by 0.0203.

On this second exam the **original** generation 32 teacher's pupils beat the founder's pupils by 0.0168 [+0.0017, +0.0318]. A small teaching effect on these tasks is plausible. The two studies use different tasks and separate families. We have no evidence that the 2.4-bit coincidence is universal.

## What is recursive here?

The current neural network ranks no candidates itself. It observes summaries of ranked bit strings and writes a probability for each bit of the next generation. Its own weights are encoded as just such a string. The same network operates on classifier settings and researcher weights. The loop can change how it searches for successors. A fixed program supplies the representation, the objective, who survives and the budgets. It cannot rewrite the grading procedure.

[Metz et al.](https://arxiv.org/abs/2101.07367) studied learned optimizers training learned optimizers. [Lange et al.](https://arxiv.org/abs/2211.11260) studied self-referential evolution strategies. The contribution attempted here is a compact paired experiment separating search progress, control of proposals and fresh-pupil transfer. This is an independent computational study with narrow tasks, no human subjects and no claim to finding the minimum possible seed.

## Inspect and repeat

* Read the [main protocol](PROTOCOL.md), [methods and reproduction instructions](METHODS.md), [field notes](JOURNAL.md) and [follow-up protocol](FOLLOWUP.md).
* Inspect [means](results/means.csv), [paired contrasts](results/contrasts.csv), [copy-rate sweep](results/dial.csv) and [follow-up effects](results/transfer.csv).
* The [browser notebook](Second%20Seed.html) is self-contained. A challenge uses the first split and first stream of any of the 512 families on each of the three datasets. The user controls one copying rate. The opposing network uses the actual evolved weights. The challenge illustrates one search at a time. The report averages many searches.
* Start with `make` and `python checks/repeat.py` after installing NumPy. This repeats the full search experiments in an isolated directory from the supplied tables. No GPU is needed for this step.
