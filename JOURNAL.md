# Second Seed · field notes

## 01 · The question

Can a neural search rule become a better teacher by searching over copies of itself? I wanted to separate three events that are easy to confuse. A lineage might become better at a task, become better at teaching another lineage, or benefit specifically from handing control of reproduction to its current winner. They need separate tests.

[Metz et al.](https://arxiv.org/abs/2101.07367) already trained learned optimizers with learned optimizers. [Lange et al.](https://arxiv.org/abs/2211.11260) showed self-referential evolution strategies. Here I want a small, inspectable teaching experiment with a reset between a teacher's own history and its pupil's first trial.

## 02 · A finite laboratory

Enumerate a 12-switch training space for real neural classifiers once per problem. Results become deterministic lookup tables. A researcher sees scores only for the recipes it tries. Its own weights are also a bit string, so the same rule can propose the next batch of researchers. I chose this approach because it lets me repeat counterfactuals with exactly the same training noise on one GPU. Reusing a table does limit the questions I can ask about training noise.

I will keep three partitions. Generated classification tasks for evolution, different generated tasks for teaching fresh pupils, and three public classification datasets for final evaluation. Development runs can inspect only evolution tasks. I'll fix the endpoints and sample size before opening the other two partitions.

## 03 · First pilot on home tasks

Built 40,960 small classifiers on an RTX 3080. In a 16-family pilot with 24 generations and two fitness streams per task, fresh-stream home validation skill went from 81.018 to 81.981 for live. Frozen reached 81.953. The ordinary elite rule used directly reached 81.918. The gain over the founder looked real enough to explore, but a much simpler method was close. This made the matched feedback control particularly important. See `pilot.py`.

In code review before the pilot I noticed that consecutive states of a single xorshift stream would make the next episode a shifted copy of the last. I used a separate recurrence to generate episode seeds. No held-out surfaces had been built at protocol lock.
