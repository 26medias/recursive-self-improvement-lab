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

## 04 · Locked results and follow-up plan

The live rule gained 0.20559 test-skill points. Its edge over frozen was 0.00558. Its pupil advantage over the founder's pupil was 0.00325, with an interval spanning zero. The gain was already 0.13309 points after the first eight candidates, when every proposer still draws from the same uniform distribution.

The code audit compared independent scalar replays, autograd and manual gradients, first-generation identities and counterfactuals with shuffled hidden metrics. See `checks/verify.py`.

Exploratory question after seeing those results. Could a single fixed probability replace the evolved rule? Try two simple policies. Copy each bit of the incumbent with probability p. Alternatively, copy bits where the top two agree with probability p and toss a fair coin elsewhere. Use p = 0.50 to 0.95 by 0.05, plus 0.98, 0.99 and 1.00. Select on home validation only. Compare that rule directly on the external tasks, and as a fixed teacher of fresh pupils under the same protocol. Check whether the best rates for home search and school training agree. The choice of family is exploratory. The selection criterion never sees external outcomes.

## 05 · One adjustable probability

With incumbent copying, a home-selected rate of 80% reached 96.0433 test skill. The live network reached 96.0505. School training preferred 95%. It was tempting to treat the two 2.4s as a law. That would be too strong given a coarse grid and different problem types. I wrote a separate follow-up protocol and will test the weaker idea that a simple correction helps transfer.

## 06 · Follow-up results

The extra 21 tables brought the total to 200,704 classifier runs. The correction improved training fitness by 0.0717 points in live evolution. On the new exam its advantage was 0.0031 [−0.0105, +0.0162]. Corrected live trailed corrected frozen by 0.0203. The original teacher did beat its founder here by 0.0168 [0.0017, 0.0318] when evaluated through its pupils. This family of synthetic tasks gave some evidence for teaching transfer, but the original external test was inconclusive. My prediction about conservative changes survived as an effect on the objective being optimized. I have no strong evidence for it as a general transfer principle.

## 07 · Reproduction and playable check

Ran the primary experiment, analysis, fixed-probability sweep and follow-up again from a new native build and the same measurement tables. All 316 arrays repeated exactly. All four CSV files and the summary JSON matched byte for byte. This checks computational reproducibility using the saved tables. Independent classifier retraining covered 55 selected recipes and tasks.

The challenge runs a single concrete search in JavaScript. Checking all 512 final champions against three datasets gave the same validation and test scores as the C++ reference at all 9,216 round boundaries. It is possible for a person to win or lose any given trial. There were no human performance tests.
