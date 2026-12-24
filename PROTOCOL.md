# Paired experiment · locked before the school and external tables

This is a local protocol recorded after a development pilot, not a registered study. Random seed 83861. Use 512 independently seeded, matched families. Keep every family. Use one fixed set of problem tables for all families. Report paired 95% percentile intervals by resampling whole families 10,000 times. They describe variation over search randomness given these tasks, not over future datasets. No stopping rule based on results.

## Three questions

1. **Search.** Does the generation 32 live champion find better classifier recipes than its founder? Compare them on the external problems.
2. **Teaching.** When the champion and founder train identical fresh researchers for eight generations apiece, which pupils search better on external problems? Give the two teachers the same six school problems, random draws and starting pupil. Teachers stay fixed. Pupils get no weights, archives or search state from their teacher.
3. **Feedback.** Does allowing champions to direct subsequent proposals help beyond equally much selection under the original rule? Compare generation 32 live and frozen champions on the external problems. Both branches retain every improvement. They differ only in who proposes the next experiments. Also compare the teaching of their generation 32 champions.

Primary measurement for each question is the best-validation recipe's independent **test skill**, averaged across six search rounds, 32 fresh search streams per task and 12 external cases, then across families. Skill equals one minus half the multiclass Brier loss, on a 0 to 100 scale for display. The first round is deliberately identical and included. Secondary measurements include final-round accuracy, validation skill, individual datasets, and the checkpoint trajectories. No multiplicity-adjusted claims. Report disagreement, plateaus and reversals.

## Budgets and conditions

* A recipe search gets six rounds of eight draws. The rule observes ranks from validation skill. A duplicate still consumes a draw. Models train for 48 batches of 64 with fixed tensor sizes within a task. All updates compute both optimizer branches. Training data and initial random tensors are paired across recipes. Tables are built once.
* The researcher has 12 scalar weights, each encoded in four bits. Founder weights are independently +0.25 or −0.25. Each generation tests eight 48-bit researchers. Retain the incumbent on ties. A candidate's fitness is average best validation skill across all six rounds on ten home tasks with four fixed search streams each. Each family has a different panel. Reuse within a family keeps selection deterministic. Fitness can overfit those streams.
* Run 32 generations. Compare current champion as proposer (live), founder as proposer (frozen), uniform resampling, a smoothed top-quarter frequency rule (elite), and independent one-bit-in-expectation mutation of the incumbent (flip). First batch is uniform for every method. Also run the three conventional methods directly on the classifier problems. Use checkpoints 0, 1, 2, 4, 8, 16, 32.
* For teaching, use all live checkpoints, generation 32 from each other branch, and each conventional proposer. School fitness uses four fixed streams per task. Measure all these pupils at generations 1, 2, 4, 8. Only the last is primary. A fresh pupil has the same initialization distribution as a founder.
* Home uses ten generated problems. School uses six problems with new target families. External evaluation uses digits, wine and iris from scikit-learn, four stratified 60/20/20 splits each. Splits reuse data, so these are three datasets. The external table is held out from all evolution and teaching. Classifier search sees external validation feedback by design. No test measurement is an input to selection.

## Scope

This tests a constrained instance of recursive self-improvement under equal objective-query budgets. The network controls its own successor distribution through a fixed interface. An external program fixes representation, score, retention and budgets. Improvements need not accelerate. Novel architectures, unrestricted self-modification, and general intelligence are outside the experiment.
