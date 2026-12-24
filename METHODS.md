# Methods and reproduction

The [plan](PROTOCOL.md) was committed locally before generating the initial school and external tables. The [follow-up](FOLLOWUP.md) was committed before generating its additional tables. Neither plan was lodged with an outside registry.

## Reproduce from measurements

Use a Linux system with Python 3, NumPy, GNU Make and g++ with OpenMP. The recorded run used Python 3.12.4, NumPy 1.26.4, g++ 13.3 and 10 CPU threads. The GPU table builder also used scikit-learn 1.4.2 and PyTorch 2.8.0+cu128 on an RTX 3080. The search itself is CPU code.

```sh
make
python checks/repeat.py
```

This isolated replay rebuilds the native library in a temporary directory, uses the supplied tables and checks the recorded arrays and reports. The following commands instead write into the current checkout. One BLAS thread helps reproduce the exact text formatting of the last decimals. Math library and platform changes can alter floating-point results.

```sh
export OPENBLAS_NUM_THREADS=1
python pilot.py
python experiment.py
python analyze.py
python dial.py
python transfer.py
python web/build.py
```

To rebuild the tables, use a separate checkout so you can compare them with the published copy. Omit the device flag for a slower CPU run. Table generation has more potential for cross-platform variation than replay, especially where losses tie during example selection.

```sh
python landscapes.py home --device cuda
python landscapes.py school --device cuda
python landscapes.py away --device cuda
python transfer_tables.py --device cuda
python checks/verify.py
```

For the browser checks, have Node.js and Playwright available, along with Chromium. The tested versions were Node.js 24.10 and Playwright 1.63. The reference script requires the compiled library.

```sh
python checks/reference.py
node checks/browser.cjs
node checks/browser.cjs https://second-seed.leap-forward.ca/
```

The first browser run opens the local HTML and checks that it makes no network requests. The second checks the public site. Each compares the network's validation and test selections with C++ scores in 9,216 rounds, then uses the interface at six viewport sizes. A challenge uses a single reference trial from the first split of the selected dataset. The pages have no response collection backend. The public host uses Cloudflare and can inject web analytics. The offline notebook contains its own data and scripts.

## Classifier recipes

For every task we use a stratified 60/20/20 train, validation and test split, with feature standardization fitted only on training data. Each of the 4,096 recipes trains a one-hidden-layer network for 48 steps of 64 examples on the same initial random tensors and random sample indices. Update branches share padded tensor sizes. The features, labels and generated problems are created by [landscapes.py](landscapes.py) and [transfer_tables.py](transfer_tables.py). The inputs for the public tasks come from [scikit-learn's bundled digits, wine and iris datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html). The repository stores measured scores, not the original examples.

| Bit index, low first | When clear | When set |
|---|---|---|
| 0–2 | Three-bit learning-rate exponent | Multiply the base by 2 raised to this exponent |
| 3 | First moment, base 0.005 | Adam-style second moment, base 0.0005 |
| 4 | First-moment decay 0 | First-moment decay 0.9 |
| 5 | Tanh | ReLU |
| 6 | 8 active hidden units | 32 active hidden units |
| 7 | Initialization factor 0.35 | Factor 1.4 |
| 8 | Steady rate | Linear decay to 5% |
| 9 | Fresh random examples | Replace 16 samples with the previous batch's 16 lowest true-class probabilities |
| 10 | Hard labels | Label smoothing 0.12 |
| 11 | No weight decay | Decoupled decay 0.02 including biases |

The training loss is cross entropy. Optimization uses bias correction for both moments, second-moment decay 0.99 and epsilon 1e−8. Hidden width masks and initialization scaling are applied to layer tensors. The optimizer switches describe this implementation exactly, so the first-moment option is a normalized momentum update.

For predictions p and one-hot labels y, raw skill is `1 − mean(sum((p − y)², classes)) / 2`. We multiply by 100 for reporting. A search only accesses validation skill. Other scores can be replaced by arbitrary values without affecting proposals. Each round scores the best validation recipe so far on test data. Averaging over all rounds rewards early discovery. Accuracy in the main table refers to the last round only.

## Neural search rule

Each bit sees five inputs, with bit signs equal to −1 or +1.

1. Twice its current probability minus one.
2. Average sign among the two best candidates of the current round.
3. Sign of this round's winner.
4. Sign of the best candidate retained so far.
5. Sum of top-four signs minus sum of bottom-four signs, divided by eight.

Two tanh units see all five inputs, with no biases. Two output weights produce a scalar z. The next probability of a one is `0.04 + 0.92 × sigmoid(z)`. Shared weights make the rule blind to feature names and bit positions. Every four-bit group with integer value v encodes a weight `0.5v − 3.75`. The founders start near zero with v equal to 7 or 8. Challengers in the first batch cover the full encoding space by uniform draws. It is an intentionally weak starting distribution. The simple control comparisons are essential.

The rule runs twice at different scales. First it searches a 12-bit recipe space. Second, it searches the 48-bit representation of that same rule. Candidate fitness is the mean validation skill of the retained recipes across rounds, cases and fixed search streams. A stable ranking breaks ties by proposal order and an incumbent survives a tie. An initial researcher is evaluated once, followed by 32 batches of eight. The school uses an initial pupil and eight batches. Each branch gets the same number of objective calls. This controls evaluation opportunities, rather than elapsed time or exact instruction counts.

For the elite control each probability moves halfway toward the bit frequency among the best two, clipped to [0.04, 0.96]. The flip control copies the incumbent with independent mutation probability 1 divided by the number of bits. Random always draws fair bits. The exploratory dial encodes copy percentages 50–100 as modes 150–200 for incumbent copying and 250–300 for agreement of the best two. The second rule uses fair bits on disagreement.

## Files and uncertainty

* `vault/*.npz` contain tasks and surfaces with axes case, measurement and recipe. The order is validation skill, validation accuracy, test skill and test accuracy. The original study used 28 tables. The follow-up added 21. The 200,704 classifier fits are shared across all policy searches.
* `results/starts.npz` contains the paired seeds and starting codes. Arm files contain codes and fitness by family and generation. For a key like `pupil-live32-8`, 32 is the teacher checkpoint and 8 is the pupil's learning budget. The neural search itself always uses six rounds.
* `results/exam.npz` holds one array per condition, indexed by family, dataset, aggregation (all rounds or final) and the four measurements. Splits and streams are averaged first. `rounds.npz` keeps aggregate round trajectories. Raw arrays store fractions. Published CSVs multiply them by 100.
* Each of 10,000 bootstrap rows resamples 512 families with replacement while keeping all of a family's matched outcomes together. Reported intervals use the 2.5th and 97.5th percentiles. The repeated splits overlap, the classifier training seeds are finite and the same task tables are shared. These intervals cannot establish generality across domains. Comparisons are descriptive and unadjusted for multiplicity.
* The second study uses independent search draws, school realizations and synthetic exam problems, with the original home objectives. The changed test distribution makes comparisons of absolute scores between studies uninformative.

## Checks and limits

Independent replay recovered every saved numeric array in this environment. The sampled manual and automatic classifier updates agreed within 1.2 × 10⁻⁷ in the resulting measurements for 55 configurations. Independent Python and C++ search runs agreed across 144 one-stream test cases. The scripts also check matching initial draws, first-generation identity and invariance to hidden metrics.

The researcher never updates its architecture, rewrites executable code or alters the evaluator. It learns by selection. Repeated use of small validation panels can reward peculiarities of the sampled tasks. A stronger researcher may still propose poor successors, particularly when the representation grows or the selected training score stops tracking the independent exam.
