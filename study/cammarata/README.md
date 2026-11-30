# An independent test of "neural networks are already clean", on its own terms

**Plan of 2026-11-27, committed before any test sentence was run through a model. Exploratory; not part of paper v1.**
Sources: Cammarata, [Neural networks are already clean](https://already-clean.goodfire.com/) (15 October 2026), and Tigges et al.,
[Neurons as an interpretable basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) (10 November 2026).

The point is a fair test that can come out either way. What can be shown is that the published explanations predict
strong firing, in a lab that did not write them, and that the Batman memes behave like those neurons. It cannot prove the
whole thesis (superposition is absent), and the "90% have one main job" figure has no published protocol to replicate. The
companion paper, on another model (Qwen3.6-35B-A3B), puts 47% of poles at one mode and 69% at one dominant mode.

## Their rules, followed here

Model Qwen3-32B, unquantised. A firing counts only when it is strong (at least 30% of the neuron's strongest corpus
example) and the SwiGLU gate is open. Gate-closed firings with a negative value ("double negative" echoes) are separated,
not mixed in. Poles are separate. Sentences are written from the explanation alone, before any measurement.

## Part 1. Replicate the published test (the method itself)

60 dense neurons drawn at random (seed 20261127) from the 500 Qwen3-32B neurons in the essay's public gallery
(`data/gallery_sample.json`; the explanations are Goodfire's and are not copied here). Fresh agents see only the
explanation and say which pole it describes, then write, per neuron:
5 texts that should fire it, 5 near misses, 5 texts on the most distant concept they can invent, and 1 blind maximum.
A neuron is scored when the writer, from the explanation alone, finds that it describes the positive side.

**Published (200 random gallery neurons, 183 scored):** should-fire texts fire strongly 76% of the time, near misses 11%,
distant texts 1%; the explanation wins 164, ties 15, loses 4. **Replicates** if should-fire is at least 60% and exceeds near misses
by at least 40 points, with distant at most 5%. **Fails** if should-fire minus near miss is below 20 points. Between is partial.

**Added control (theirs has none):** every neuron is also scored on the other neurons' should-fire texts. Strength is judged
against a reference maximum from our own corpus sample, not theirs: the top gate-open response over a fixed public
text sample, recorded with its size. A smaller sample gives lower maxima and so inflates "strong" rates, so the published thresholds
are also reported against the peak value stated in the gallery's own cue list, where there is one.

## Part 2. Are Batman's memes such neurons? (the project's claim)

The same protocol on: (a) the 32 Batman-core meme poles found in Qwen3-32B as in `discover.py` (present in at least 29 of 32
works) with the gate-open rule; (b) 32 random poles of the same layers and activity; (c) 32 **random directions**: random unit
vectors in the same MLP layers' activation space, explained and tested the same way. (c) is the test of whether the neuron basis is
special. Explanations are written by agents from the 12 strongest gate-open passages (with context), and a second, blind agent
writes the texts. Agents are not told which group a unit is in.

**Supported** if (a) beats (c) on should-fire minus near-miss rate by at least 15 points with a unit-level permutation p < 0.05, and
(a) is not more than 10 points behind (b). Also reported: the share of each published Batman meme's strongest corpus firings that
are gate-closed echoes.

## Part 3. The published Batman units, rechecked

For the 31 named units of the paper: what share of their 12 strongest corpus sentences have the gate open, and whether the
name-detector units (24 of 33 by the paper's own count) still look like names when only gate-open firings are kept.

## Compute (not yet approved)

Two short sessions on one rented GPU: about 1 hour to collect top passages and activations, then the agents write, then about 1 hour to score.

## Changes before measurement

- **40 neurons, not 60.** One of the three writers (20 neurons, assigned at random) was stopped partway by a safety classifier and
  saved nothing. Its explanations are ordinary, the cause is unknown, and it was not retried. The 39 of the other 40 that the writers
  judged positive-side are scored.
- **Reference maximum.** The highest gate-open response over our sample (about 5 million tokens, position 0 and attention-sink
  tokens left out: residual norm above 10 times the passage median). "Strong" is 30% of it. Also reported against the highest
  positive value in the gallery's own cue list (`published_peak`).
- **Random directions.** Unit Gaussian vectors over a layer's MLP activations, each channel first divided by its RMS on the sample, so that
  a few loud channels do not decide. No gate rule applies to them.
- **Part 2 units.** Top families of `discover.py`'s rule on gate-open 32B activations, strongest first, up to 32 families (fewer if
  fewer exist). They are not filtered for names. Passages for explanations come from the same pool for every group.
- **Part 2: 90 of 96 units.** One writer was stopped by a safety classifier while on six units and did not produce them; they were not retried.
  Their groups are in `results/cammarata/units.json` (the `blind` ids absent from `part2_texts.json`), logged before scoring. Every other unit
  has 5, 5, 5 and 1 texts. Random directions are scored without the gate rule, as planned.

---

## Results (30 November 2026; verdicts computed by `analyze.py`, written before scoring)

**Part 1 replicates.** 39 random Qwen3-32B neurons, explanations from the gallery, 16 blind texts each written here. Should-fire texts
fire strongly 95.9% of the time (published 76%), near misses 11.3% (11%), distant texts 0% (1%). Won 38 of 39, tied 1 (published
164 of 183, tied 15, lost 4). A neuron fires strongly on other neurons' should-fire texts 0.2% of the time. Against the gallery's own peak values the rates
are 95.4%, 6.2% and 0%. The blind maximum beats the best of 4.2 million tokens in 74% of cases. `summary.json`.
*Reading it:* the published explanations predict strong firing here, in independent hands. It does not show that each neuron has
one job, or that superposition is absent. The gallery's explanations were written after its own probing, so they were
tested rather than sampled blind, and 39 is fewer than their 183.

**Part 2 is not supported.** The plan's rule (Batman units beat random directions by at least 15 points on should-fire minus near-miss,
p < 0.05, and are within 10 points of random poles) fails: 80.0 against 73.5 points (p = 0.21).

| Group | Should-fire | Near miss | Distant | Other units' texts | Explainers' confidence high / low |
| --- | --- | --- | --- | --- | --- |
| Batman-core poles (29) | 88% | 8% | 0% | 11% | 16 / 2 |
| Random poles (30) | 77% | 2% | 0% | 0.2% | 16 / 5 |
| Random directions (31) | 87% | 14% | 20% | 29% | 1 / 23 |
| Gallery neurons (39) | 96% | 11% | 0% | 0.2% | (Goodfire's) |

**Post hoc, not a verdict (`posthoc.json`).** The plan's score is too easy for random directions: it counts any text at 30% of the maximum,
and directions, having no gate and being dense, exceed it on 29% of unrelated texts. A threshold-free specificity score (a unit's own texts
outrank other units' texts) is 0.963 (Batman), 0.974 (random poles) and 0.899 (directions): neurons exceed directions (p = 0.004 and 0.002),
Batman poles do not differ from random poles (p = 0.76). The agents' own labels say the same: 23 of 31 directions, 2 of 29 Batman and 5 of 30
random poles got a low-confidence explanation (Fisher p < 0.00001; `design_power.json`). These were found after seeing the results, so they need a new test.

**Batman's "core" contains units that are not about Batman.** Of the 32 Batman poles, 9 have no Batman passage among their 12 strongest in the
pool, and the explanations of 7 of the 29 tested are about something else (Barcelona, SQL Server, nuclear physics, weight-loss claims, Python tests). The plan's rule, present in 29 of 32 works, counts any firing above the film bar,
however weak relative to the unit's own maximum. Part 2's units come from Batman text only because the film bar is low.
`batman_passage_share.json`.

**Part 3.** The 31 units of the published paper are not echoes: 99% of their 12 strongest firings have the gate open, in unquantised
Qwen3-8B.

**What this does and does not show.** It replicates the published test of neuron explanations. It does not show that the 90% figure holds, that superposition is absent, or that Batman's memes are the same kind of unit as
any clean neuron. Agents wrote and read the texts, and the pool is 4.2 million tokens, not 10 billion.

**Added 30 November.** The six unwritten units' explanations are ordinary (the name Bruce, "gameplay", Chinese policy prose, institutional services,
machinery characters, rare sub-words). Some units may lack Batman passages in their top 12 partly because the broad sample is far larger than
the Batman corpus. The follow-up is in [`PLAN2.md`](PLAN2.md), not yet run.
