# Plan 2: are Batman's memes clean neurons? A fresh test

**Plan of 2026-11-30. Nothing here has been run. It needs approval to spend.** It follows `README.md`, whose Part 2 was not supported.
Part 2's lessons were learned from its results, so this test uses new units, new texts and rules fixed here. Once approved, the
code and any last change are committed before a model is run. Exploratory; not part of paper v1.

## What went wrong in Part 2, and the fix

| Problem | Fix |
| --- | --- |
| "Present in 29 of 32 works" counted weak firings; 9 of 32 units had no Batman passage among their 12 strongest | A unit counts in a work only if it fires **strongly** there |
| The 30%-of-maximum bar is easy for dense random directions (29% of unrelated texts pass) | A threshold-free score |
| Each group was compared with its own group's texts | One common pool of texts for every group |
| That score is near its ceiling for neurons (0.97 to 0.98) | Two harder tests: rewording, and a blind count of jobs |
| Nothing showed the test can spot a unit with two jobs | Units made of two neurons, as a known-answer control |
| The GPU sat idle while agents wrote; two agents were stopped mid-batch and lost 26 units | Two short pods; batches of 8 units |

## Units (Qwen3-32B, unquantised; none of the 32 Batman poles or 64 controls used before)

- **Batman, 40.** For each gate-open pole, its reference is its highest response over the pool (4.2 million tokens plus the Batman corpus).
  A work carries it when any sentence reaches **30% of the reference**. A pole qualifies when at least 6 of the 32 Batman works carry it
  and at most 1 of the 69 ordinary films does. Poles that fire together are merged as before (correlation 0.5). 40 families are
  drawn **at random**, not from the top. If fewer than 40 qualify, all are used; fewer than 20 means "not run".
  The number that qualify is itself a result: how many Batman memes survive Cammarata's rule, against 110 families in Qwen3-32B under the old one.
- **Random poles, 40.** Same layers, similar maximum, no Batman condition.
- **Random directions, 40.** Same layers, channels divided by their RMS, unit length.
- **Two-neuron mixtures, 20.** The sum of two random poles from one layer, each divided by its reference. Known to have two jobs.

## Steps

1. Pod 1: references, qualification, selection, top passages. Delete the pod.
2. Explainers (blind, 12 passages per unit) write an explanation, a confidence, and the **number of distinct jobs** (1, 2, 3 or more, none).
   A separate blind agent, seeing only the explanations, classes each as a name, a word or token, a form, or an idea.
3. Writers (blind, explanation only) write 5 **fire** texts, 5 **reworded** texts that keep the idea but use none of the content words in the
   explanation (a script checks), and 5 **near** misses.
4. Pod 2: score every text on every unit. Delete the pod.

A script fixes the group order, so no agent or file says which group a unit is in. A batch a safety classifier stops is not
retried; its units are logged before scoring. A group that loses more than 15% is "inconclusive".

## Score

Per unit, the mean of two AUCs: its 5 fire texts against its 5 near misses, and against every other unit's fire texts from all groups.
Chance 0.5. Directions and mixtures have no gate rule; poles count gate-open firings only.

## Verdict (fixed now)

The claim below needs all four. Each test is reported whatever the others show.

1. **The test works.** Mixtures are called two or more jobs at least 60% of the time. If not, the job count is uninformative, test 4
   cannot pass, and only tests 2 and 3 are read.
2. **Batman beats random directions** on the score by at least 0.03, one-sided permutation p < 0.05 (20,000 permutations).
3. **Batman is no worse than random poles**: one-sided 95% lower bound of the gap above -0.05 (bootstrap over units).
4. **One main job.** At least 75% of Batman units are called one job, and more than the mixtures (Fisher p < 0.05).

**"Batman's memes are clean neurons, in Cammarata's sense"** is claimed only if all four pass. Tests 2 and 3 passing without 4: "Batman's units are as explainable as any
neuron". Test 2 failing with a one-sided 95% upper bound below 0.03: "falsified". Otherwise "undetermined".

**Ideas, not names (reported whatever happens, and needed for the word "meme").** The same score on the reworded texts, for all Batman units and for
those classed as ideas. If fewer than 10 of 40 are ideas, or the idea units' reworded score is below 0.75, the write-up says that the clean units are mostly names and words.
Nearly all the paper's agreement between models was on names, so this is the likeliest way for the larger claim to fail.

## Power, honestly

`design_power.py`, on this run's units: 40 per group gives a 92% chance of passing test 2 if the gap is as large as it looked (0.055), 72% if
it is three quarters of that, and **33% if it is half**. The gap was seen after the fact, so it is probably smaller. An "undetermined" result is a real
possibility. Test 1 to 4 power for the job count was not simulated: there is no earlier data on it.

## What a pass would and would not mean

It would mean that, in this model, the units a story franchise repeats strongly behave like Cammarata's neurons under his own test, with
controls he did not run. It would not prove that 90% of neurons have one job, that superposition is absent, or that neurons detect memes better
than embeddings (`../scale/` found that they do not in 8B).

## Cost

Two short pods, about 55 minutes in all at about $4.39 an hour: **about $4 to $5, hard cap $10.** Agent use is the larger part:
37 short runs (18 explainer batches, 18 writer batches, one classifier), about 2 to 3 million tokens. The last run's agents used
107,000 to 131,000 tokens each for 20 to 24 units, and much of that is fixed overhead. Batches of 12 instead of 8 would cut it by about a third and lose more
units if one is stopped.
