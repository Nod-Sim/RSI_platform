---
layout: default
title: "Searching for a better persona simulator"
description: "An automated harness optimizer beats Benomar et al. on their public A/B-simulation benchmark, and why we don't fully trust it yet."
---

# Searching for a better persona simulator: an automated optimizer beats Benomar et al. on their public benchmark (and why we don't fully trust it yet)

*Persona-RSI project write-up · December 2026*

---

## Abstract

LLM "personas" (a language model told to answer as a specific customer) are being used to
predict the outcome of A/B tests before running them. Benomar et al. (arXiv 2609.01038)
show that asking each persona to **rate both variants side by side on a 1–10 scale** works
best, and they release a public benchmark built from MovieLens and Book-Crossing ratings so
others can reproduce the method.

We reproduce their method on that benchmark, then point an automated harness optimizer, in
the style of Meta-Harness (arXiv 2603.28052), at it. An LLM proposer reads earlier
candidates' code, scores and raw traces and writes a new simulator each epoch. After five
epochs, the selected simulator was frozen in writing and scored **once** on held-out films
and books the search never saw.

On those held-out items it reaches **83.2% directional accuracy against 67.7%** for the
paper's method, run on identical pairs (**+15.5 points, ±1.5**). By dataset that is **+25.0
on films and +6.0 on books**, with better calibration on both. It wins at every effect size.

There is an important caveat. The winning simulator asks each persona for the **crowd's
average rating**, and its system prompt tells the model to use what it knows about how titles
were received. The gain is four times larger on famous films than on books. That is the
pattern you would expect if the model is **recalling public ratings rather than simulating
people**. We read the result as "the optimizer found a much better way to score this
benchmark", not yet as "the optimizer found a better persona simulator". Section 8 explains
why, and what would settle it.

---

## 1. Why simulate A/B tests at all?

An A/B test shows two versions of something (a page, a product listing, a headline) to real
users and measures which does better. Tests are slow and expensive, and most ideas lose. If
a model could predict the likely winner beforehand, teams could test only the promising ideas.

The proposal behind this line of work is to build a panel of AI personas, each conditioned
on a realistic customer profile. Show each persona both versions and aggregate their
reactions into a predicted winner. The open questions are how to ask, whom to simulate, and
how to aggregate. Those are design choices, and design choices can be searched.

That is the idea of this project: take a published persona simulator, treat its whole design
(prompt, persona rendering, parsing and aggregation) as code, and let an automated optimizer
try to improve it. All of it happens under rules that stop us fooling ourselves.

---

## 2. Related work

**LLMs as stand-ins for people.** Argyle et al. ("Out of One, Many", 2023) showed that
language models conditioned on demographic backstories can reproduce some population-level
survey patterns, which they called "silicon samples". Park et al. ("Generative Agents",
2023) built agents with memory and personas that produce believable individual behaviour.
Both raise the question this project inherits: when does a persona-conditioned model capture
real preferences, and when does it only produce plausible text?

**Benomar et al. (arXiv 2609.01038): the method we try to beat.** They evaluate how to turn
personas into A/B predictions. Their main findings:
- **How to ask:** asking for **pairwise ratings** (both variants shown together, each rated
  1–10) beats independent ratings and binary choices. On their proprietary A/B tests,
  pairwise rating reaches 0.75 accuracy on click-through tests and 0.80 on subscription
  tests (n = 20 tests per use case).
- **Which data:** personas built from **open e-commerce data** (a public, CC0 Amazon-purchase
  dataset) track personas built from their own proprietary customer data closely.
- **The public benchmark (their Section 6):** so others can reproduce the method, they build
  A/B-style pairs from MovieLens, Book-Crossing and Jester. Each pair is two items, and the
  real winner is the item with the higher average human rating. They report accuracy as a
  **curve against effect size**: how far apart the two items' real average ratings are.

**Hut & Masoero (arXiv 2608.02345): floors and ceilings.** They argue that a simulator's
accuracy only means something next to two references:
- the **floor:** what a trivial rule such as "always pick version 2" scores
- the **ceiling:** how often the real-world result would replicate if the experiment were rerun

Their sign accuracy of 0.70 on marketing tests sits at a replication ceiling of 0.69, which is
why they report no clear directional signal. We report floors and ceilings next to every
accuracy for this reason.

**Meta-Harness (arXiv 2603.28052): the optimizer.** An agentic proposer improves a harness
(the code around a model) by reading previous candidates' source code, scores and **raw
execution traces**, then writing the next candidate. Their key result is that raw traces
matter: 50.0 with traces against 34.6 with scores alone. Our optimizer follows this design.

**Benchmark contamination.** A well-known problem in LLM evaluation is that benchmark answers
may sit in the model's training data. MovieLens and Book-Crossing ratings of famous titles
are widely discussed online. That is the main threat to our result (Section 8).

---

## 3. The benchmark and the baseline

### 3.1 The task

| | |
|---|---|
| **Items** | The 100 most-rated items per dataset: MovieLens 1M (films) and Book-Crossing (books) |
| **A "test"** | A pair of items. Truth = which has the higher mean human rating |
| **Effect size** | \|mean rating A − mean rating B\|. Small = near-tie, large = clear winner |
| **Metric** | Directional accuracy (the predicted winner is the real winner), reported **by effect-size tercile** |
| **Calibration** | Brier score of the predicted probability that version 1 wins. Lower is better; 0.25 = coin flip |

Jester (jokes) is in their benchmark, but the joke texts are no longer served, so a persona
cannot read them. We use it for ceiling analysis only and do not score it.

### 3.2 Splits: by item, not by pair

The 100 items are split into **60 search items and 40 held-out items** before anything is
run. Pairs are built only *within* each side. This matters: if pairs were split at random,
the same film would appear on both sides, and a simulator tuned on the search pairs would
already "know" where that film stands. With item-disjoint splits, a held-out score measures
generalisation to films and books the optimizer has never seen.

We use 600 sampled pairs per split per dataset, so 1,200 search pairs and 1,200 held-out
pairs.

Inside the search side, the optimizer gets a further split:

| Split | Size per dataset | Who sees it | Purpose |
|---|---|---|---|
| **Train** | 60 search pairs (10%, stratified by effect size) | The proposer: scores, traces, ground truth | Where ideas are made |
| **Validation** | 60 *other* search pairs | Never the proposer | Picking the winner |
| **Held-out** | 600 pairs from the 40 held-out items | Nobody until the end; scored once | The result |

### 3.3 The baseline (comparator)

Our comparator is a frozen re-implementation of Benomar et al.'s Section 6.1 configuration:
- pairwise 1–10 rating, with both items shown together under neutral labels (`widget_1`, `widget_2`)
- reasoning before scores
- presentation order randomised per persona
- 10 personas drawn from the open e-commerce pool
- aggregation by the mean per-persona rating difference, with a cross-persona standard error

The simulator model is Claude Haiku 5.5 throughout.

---

## 4. Reproducing the paper first

A pre-registered rule said: *a baseline we cannot reproduce is not a baseline we can beat.*
Our first reproduction failed, and the reasons were our own mistakes, so they are worth
recording.

1. **We were aiming at the wrong number.** The 0.70–0.80 figures in the paper come from
   their *proprietary* A/B tests, not this benchmark. Section 6.2 reports no single accuracy
   at all, only a curve and three qualitative claims:
   - accuracy rises with effect size
   - it is clearly above chance at moderate effect sizes
   - open and proprietary personas trend similarly (untestable without their private pool)
2. **We used the wrong aggregation.** We had used *relative* lift, dividing each persona's
   difference by its reference score. Section 6.1 specifies a *raw* rating difference. With
   relative lift, a persona that rates 2 → 3 counts four times as much as one that rates
   8 → 9, even though both prefer the second item by one point.
3. **A third bug, found later by the optimizer itself.** Our comparator seeded the
   presentation order with the first 48 characters of the persona text. That is the same
   profile header for every persona, so **every persona saw item 1 first on every pair**.
   We fixed it in a new frozen file (`benomar_public_sec6_fixed`) and re-scored everything.
   Accuracy was unchanged (64.2% train, 65.0% validation), so none of the gains below come
   from this bug.

With these corrections, both testable Section 6.2 claims hold on both datasets. Accuracy rises
with effect size and is well above chance at moderate effects:

| Search split, all 600 pairs | Overall | Small effects | Medium | Large |
|---|---|---|---|---|
| MovieLens, fixed comparator | 57.5% | 50.0% | 59.0% | 63.5% |
| Book-Crossing, fixed comparator | 67.5% | 53.5% | 67.0% | 82.0% |

On the held-out items the comparator lands close to the paper's published open-persona
("e-commerce") curve. That is the evidence that our baseline is faithful and the comparison
is fair.

Two honest notes about the baseline:
- On MovieLens it is barely above the floor ("always pick version 2" scores 56.3%).
- Its Brier score (0.35) is worse than a coin flip, so it is badly overconfident.

---

## 5. Our method: an automated harness optimizer

### 5.1 One epoch

```
            ┌─────────────────────────────────────────────────────────────┐
            │  Proposer (Claude Opus 5.5, read-only file tools)           │
            │  reads: every earlier candidate's code, train scores,       │
            │         per-pair verdicts and raw simulator traces          │
            └──────────────────────────┬──────────────────────────────────┘
                                       │ writes one new harness.py
                                       ▼
   static gate ──► smoke test ──► score on TRAIN ──► score on VALIDATION ──► leaderboard
   (imports,        (contract,      (proposer sees     (proposer never sees;
    no I/O, no       parses one      the result)        stored outside its
    item titles)     response)                          workspace)
```

A **harness** is a small Python module with four functions: `build_persona` (how the profile
is written), `render_pair` (the prompt), `decide` (how one response becomes a vote) and
`aggregate` (how ten votes become a prediction and a probability). It can also choose how
many personas to use and which persona pool. Everything else, including the data, the
simulator and the scoring, is fixed.

### 5.2 Guardrails, enforced in code

- **Held-out is unreachable.** The proposer's only tools are Read, Grep and Glob, confined to
  its workspace. A permission check resolves every path, follows symlinks, rejects `..` and
  absolute globs, and denies anything outside the workspace.
- **Leak audit before every proposer call.** The whole workspace is scanned for held-out pair
  IDs, held-out item texts (1,279 fingerprints) and validation pair IDs. If any appear, the
  run stops with `LeakError` and the proposer is never called.
- **Validation is invisible.** Validation scores live outside the workspace, so the proposer
  cannot tune to them.
- **Paired comparison.** Every candidate is scored on byte-identical pairs, with personas and
  cache shared with the comparator. Gains are paired differences with paired standard errors.
- **Pre-registration.** The claim, the metrics and a five-part decision rule were written
  before searching. Every change was recorded as a dated amendment *before* its results were
  seen. The selected candidate's file hash was recorded before the held-out run.
- **Budget.** A hard cap on simulator calls per run. Prompts that were already answered come
  from cache for free, which the proposer learned to exploit (epochs 2 and 5 cost zero calls).

The optimizer is packaged as a reusable class with a YAML config:

```python
from persona_rsi import Optimizer, SplitConfig

opt = Optimizer("search_runs/mine", split=SplitConfig(sample_pct=10, val_pct=10))
opt.run(epochs=5)
best = opt.best()          # ranked on validation
```

---

## 6. What the optimizer found

| Epoch | Idea (in the proposer's own words, shortened) | Train gain | Validation gain | Validation accuracy |
|---|---|---|---|---|
| 0 | Comparator | — | — | 65.0% |
| 1 | Ask each persona for its own rating **and the crowd's average rating**; fix the order bug | +14.2 | +17.5 ±5.3 | 82.5% |
| 2 | Blend crowd estimate (65%) with personal rating (35%), recalibrate (0 new calls) | +18.3 | +20.0 ±5.1 | 85.0% |
| 3 | Audience framing for books | +12.5 | +16.7 ±5.3 | 81.7% |
| 4 | Name the source and its scale ("MovieLens, 1–5 stars, around 2000") | +15.8 | +20.8 ±4.9 | 85.8% |
| **5** | **Best prompt per dataset: epoch 4's for films, epoch 2's for books (0 new calls)** | **+20.8** | **+22.5 ±4.9** | **87.5%** |

Gains are in accuracy points against the comparator, on 120 pairs.

Three observations:

1. **The first idea did most of the work.** Asking for the crowd's average rating jumped from
   65% to about 83%. Later epochs refined it.
2. **No sign of overfitting the training pairs.** Every candidate scored *at least as well* on
   validation as on training.
3. **The proposer read the traces.** It found the comparator's order bug from raw responses,
   noticed that naming "MovieLens" helped films while naming "Book-Crossing" hurt books, and
   assembled epoch 5 from already-cached prompts so it cost nothing to evaluate.

The selected simulator (epoch 5) in brief:
- **System prompt:** a keen film-goer and reader who *"know[s] well-known films and books and
  how they were received... use what you know"*.
- **Persona:** demographics and interests only.
- **Two questions per item:** the persona's own 1–10 rating, and its estimate of the crowd's
  average rating. For films, the crowd question names MovieLens and its 1–5 star scale.
- **Prediction:** a 65/35 blend of crowd estimate and personal rating, averaged over 10
  personas and turned into a probability.

---

## 7. Results

### 7.1 Full search split (all 1,200 search pairs)

| Dataset | Selected simulator | Comparator | Gain | Won / lost |
|---|---|---|---|---|
| MovieLens | 83.3% | 57.5% | +25.8 ±2.6 | 202 / 47 |
| Book-Crossing | 75.5% | 67.5% | +8.0 ±2.0 | 93 / 45 |
| **Both** | **79.4%** | **62.5%** | **+16.9 ±1.6** | 295 / 92 |

The gain held on the full search split, but on books it was about a third of what the small
training and validation samples suggested. Small screens overstate gains.

### 7.2 Held-out: the single pre-registered evaluation

600 pairs per dataset, from 40 items per dataset that the search never touched:

| Dataset | Selected simulator | Comparator | Gain | Won / lost | Brier: simulator vs comparator |
|---|---|---|---|---|---|
| MovieLens | **88.7%** | 63.7% | **+25.0 ±2.3** | 170 / 20 | 0.080 vs 0.300 |
| Book-Crossing | **77.7%** | 71.7% | **+6.0 ±2.0** | 88 / 52 | 0.156 vs 0.234 |
| **Both (1,200)** | **83.2%** | **67.7%** | **+15.5 ±1.5** | 258 / 72 | — |

**By effect size (held-out):**

| | Small effects | Medium | Large |
|---|---|---|---|
| MovieLens: comparator → simulator | 55.5% → **72.0%** | 61.0% → **94.5%** | 74.5% → **99.5%** |
| Book-Crossing: comparator → simulator | 55.0% → **58.0%** | 71.0% → **78.0%** | 89.0% → **97.0%** |

Held-out results match the search results closely (films +25.8 → +25.0, books +8.0 → +6.0),
so the gain carries over to unseen items. Against Benomar et al.'s published Figure 4, read
by eye, the simulator sits above both their open-persona curve and their proprietary
"deep pool" curve on MovieLens in every effect-size band.

### 7.3 Against the pre-registered decision rule

| Condition | Status |
|---|---|
| 1. Paired accuracy gain > 2 × paired SE, on identical pairs | ✅ Films 10.9 SE, books 3.0 SE |
| 2. Gain holds in ≥ 2 effect-size bins of ≥ 100 pairs | ✅ Same direction in all three bins (200 pairs each) on both datasets. Per-bin significance not separately tested |
| 3. Brier not worse by > 2 SE | ✅ Better on both |
| 4. Direction consistent across MovieLens and Book-Crossing | ✅ |
| 5. Transfers unchanged to a second simulator model | ⏳ **Not yet run** |

Under our own pre-registration, a full claim needs all five conditions, so **the formal
status is a partial result until condition 5 is run.**

---

## 8. Is this reward hacking?

The data side is clean:
- held-out items were unreachable and audited
- the winner was frozen in writing before held-out was scored
- the comparator bug was fixed and did not matter
- the held-out set was scored once

But the optimizer was rewarded only for directional accuracy on this benchmark, and it found
a route that this benchmark rewards and real A/B tests might not.

**The concern.** The benchmark's ground truth is the *public average rating of well-known
titles*. A model that has memorised that MovieLens users loved one film and were lukewarm
about another can answer correctly without simulating anybody. The winning simulator is built
to draw on exactly that knowledge:
- Its system prompt tells the model it knows how well-known titles were received, and to use
  that.
- Its film prompt asks for the title's average rating *in the MovieLens data, around 2000, on
  a 1–5 star scale*.
- The persona's own preference carries only 35% of the weight.

**The evidence points the same way:**
1. **Films +25 points, books +6.** Famous films are far better known than the 2004
   Book-Crossing ratings of books.
2. **Naming the dataset helped films and hurt books** (epoch 4).
3. **Every winning idea is a version of "estimate the crowd's rating."** No epoch improved
   the personas themselves. In an earlier experiment on MovieLens, a much more
   representative persona pool bought no accuracy (−1.3 ±1.8 points, a tie).

Put plainly, we probably learned that *recalling public ratings beats simulating personas on a
benchmark made of public ratings.* That is a real and useful finding about the benchmark. It is
not yet evidence of a better A/B-test simulator.

**What would settle it**, all on the search split so held-out stays clean:

| Check | If it's memory | If it's real simulation |
|---|---|---|
| No personas: ask only the crowd question | About as good as the winner | Clearly worse |
| Hidden titles: replace names with neutral descriptions | The gain collapses | The gain mostly holds |
| Items with no famous ratings to recall (e.g. obscure or post-cutoff items) | Little or no gain | Similar gain |
| Second simulator model (condition 5) | May differ with the model's knowledge | Transfers |

**And the fix if it is memory:** re-run the optimizer with the crowd question disallowed and
titles hidden, so the only way to score is better simulation of preference.

---

## 9. Limitations

- **Two of the paper's three datasets.** Jester is unscorable without joke texts.
- **One simulator model** (Claude Haiku 5.5). Condition 5 is still pending.
- **Five epochs, one run.** Meta-Harness budgets around 60 candidates. With fewer candidates
  there is less selection inflation, but also less search.
- **Public benchmark only.** These are rating-preference pairs, not live A/B tests with clicks
  or purchases. Nothing here says anything about Benomar et al.'s proprietary results.
- **Known deviations, recorded in advance:**
  - MovieLens ml-1m (integer 1–5) rather than the half-star release
  - Book-Crossing from a GitHub mirror of the standard dump
  - pairs subsampled to 600 per split
  - effect-size bins are terciles
- **Figure comparisons** with the paper are read off their plots by eye.

---

## 10. Reproducibility and cost

| Stage | Simulator calls |
|---|---|
| Search, 5 epochs (train pairs) | 2,890 |
| Validation backfill | ~2,900 |
| Full search split (1,200 pairs) | ~10,500 |
| Held-out (both versions, 1,200 pairs) | 24,000 |

All responses are cached, so every number here can be re-printed with zero calls.

The code, harness sources, pre-registration (with Amendments 1–4 and the held-out run record,
including file hashes), per-pair verdicts and notebooks are kept in a private research
repository and are available on request. The raw datasets are not redistributed; MovieLens's
licence does not allow it. The exact benchmark items are pinned by SHA-256 fingerprints.

---

## References

- Argyle, L. P., et al. (2023). *Out of One, Many: Using Language Models to Simulate Human Samples.* Political Analysis.
- Benomar et al. (2026). arXiv 2609.01038. Persona-based A/B test simulation; the public reproduction benchmark (Section 6).
- Hut & Masoero (2026). arXiv 2608.02345. Floors and replication ceilings for simulated A/B tests.
- Meta-Harness (2026). arXiv 2603.28052. Agentic harness optimization from code, scores and raw traces.
- Park, J. S., et al. (2023). *Generative Agents: Interactive Simulacra of Human Behavior.* UIST.
