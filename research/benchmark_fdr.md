# Benchmark-level guarantees: can MMC e-values be combined with e-BH?

Status: open question, research branch only. Nothing here changes `main` or the published
results.

## Question

Each early-stopping rule in this library decides one question at a time. A benchmark user
often wants a different guarantee: *among all the questions the rule certified, the expected
share of wrong certifications is at most alpha* (a false discovery rate over questions).
e-BH (Wang and Ramdas, 2022) gives exactly that from one e-value per question, under any
dependence between questions, provided

    E[e_j * 1{certification j is false}] <= 1   for every question j.        (*)

Proof sketch: e-BH rejects j only if e_j >= m / (alpha R), so 1{j rejected}/R <= alpha e_j / m,
and FDR = E[sum_j 1{j rejected and false} / R] <= (alpha/m) sum_j E[e_j 1{j false}].

## What is and is not established

- `scstop.multiple.e_bh` is the standard procedure; it is tested against its definition.
- For a **fixed** pair of hypotheses, a non-negative supermartingale stopped at any time is an
  e-value (optional stopping and Fatou), and the minimum of two e-values is an e-value for the
  union of their nulls. My plan for this branch assumed this covers MMC.
- **It does not, as far as I can show.** MMC re-chooses the leader and runner-up from the data
  before every draw, so the claim certified at the end ("the returned answer is the unique
  mode") is data-dependent. The paper's Theorem 3.1 controls the e-processes under a per-round
  null; this repository's earlier audit (`research/scripts/mmc_audit.py`) already separated that
  from the event a user cares about. At each round one of the two e-processes is a fair or
  unfavourable bet for a wrong leader, but *which* one can switch over time, so the minimum is
  not obviously bounded in expectation. Property (*) for `mmc_evalue` is therefore **unproved**.
- CITE (arXiv 2605.05873) certifies a target fixed in advance and leaves certifying the
  empirical leader as future work, so it does not close this gap either. It is not added as a
  baseline here: its betting grid and weights have no stated defaults, and an adaptation (for
  example choosing the target on a held-out prefix) would be this repository's method, not
  theirs.

## Monte Carlo check of (*)

`research/scripts/benchmark_fdr.py --reps 20000 --trials 1000` (synthetic categorical answer
distributions; a claim counts as false on an exact tie). "Stopped" is MMC as published
(epsilon = 0.1, budget 64); "fixed" runs both e-processes to n = 64 without early stopping.
Entries are the estimate of E[e * 1{false}] with a 95% interval.

| Answer distribution | Stopped | Fixed n = 64 |
| --- | ---: | ---: |
| 0.90 / 0.10 | 0.000 | 0.000 |
| 0.70 / 0.30 | 0.017 ± 0.007 | 0.000 |
| 0.55 / 0.45 | 0.222 ± 0.023 | 0.039 ± 0.020 |
| 0.50 / 0.50 (tie) | **1.010 ± 0.045** | 0.437 ± 0.194 |
| 0.40 / 0.35 / 0.25 | 0.122 ± 0.014 | 0.055 ± 0.003 |
| 0.36 / 0.34 / 0.30 | 0.124 ± 0.013 | 0.080 ± 0.014 |
| 0.45 / 0.45 / 0.10 (tie) | 0.851 ± 0.040 | **1.040 ± 0.898** |
| 0.50 / 0.48 / 0.02 | 0.395 ± 0.029 | 0.125 ± 0.039 |
| 0.30 / 0.28 / 0.14 / 0.14 / 0.14 | 0.029 ± 0.004 | 0.022 ± 0.001 |

Follow-up on the heavy-tailed case (`research/scripts/tie_tail.py --reps 200000`, fixed n = 64,
0.45/0.45/0.10): mean 0.692, batch-means 95% interval ±0.352; batch means range 0.37 to 4.04;
the largest e-values on false claims were 3,450 to 21,572, and the top 10 of 200,000 runs carry
39% of the mean.

Mixed benchmarks (`m = 100` questions drawn from the distributions above, e-BH at alpha = 0.1 on
fixed-n e-values, 1,000 benchmarks): FDR 0.0009 (upper 95% 0.0013); on average 15.0 questions
certified, all with a unique mode.

## Reading

- No case shows a clear violation of (*). The stopped exact tie sits at the boundary
  (1.010 ± 0.045), which is what MMC's own guarantee predicts there: it stops wrongly with
  probability about epsilon, with e about 1/epsilon.
- The fixed-n three-way tie is heavy-tailed: a handful of runs dominate the mean, so simulation
  cannot settle (*) there. That is the case where the leader switches between two equally likely
  answers while a rare third answer feeds the "others" process.
- The benchmark-level FDR is far below alpha, mostly because e-BH certifies few questions at
  n = 64. This is not evidence of validity in hard cases; it is evidence of low power.

## Next steps (not started)

1. Prove (*) for MMC or find a counterexample: the natural route is a fixed-label construction
   (one e-process per ordered pair of labels, combined by a union bound), which is valid by
   construction and can be compared with MMC for power.
2. If (*) fails, a fixed-target method (CITE-style, with the target chosen on a held-out prefix)
   gives valid per-question e-values by construction.
3. Only after 1 or 2: run on the public Large Language Monkeys samples.

No claim from this note goes into the README until step 1 is settled.
