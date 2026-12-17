# Results on the stage-2 partitions (2026-12-17, English, monolinguals, R1)

Scripts 05-12 rerun unchanged on the three partitions proposed in `analysis_table_plan.md`
(`leiden_g2`, `leiden_g4`, `infomap`; cues only), with `scripts/13_run_partitions.py`
(10,000 random partitions per test). Outputs per partition are in `results/by_partition/<variant>/`,
one summary table in `results/tables/switch_by_partition_en.csv` (`scripts/14_summarise_partitions.py`).
The environment reproduces the committed provisional `models_en.csv` to 1e-7.

Not done: response-only words as a robustness check, Dutch / L2 readers (hypothesis 3), the
context-window switch variable. The top-level `results/tables/*_en.csv` still hold the provisional run.

## Hypothesis 1 (all word classes, previous content word in the sentence)

Switch effect with 95% CI; durations: 12,424 tokens, skipping: 12,721 tokens.

| partition | fields | first fixation | gaze duration | skipping (odds ratio) |
|---|---|---|---|---|
| `leiden_g2` | 57 | +0.5% (-0.7 to +1.7), p = 0.45 | -0.1% (-1.5 to +1.3), p = 0.91 | 1.01 (0.95 to 1.07), p = 0.73 |
| `leiden_g4` | 123 | +0.1% (-1.4 to +1.5), p = 0.91 | -0.8% (-2.5 to +0.9), p = 0.35 | 1.01 (0.93 to 1.10), p = 0.75 |
| `infomap` | 697 | -0.5% (-2.9 to +1.9), p = 0.68 | -0.6% (-3.4 to +2.3), p = 0.67 | 1.00 (0.88 to 1.14), p = 0.96 |

No switch effect in any partition. In the checks of script 08 (no association strength, sentence
surprisal, weighted, at least 5 readers) the estimate stays within +-1% and p above 0.27.

## Hypothesis 2 (permutation test, one-sided p)

| partition | first fixation | gaze duration | stay rate: real vs random partitions |
|---|---|---|---|
| `leiden_g2` | 0.27 | 0.48 | 5.7% vs 2.2% |
| `leiden_g4` | 0.42 | 0.66 | 4.0% vs 1.2% |
| `infomap` | 0.53 | 0.55 | 1.9% vs 0.5% |

The real partitions group neighbouring words 2.5 to 3.9 times more often than random partitions
(p < 0.001 each) but do not predict reading times better.

## Same-class models (exploratory): noun -> noun, first fixation

| partition | within the sentence (3,617) | part scope (6,886) | permutation p (part scope) |
|---|---|---|---|
| `leiden_g2` | +1.6%, p = 0.13 | +1.7%, p = 0.041 | 0.064 |
| `leiden_g4` | +1.3%, p = 0.27 | +1.9%, p = 0.046 | 0.057 |
| `infomap` | +1.9%, p = 0.28 | +3.3%, p = 0.026 | 0.007 |

Same direction everywhere, gaze duration +0.8% to +2.7% (not significant). Over all 54 tests in the
summary table 6 have p < 0.05 and none passes Bonferroni (0.0009). Verbs: no slowdown; `infomap`,
part scope: -4.0% (p = 0.014).

## L2 readers and total reading time (`scripts/15_l2_and_total_time.py`, 2026-12-17)

Fixed before the run: the confirmatory test is the noun -> noun switch on log first fixation for the
bilinguals reading English (19 readers, 9.5 per token), part scope, in each of the three partitions
(threshold 0.05 / 3 = 0.0167). All else is exploratory. Table: `results/tables/l2_total_time_en.csv`.

| partition | L2, noun -> noun, first fixation (confirmatory) | permutation p | monolinguals, same test |
|---|---|---|---|
| `leiden_g2` | +1.3% (-0.9 to +3.4), p = 0.25 | 0.18 | +1.7%, p = 0.041 |
| `leiden_g4` | +2.2% (-0.2 to +4.6), p = 0.078 | 0.066 | +1.9%, p = 0.046 |
| `infomap` | +1.7% (-1.9 to +5.4), p = 0.37 | 0.14 | +3.3%, p = 0.026 |

- Not confirmed: same direction and similar size as in the monolinguals, but no test reaches 0.0167
  (or 0.05).
- All 36 noun -> noun estimates (3 partitions x 2 reader groups x 2 scopes x 3 outcomes) are
  positive, +0.1% to +3.3%. They share tokens and the outcomes correlate, so this is not 36
  independent confirmations.
- Total reading time, all word classes: no switch effect in either group (-1.4% to +0.3%, p >= 0.21).
  For nouns it is +0.1% to +2.4%, never significant.
- L2 readers, all word classes: no effect, except first fixation with `leiden_g2` (+1.6%, p = 0.048).

## Switch over a context window (`scripts/16_context_window.py`, 2026-12-17, exploratory)

With one previous word only 2-6% of the pairs are stays. Here a word is a stay when one of the
previous k content words (same part of the novel) is in its community. k = 6 was fixed before any
reading time was used: the smallest window with at least 20% stays for `leiden_g2` (stay shares for
k = 1..6: 5.5, 9.5, 13.2, 16.7, 19.9, 22.7%). Table with all k: `results/tables/context_window_en.csv`.

All word classes, log first fixation, monolinguals, 17,047 tokens:

| partition | stays k = 1 -> k = 6 (random partitions, k = 6) | previous word only (k = 1) | window of 6 | permutation p |
|---|---|---|---|---|
| `leiden_g2` | 5.5% -> 22.7% (14.6%) | +0.5% (-0.5 to +1.6), p = 0.34 | +0.4% (-0.2 to +1.0), p = 0.15 | 0.14 |
| `leiden_g4` | 4.1% -> 16.3% (9.3%) | +0.5% (-0.8 to +1.8), p = 0.46 | +0.5% (-0.2 to +1.2), p = 0.13 | 0.11 |
| `infomap` | 2.0% -> 8.8% (5.3%) | -0.6% (-2.7 to +1.6), p = 0.60 | +0.7% (-0.3 to +1.8), p = 0.16 | 0.09 |

- The intervals are about half as wide, and the estimate stays small: +0.4 to +0.7%, not significant.
- Gaze duration: -0.1% to +0.1% (p >= 0.74).
- First-fixation estimates are positive for 17 of the 18 partition x k combinations; two of the
  sensitivity windows reach p < 0.05 (`leiden_g4`, k = 2 and 3), the pre-set k = 6 does not.
- Nouns (window over the previous k nouns): the k = 1 hint does not carry over, +0.0 to +0.6% at
  k = 6 (p >= 0.43); it shrinks steadily as the window grows.
