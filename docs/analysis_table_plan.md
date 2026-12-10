# Plan: analysis table (participant x content-word token)

Goal: one table per language with every content-word token of the GECO novel that occurs in
SWOW (as cue **or** response), each participant's first fixation duration on it, and token-level
surprisal and frequency. No aggregation over word types: every row is one occurrence in its
sentence, so word order (needed for the stay/switch variable) is preserved.

Output: `data/processed/analysis_en.parquet`, built by `scripts/04_build_analysis_table.py`
(English only for now).

## Columns

| group | columns |
|---|---|
| reader | `participant_id`, `reader_group` (mono / bi_L1 / bi_L2), `language` |
| position | `word_id`, `sentence_id`, `position_in_sentence`, `text_index` (running position in the novel), `part`, `trial` |
| word | `word` (as displayed), `form`, `lemma`, `pos`, `word_length`, `swow_node`, `swow_role` (cue / response_only) |
| eye tracking | `ffd`, plus `gd`, `trt`, `skip` for robustness checks; `ffd_outlier` flag (< 80 ms or > 1000 ms) |
| predictors | `surprisal_context` (main), `surprisal_sentence` (robustness), `zipf_frequency`, `freq_missing` flag |

## suggestions

- **Surprisal**: two columns. `surprisal_context` = model sees all preceding text of the same
  part (up to the 1024-token window); `surprisal_sentence` = model sees only the current sentence.
  The main analysis uses `surprisal_context`.
- **Skipped words / short fixations**: keep all rows; `ffd` is null when the word was skipped in
  first pass; extreme fixations are flagged, not dropped. Exclusions happen at modelling time.
- **Frequency norms**: SUBTLEX-UK (British novel) and SUBTLEX-NL, as Zipf values.
- **SWOW**: words that are only SWOW responses are included (`swow_role = response_only`).
  They only get a semantic field if stage 2 builds communities over all nodes, not only cues.

## Decisions: surprisal and frequency (agreed 2026-11-16)

Scope: English only for now. Dutch is not considered.

Surprisal

- **Model:** GPT-2 small (`gpt2`, 124M parameters). Values are in bits (-log2 p).
- **Input text:** the words exactly as displayed in GECO (punctuation and capitals included),
  joined by single spaces, in reading order.
- **Two context settings:** `surprisal_context` (main) conditions on all preceding text of the same
  part of the novel, limited by GPT-2's 1024-token window; the window slides so that every token has
  at least 512 tokens of context. `surprisal_sentence` (robustness) conditions only on the preceding
  words of the same sentence.
- **Word-level value:** plain sum of the surprisals of the word's model tokens. No whitespace
  correction (Pimentel & Meister 2024; Oh & Schuler 2024) is applied.
- **Punctuation is stripped:** model tokens without a letter or digit are not counted, so
  "subsided." gets the surprisal of "subsided". The punctuation is still part of the context the
  model sees. Tokens that are only punctuation ("...") have no surprisal.
- `n_subtokens` gives the number of model tokens counted for the word.

Frequency

- **Norms:** SUBTLEX-UK (`data/frequency/SUBTLEX-UK.txt`), because the novel is British English.
- **Scale:** Zipf = log10((count + 1) / 201.496) + 3, the formula of van Heuven et al. (2014);
  201.496 is the corpus size in millions of tokens plus types. It reproduces the file's own
  `LogFreq(Zipf)` column to the second decimal.
- **Lookup key:** the lowercased word form as displayed, with edge punctuation and the possessive
  "'s" removed. Not the lemma: "ran" gets the frequency of "ran".
- **Missing words:** forms not listed in SUBTLEX-UK get a count of 0 (Zipf 0.70, the lowest
  possible value) and `freq_missing = True`.
- **Hyphenated compounds** are looked up as written ("mother-in-law" is listed). If the compound
  is not listed ("despatch-case") it counts as missing; there is no back-off to its parts.

Sentences

- GECO's per-word `SENTENCE_ID` (ALL sheet, and the `SENTENCE_ID` column of the reading-measures
  table) is unreliable: about 4% of the words are missing from that sheet, and around them the ids
  are shifted by one word. Sentences are therefore taken from the SENTENCE sheet's texts.
- Interest areas that hold two words across a sentence boundary ('pouf!" ...he') go to the earlier
  sentence. `sentence_imputed` marks the tokens without an exact match.

## Steps

1. **Sentence segmentation.** Done in `semfields.text.tokens`. Sentences come from the SENTENCE
   sheet of GECO's materials file, aligned word by word with the token stream. The per-word
   `SENTENCE_ID` column is not used (see decisions below).
   Note: 111 English sentences continue onto the next screen, so sentences, not trials, are the unit.
2. **Surprisal.** Done in `semfields.text.surprisal`: GPT-2 small over the text with GECO's word
   boundaries, for every token including function words; the table is filtered afterwards.
3. **Frequency.** Done in `semfields.text.frequency`: SUBTLEX-UK lookup, Zipf scale.
   Steps 1-3 are run by `scripts/03_token_predictors.py`, which writes
   `data/interim/geco/tokens_en.parquet` (one row per word token).
4. **Assembly.** Done in `semfields.analysis.table`, run by `scripts/04_build_analysis_table.py`:
   the token table joined with the participants' reading measures on `word_id`, filtered to
   content words with a SWOW node (cue or response).
5. **Validation.** Coverage counts per step; check that surprisal, frequency and length relate to
   ffd in the expected directions.

Dutch: SWOW-NL is available (raw responses; strengths computed in `semfields.network.swow`).
Dutch lemmas: candidates from nl_core_news_sm + nl_core_news_lg + weak-past-tense rules
("mompelde" -> "mompelen"), accepted only if they are SWOW cues. Pronominal adverbs ("er",
"ervan", "waarop"), clitics ("'t") and English contractions ("isn't") are not content words.
Adverbs are no longer content words (decided 2026-11-16, see the regression decisions).

## Network analysis tooling

Use `networkx` for stages 1 and 2, following the course workbook and the self-study notebook.
Timings were measured on SWOW-EN R123, before R1 was chosen; the R1 graph is smaller. R123: 133,763 nodes and 1.39M edges in total; 12,217 nodes and 1.07M edges
between cues only.

- Fine as they are: degree and strength distributions, connected components, assortativity (5 s),
  Louvain on the cue graph (36 s).
- Use a node sample: clustering, shortest paths. A single-source BFS on the cue graph takes ~50 ms,
  so exact all-pairs paths are possible on the cue graph but not routinely on the full graph.
- Avoid: `nx.sigma`, `nx.omega`, `nx.average_node_connectivity`, exact betweenness. They are built
  for small graphs. Compute small-worldness by hand from C and L against degree-preserving rewirings.
- Community detection: **Louvain** (`louvain_communities`) is the method for stage 2. It runs on the
  undirected and the directed cue graph in under a minute. Default resolution gives 15 communities
  (Q = 0.39), resolution 3 gives 81 (Q = 0.36), so resolution has to be tuned.
- Proposed 2026-12-10: Leiden in `igraph` for the final partitions (same objective as Louvain,
  connected communities, under a second per run); see "Stage 2: partition variants" below.
  `networkx` stays for the descriptive metrics of stage 1.
- Rejected: `greedy_modularity_communities` did not finish on the cue graph within 25 minutes.
  Label propagation (`asyn_lpa_communities`, `fast_label_propagation_communities`) puts all 12,217
  cues into one community on the full graph; it only splits the graph after thinning to
  associations given by at least 6 people (1,039 communities, Q = 0.45).

## Results of `03_token_predictors.py` 

- 56,413 tokens in 5,298 sentences; 73 tokens without an exact sentence match.
- Every token has a surprisal value. Mean `surprisal_context`: 7.6 bits for content words,
  4.3 bits for the others. Correlation with Zipf frequency: -0.58 (context), -0.72 (sentence).
- Per-token means of the monolingual readers: surprisal and gaze duration r = 0.31, Zipf and gaze
  duration r = -0.34, Zipf and skipping r = 0.61. First fixation duration relates more weakly
  (0.14 and -0.12), as usual.
- 1,778 tokens (3.2%) are missing from SUBTLEX-UK: 736 proper nouns ("Inglethorp"), 434
  contractions ("don't", "I'm"; SUBTLEX-UK does not list them) and 213 hyphenated compounds.
  Of the 22,141 content-word tokens that are in SWOW (cue or response), 87 are missing.
- Known limitation: contractions get the lowest Zipf value although they are frequent. They are not
  content words, so this only matters if the previous word's frequency is used as a predictor.
- The highest surprisals are interest areas that hold several words ("parlourmaid...Dorcas,") and
  rare names ("Heavywether"). Their value is the sum over all words in the interest area.

## Results of `04_build_analysis_table.py` 

- 513,381 rows: 22,141 content-word tokens (3,839 distinct SWOW nodes) x the readers who read them.
  Monolinguals: 14 readers, 303,936 rows. Bilinguals reading English (L2): 19 readers, 209,445 rows
  (each read about half of the novel in English).
- `ffd` is null when the word was skipped in first pass: 38% of monolingual rows, 31% of L2 rows.
  `ffd_outlier` flags 2-3% of the remaining first fixations (< 80 ms or > 1000 ms).
- `swow_node` is the matched cue, or for `swow_role = response_only` the matching response.
- Rows are sorted by reader and `text_index`. For the stay/switch variable, take the previous content
  word from the text order (token table), not from the previous fixated row.

## Decisions: regression model (agreed 2026-11-16)

- **Outcomes:** log first fixation duration first (rows fixated in first pass, `ffd_outlier` excluded).
  Gaze duration and skipping follow as secondary outcomes.
- **Readers:** monolinguals only.
- **Switch variable:** defined within the sentence only. `switch = 1` if the previous content word of
  the same sentence that has a community is in a different community, 0 if it is in the same one.
  The first such content word of a sentence has no value and is left out of the model.
- **Controls:** surprisal (`surprisal_context`), Zipf frequency, word length, the word's degree in
  SWOW, and the direct association strength between the previous content word and the current one.
- **Unit of analysis:** one row per token, not per participant x token. Each participant's log
  first fixation durations are centred on that participant's own mean, then averaged over the
  readers who fixated the token. This is possible because every predictor describes the token and
  none varies between readers.
- **Model (changed 2026-12-01):** linear mixed model on the token means with a random intercept per
  word (`swow_node`), **unweighted**: `statsmodels`' `MixedLM` does not accept observation weights.
  Every token counts equally; the minimum of 3 fixating readers is the protection against noisy
  means. Continuous predictors standardised.
  Skipping: the share of readers who skipped the token, as a binomial model.
- **Tooling:** Python with `statsmodels`
- **Limitation:** the result generalises across words, not across readers, and cannot show whether
  the switch effect differs between readers.
- **Future work (out of scope):** a trial-level model with one row per participant x token and
  participant terms, to test variation between readers; the L2 readers; Dutch.
- **Hypothesis 2:** fit the baseline model without `switch` once, then compare the switch-minus-stay
  difference in its residuals between the real partition and random partitions with the same
  community sizes (permutation test).
- **Content words:** nouns, verbs and adjectives. Adverbs are not content words. Proper nouns stay
  out and are passed over when looking for the previous content word.
- **Repetitions:** kept, with a flag for pairs where the previous content word is the same word.
- **No spillover controls:** the previous word's frequency, length and surprisal are not in the model.
- **Minimum number of readers:** a token enters the model if at least 3 readers fixated it.
- **Interest areas with several words** ("again...after", 'pouf!" ...he') are excluded.
- **SWOW responses: R1** (first responses only, decided 2026-11-17) for everything: the network,
  the communities, the direct association strength, and matching GECO words to SWOW. Set in
  `src/semfields/config.py` (`SWOW_RESPONSES`); switching to R123 means changing that line and
  rerunning the scripts from 02 on.
- **Direct association strength:** previous word (cue) -> current word (response), R1. 0 if the
  previous word never elicited the current one.
- **Degree:** the word's in-degree in the R1 network, i.e. the number of cues that elicited it.
  In-degree, because words that are only SWOW responses have no outgoing edges.
- **Communities until stage 2 delivers:** a provisional partition (Louvain on the undirected R1 cue
  graph, resolution 1, seed 0), built by `scripts/05_switch_variable.py --provisional` into
  `data/interim/communities/partition_en.parquet` and marked PROVISIONAL in its `source` column.
  The analysis only reads that file, so stage 2's partition replaces it without code changes.
- **Missing rows:** about 2% of the expected monolingual rows are absent from GECO's reading data.
  This is stated in the report and not investigated further.
- What is still undecided is listed under "Open questions" at the end of this document.

## Results after dropping adverbs (2026-11-17, English, still with R123)

The numbers in the two results sections above were computed with adverbs as content words. Now:

- 19,191 content-word tokens; 91.0% are SWOW cues and 5.9% are responses only.
- Analysis table: 430,887 rows, 18,587 tokens, 3,511 distinct SWOW nodes. Monolinguals: 255,097 rows.
- 18,214 of the 18,587 tokens (98%) were fixated by at least 3 monolingual readers.
- 436 interest areas hold several words. None of them was in the table before either, because
  their forms do not match a SWOW word, so the exclusion changes nothing in practice.

## Results with R1 (2026-11-17, English, current)

- SWOW-EN R1: 12,217 cues (the same cues as R123), 64,631 distinct responses, 483,636 cue -> response
  edges, of which 387,314 link two cues. R123 had 1.39M edges, 1.07M between cues.
- Matching GECO to SWOW does not change for cues: 91.0% of content-word tokens are cues with either
  setting. Fewer words are responses only: 4.5% of tokens (R123: 5.9%), since R1 has fewer responses.
- Analysis table: 424,823 rows, 18,325 tokens, 3,370 distinct SWOW nodes (17,461 tokens are cues,
  864 responses only). Monolinguals: 251,506 rows.

## Results of `05_switch_variable.py` (2026-12-01, provisional partition)

- Provisional partition: 12,217 cues in 26 communities (largest 1,148 words, median 417). Only cues
  get a community, so the 864 response-only tokens drop out until stage 2 decides how to label them.
- 17,461 content-word tokens have a community. 4,740 of them are the first such word in their
  sentence and have no switch value; 12,721 pairs remain.
- Stay rate 9.0% (1,151 pairs), against about 6.5% for a random grouping with the same community
  sizes. Only 27 pairs are repetitions.
- Stays and direct association overlap strongly: in 26% of stays the previous word directly elicits
  the current one, against 4.6% of switches. Controlling for association strength will absorb part
  of any switch effect.
- Stay words are also less surprising (5.9 vs 7.0 bits), so surprisal must be in the model.

## Results of `06_token_outcomes.py` (2026-12-01, monolinguals, provisional partition)

Per-token outcomes (`src/semfields/analysis/outcomes.py`), written with the switch predictors to
`data/processed/model_en.parquet`:

- A reader's row is valid when the token was fixated in first pass and `ffd` is inside 80–1000 ms.
  The same valid rows are used for gaze duration (no separate gaze-duration cut-off).
- `log_ffd_c` / `log_gd_c`: log(ms) minus the reader's mean log(ms) over all their valid rows,
  averaged over the token's valid readers. Null when fewer than 3 valid readers.
- Skipping: `n_skipped` out of `n_readers` (all readers with a row, outliers included).
- 12,721 tokens with a previous content word; each has 13–14 monolingual readers (some rows are
  missing in GECO) and on average 8.3 valid readers.
- First fixation / gaze duration models: 12,424 tokens (297 with fewer than 3 valid readers are
  dropped). Skipping model: all 12,721.
- Raw comparison, before any controls: stays vs switches differ by under 1% in log first fixation
  (-0.018 vs -0.011) and gaze duration (-0.032 vs -0.025); skip rates 38.6% vs 38.0%.
- Over tokens, log gaze duration correlates with surprisal (0.25), Zipf (-0.28) and length (0.30);
  log first fixation more weakly (0.17, -0.13, 0.08). Association strength barely correlates with
  either (-0.03, -0.04).

## Results of `07_fit_models.py` (2026-12-01, monolinguals, provisional partition)

Model choices made while fitting (`src/semfields/analysis/models.py`):

- In-degree is entered as log(degree + 1), standardised: raw in-degree runs from 0 to about 1,000
  (median 62).
- `freq_missing` is not a predictor: only 5 of the 12,721 tokens are missing in SUBTLEX-UK.
- Duration models: statsmodels' default optimiser (lbfgs) stopped at a zero word variance with an
  infinite likelihood, and bfgs did not converge for gaze duration. Each model is now fitted with
  Powell and Nelder-Mead, and the script stops unless both converge to the same likelihood and
  fixed effects. The remaining "MLE may be on the boundary" warning comes from the small word
  variance (0.001); it is not zero.
- Skipping: binomial GLM on the counts (n_skipped out of n_readers) with standard errors clustered by
  SWOW word, because statsmodels has no frequentist binomial mixed model. Pearson chi² / df is about
  1.6 (overdispersion); the clustered standard errors allow for it.

Results (coefficients for continuous predictors are per standard deviation; all in
`results/tables/models_en.csv`):

| outcome | switch | 95% CI | p |
|---|---|---|---|
| log first fixation (12,424 tokens) | -0.09% | -1.0% to +0.8% | 0.85 |
| log gaze duration (12,424 tokens) | -0.38% | -1.5% to +0.7% | 0.50 |
| skipping (12,721 tokens) | odds ratio 1.004 | 0.96 to 1.05 | 0.85 |

- No switch effect on any outcome with the provisional partition. The intervals rule out effects
  larger than about 1% on first fixation and 1.5% on gaze duration.
- Repetition and association strength have no effect either (repetition rests on 27 pairs).
- The controls behave as expected: surprisal slows first fixation (+2.0% per SD) and gaze duration
  (+2.6%) and lowers skipping; frequency speeds reading (-0.9% / -1.7%) and raises skipping;
  length lengthens gaze duration (+3.9%) and strongly lowers skipping, but not first fixation.
- Higher in-degree speeds reading a little (-0.6% / -0.7%) beyond frequency.
- These are hypothesis-1 results on placeholder communities. They must be rerun on stage 2's
  partition before they are reported.

## Results of `08_model_checks.py` (2026-12-01, monolinguals, provisional partition)

- Collinearity is no problem: all variance inflation factors are below 2 (highest Zipf, 1.93).
  `surprisal_context` and `surprisal_sentence` correlate at 0.83.
- Residuals are close to normal (skew -0.15 / 0.09, excess kurtosis about 0.5) with no pattern
  against the fitted values (`results/figures/model_residuals_en.png`); only 4 and 6 tokens lie
  beyond 4 SD.
- The word intercepts are small (SD 0.007 and 0.011 against residual SD 0.14 and 0.17): once
  frequency, length and degree are in, repeated tokens of a word differ little from each other.
- The switch coefficient stays near zero in every variant (`results/tables/model_checks_switch_en.csv`):
  without association strength, with sentence-only surprisal, weighted by the number of valid
  readers, and with at least 5 valid readers. All p > 0.36; largest estimate -0.5% (gaze duration,
  weighted).

## Same-class models: `09_same_class_models.py` (decided and run 2026-12-01, provisional partition)

Decision: besides the all-classes model, fit hypothesis 1 within one word class. A noun is compared
with the previous noun in its sentence, a verb with the previous verb; words of other classes in
between are skipped (`build_switch_table(..., same_pos=True)`). Reason: pairs of the same class
stay in one community more often, and mixed pairs (noun -> verb ...) add switches that say little
about topic. Predictors are standardised within each class. Exploratory: decided after the
all-classes model showed no effect.

| | noun -> noun | verb -> verb |
|---|---|---|
| pairs (tokens) | 3,682 | 3,622 |
| stay rate (random grouping of the same sizes) | 9.5% (5.0%) | 12.0% (10.6%) |
| previous word elicits current | 8.6% | 3.1% |
| median distance to the previous word | 4 tokens | 5 tokens |
| switch, log first fixation | **+1.9%** (95% CI +0.1 to +3.7%, p = 0.036) | -0.1% (p = 0.90) |
| switch, log gaze duration | +0.1% (p = 0.93) | -0.3% (p = 0.77) |
| switch, skipping (odds ratio) | 0.94 (p = 0.24) | 1.02 (p = 0.58) |

- For verbs the communities barely beat a random grouping (12.0% vs 10.6%), so the verb test has
  little to work with; verbs gather in a few large communities.
- Nouns: a switch lengthens first fixation by about 2%, in the predicted direction. The effect is
  fragile: p = 0.036 is one of six tests (would not survive a Bonferroni correction, 0.05/6),
  it rests on 349 stays, gaze duration does not show it, and it shrinks in the checks:
  without association strength +1.6% (p = 0.056), sentence surprisal +1.9% (p = 0.035), weighted
  by readers +1.6% (p = 0.053), at least 5 valid readers +1.5% (p = 0.11), previous noun at most
  3 tokens back +1.4% (p = 0.27).
- Reading: a hint worth testing on stage 2's partition (and with the permutation test), not a result.

## Hypothesis 2: `10_permutation_test.py` (2026-12-01, provisional partition, 10,000 permutations)

Method (`src/semfields/analysis/permutation.py`): fit the controls-only least-squares model once
(repetition, surprisal, frequency, length, association strength, log in-degree); statistic = mean
residual of switches minus stays. Null: shuffle the community labels over all 12,217 partition
words (same number and sizes of communities), recompute every switch, recompute the statistic.
One-sided p (switches slower), +1 correction. Least squares instead of the mixed model keeps
10,000 refits cheap; the word intercepts are tiny (step 5), so little is lost.

| tokens | outcome | switch effect after controls | p (one-sided) |
|---|---|---|---|
| all classes | first fixation | -0.0011 | 0.58 |
| all classes | gaze duration | -0.0044 | 0.74 |
| noun -> noun | first fixation | +0.0163 | 0.050 |
| noun -> noun | gaze duration | +0.0013 | 0.45 |
| verb -> verb | first fixation | +0.0002 | 0.49 |
| verb -> verb | gaze duration | -0.0007 | 0.51 |

- The real communities group neighbouring words far more than random partitions do: stay rate 9.1%
  vs 5.1% (all classes), 9.5% vs 5.4% (nouns), 12.0% vs 5.4% (verbs); p < 0.001 in all three.
  So the partition does capture something about the text.
- But it does not predict reading times better than a random partition, except the noun first
  fixation effect at exactly the 0.05 border. The permutation test agrees with the mixed model
  (p = 0.036): a weak hint for nouns, nothing for verbs or all classes.
- Verbs' stay rate beats random partitions (12.0% vs 5.4%) much more than it beats a random grouping
  of the communities the verbs actually use (10.6%, script 09): the shuffle spreads verbs over all
  communities, while the real partition gathers them in a few. Part of what the communities capture
  is word class, not topic.
- Figure: `results/figures/permutation_en.png`.

## Variant: look back across sentences, `11_context_scope.py` (2026-12-01, provisional partition)

Decision: in a variant, the previous content word may lie anywhere earlier in the same part of the
novel (across sentence and screen boundaries; the context unit of `surprisal_context`), so the first
content word of a sentence keeps its switch value (`build_switch_table(..., scope="part")`).
`new_sentence` (previous word in an earlier sentence) is added as a control. Same models and
permutation test (10,000 random partitions) as the sentence analysis.

| tokens | pairs (sentence scope) | across a sentence | switch, first fixation | switch, gaze duration | permutation p (first fixation) |
|---|---|---|---|---|---|
| all classes | 17,457 (12,721) | 27% | -0.1% (p = 0.75) | -0.5% (p = 0.31) | 0.60 |
| noun -> noun | 7,011 (3,682) | 48% | +1.2% (95% CI -0.1 to +2.6%, p = 0.069) | -0.1% (p = 0.92) | 0.052 |
| verb -> verb | 7,662 (3,622) | 53% | -0.3% (p = 0.59) | -0.1% (p = 0.91) | 0.65 |

- 37% more pairs overall; noun and verb pairs nearly double.
- The noun first-fixation effect does not grow with the extra data: +1.2% instead of +1.9%, the
  interval now includes zero, the permutation p is 0.052. Skipping still shows nothing
  (odds ratios 0.97–1.02).
- So the extra power does not turn the noun hint into a result. One reading: a switch across a
  sentence boundary matters less (the reader expects new content at a new sentence), which dilutes
  the effect. Tested below.

## Switch x sentence boundary: `12_switch_boundary_interaction.py` (2026-12-01, provisional partition)

The models of script 11 plus the interaction `switch:new_sentence`, giving the switch effect within
a sentence and across a sentence boundary separately, and a test of their difference.

| tokens | outcome | within a sentence | across a boundary | difference p |
|---|---|---|---|---|
| all classes | first fixation | -0.2% (p = 0.73) | -0.0% (p = 0.96) | 0.89 |
| all classes | gaze duration | -0.6% (p = 0.34) | -0.4% (p = 0.69) | 0.88 |
| noun -> noun | first fixation | +1.5% (95% CI -0.2 to +3.3%, p = 0.078) | +0.8% (p = 0.39) | 0.58 |
| noun -> noun | gaze duration | -0.1% (p = 0.94) | -0.1% (p = 0.95) | 1.00 |
| verb -> verb | first fixation | -0.0% (p = 0.99) | -0.6% (p = 0.45) | 0.60 |
| verb -> verb | gaze duration | -0.2% (p = 0.86) | +0.0% (p = 0.99) | 0.89 |

- Stay rates are about the same within and across sentences (nouns 9.5% vs 8.4%, verbs 12.0% vs
  12.8%), so the communities do not track sentence-level topic shifts either.
- The noun first-fixation effect is somewhat larger within sentences (+1.5%) than across (+0.8%),
  as the dilution idea predicts, but the difference is far from significant (p = 0.58). Within
  sentences it is +1.5% here vs +1.9% in script 09: here all predictors are standardised over the
  larger token set and `new_sentence` is in the model.
- Conclusion: the dilution explanation is not supported. There is no evidence that a switch's effect
  depends on the sentence boundary, and no robust switch effect in any variant with the
  provisional partition.

## Stage 2: partition variants, `04b_build_partitions.py` (2026-12-10, R1)

Proposal, not yet agreed: it replaces the provisional partition and answers the open questions
below with data. Nothing here uses reading times, and scripts 05-12 have not been rerun on it yet.

Method (`src/semfields/communities/detect.py`): the same cue graph as the provisional partition
(R1, cues only, undirected with both directions added), but **Leiden** in `igraph` instead of
Louvain in `networkx`. Same objective (modularity with resolution γ); Leiden's communities are
always connected and a run takes under a second, so every resolution is run 30 times. The run with
the highest modularity is the partition; the other runs give each word's `stability` (share of its
community companions it keeps in another run). Infomap on the directed graph is the second method
(best of 10 runs by code length). Seeds are fixed: a rerun reproduces the files exactly.

| variant | communities | median size | Q | ARI between runs | median stability | words with stability < 0.5 |
|---|---|---|---|---|---|---|
| `leiden_g1` | 24 | 506 | 0.530 | 0.68 | 0.76 | 20% |
| `leiden_g1.5` | 43 | 252 | 0.522 | 0.67 | 0.73 | 20% |
| `leiden_g2` | 57 | 219 | 0.515 | 0.75 | 0.80 | 18% |
| `leiden_g3` | 91 | 130 | 0.504 | 0.77 | 0.83 | 12% |
| `leiden_g4` | 123 | 94 | 0.495 | 0.78 | 0.86 | 10% |
| `leiden_g6` | 176 | 63 | 0.482 | 0.82 | 0.89 | 8% |
| `infomap` | 697 | 12 | 0.433 | 0.84 | 0.93 | 8% |

All of it in `results/tables/partitions_en.csv`, figure `results/figures/partitions_en.png`; the
typical words of every community are in `results/tables/partition_fields_en.csv` (`leiden_g2`:
"food, bread, cheese, eat", "water, fish, boat, sea", "money, poor, store, bank", ...).

- **No natural resolution.** The number of communities grows steadily with γ and Q falls slowly
  (0.53 to 0.48); there is no plateau. The resolution is a choice.
- **The coarse partitions are the least reproducible.** At γ = 1 and 1.5 two runs agree with
  ARI 0.67-0.68 and a fifth of the words has no stable community; from γ = 2 on agreement is
  about 0.75 or higher.
- **The provisional partition is not one of these.** It agrees with `leiden_g1` at ARI 0.46, less
  than two Leiden runs agree with each other (0.68). Its results cannot be assumed to carry over.
- **R1 vs R123** (same settings, `results/tables/partitions_en_R123.csv`): R1 gives more modular and
  more reproducible partitions at every setting (γ = 1: Q 0.53 vs 0.44, ARI 0.68 vs 0.61; Infomap:
  ARI 0.84 vs 0.74) and more communities (24 vs 14 at γ = 1). This supports the choice of R1.
- `notebooks/community_robustness.ipynb` now uses the SWOW setting of `config.py` (it had R123
  hard-coded) and was rerun with R1; its conclusions are unchanged.

**Response-only words** (`assign_response_only`): each word that is a SWOW response only gets the
community whose cues named it most (summed association strength). Of the 52,453 such words in R1,
35,854 were named by a single cue, so their assignment rests on one response; 16,599 were named by
two or more cues (median `support` 0.51: half of their incoming strength comes from the chosen
community). The partition files hold all of them with `role = response_only`, `support` and
`n_cues`; `--use <variant> --response-only` keeps those named by at least two cues.

## WordNet check: `04c_validate_partitions.py` (2026-12-10, R1)

External check that does not involve reading times (`src/semfields/communities/validate.py`).
11,913 of the 12,217 cues (97.5%) are in WordNet: 7,401 nouns, 2,278 adjectives, 2,008 verbs,
226 adverbs (dominant word class by WordNet's sense counts). Nouns and verbs have a supersense
("noun.food", "verb.motion"; 25 and 15 categories). NMI rises with the number of communities even
for random groupings, so it is reported above the NMI of the same partition with shuffled labels.
Lift = how much more often two words of one community share the category than two random words.

| variant | communities | noun supersense: NMI above chance | lift | verb supersense: NMI above chance | lift | word class: NMI above chance | lift |
|---|---|---|---|---|---|---|---|
| `leiden_g1` | 24 | 0.186 | 2.1 | 0.150 | 1.8 | 0.042 | 1.08 |
| `leiden_g2` | 57 | 0.194 | 2.6 | 0.157 | 2.2 | 0.042 | 1.15 |
| `leiden_g4` | 123 | 0.190 | 2.8 | 0.164 | 2.7 | 0.045 | 1.18 |
| `leiden_g6` | 176 | 0.192 | 3.0 | 0.163 | 2.9 | 0.051 | 1.20 |
| `infomap` | 697 | 0.164 | 3.3 | 0.134 | 3.7 | 0.062 | 1.29 |

All variants in `results/tables/partition_wordnet_en.csv`, figure
`results/figures/partition_wordnet_en.png`.

- **The communities follow meaning.** Two nouns of one community share their WordNet supersense
  2 to 3 times as often as two random nouns, and their WordNet path similarity is higher inside a
  community (0.087-0.110) than across communities (0.079).
- **WordNet does not single out a resolution either.** Chance-corrected NMI is flat over the Leiden
  resolutions (0.19 for nouns) and somewhat lower for Infomap; the lift grows steadily with finer
  partitions. So WordNet cannot settle open question 1.
- **Word class plays a small part.** Two words of one community have the same word class in
  49-58% of pairs against 45% overall (lift 1.1-1.3). The communities are mainly topical, but not
  free of word class, which fits the verb result of script 10.

## Open questions

Communities (stage 2). The numbers in the four questions were measured on R123. The R1 numbers are
in the two sections above; a proposal for each question follows the list.

1. **Louvain resolution.** Default resolution gives 15 communities, resolution 3 gives 81. Which
   one is used for the main analysis? It should be fixed before looking at reading times (by
   stability and agreement with WordNet), or all tested resolutions are reported.
2. **Response-only words.** Words that occur in SWOW only as responses have no outgoing edges and
   are not in the cue graph. Options: run Louvain on the full graph (134k nodes), assign each such
   word to the community it receives most association strength from, or drop them (7% of
   content-word tokens).
3. **Thinning the graph.** Keeping only associations given by several people raises modularity
   (0.39 to 0.58 at a minimum of 6 people) and changes the communities. Thin or not, and at which
   threshold?
4. **Directed or undirected.** Louvain runs on both. The directed cue graph gave the same number of
   communities at default resolution (15).

Proposals (2026-12-10, to be agreed):

- *Proposal for 1:* report three partitions fixed now, before any of them is used on reading times:
  `leiden_g2` (57 fields, the coarsest reproducible one), `leiden_g4` (123) and `infomap` (697,
  other method, uses direction). Neither stability nor WordNet justifies a single one.
- *Proposal for 2:* main analysis on cues only, as so far; as a robustness check add the
  response-only words named by at least two cues.
- *Proposal for 3:* no thinning. R1 is already the sparse network (387k instead of 1.07M cue-cue
  edges) and reaches Q = 0.53 unthinned; thinning was not examined on R1.
- *Proposal for 4:* Leiden on the undirected graph, with Infomap as the variant that uses direction.
- Not yet done: rerun scripts 05-12 for each of the three partitions
  (`04b_build_partitions.py --use <variant>`), and decide on the context-window switch variable
  that `community_robustness.ipynb` suggests.

Switch variable and model (stage 3 and 4): none open at the moment.
