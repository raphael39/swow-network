# Semantic fields in reading

Do readers slow down when a text moves from one semantic field (a community in the
SWOW word-association network) to another, beyond frequency, length and surprisal?

## Layout

```
swow-network/
├── config/
│   └── geco.yaml              pymovements dataset definition for GECO (not in pm's library)
├── data/                      (large files, keep out of git)
│   ├── geco/
│   │   ├── downloads/         raw GECO .xlsx (reading data, materials, subject info)
│   │   └── precomputed_reading_measures/   placed here by pymovements
│   ├── swow/   
│   │   ├── SWOW-NL/           Small World of Words, Dutch
│   │   └── SWOW-EN18/         Small World of Words, English
│   ├── frequency/             SUBTLEX-UK / SUBTLEX-NL
│   ├── interim/               cleaned caches (parquet), regenerable
│   └── processed/             analysis-ready tables
├── src/semfields/             importable project code
│   ├── paths.py               all paths in one place
│   ├── eyetracking/geco.py    stage 0: GECO loading
│   ├── network/               stage 1: build + describe SWOW graphs, null models
│   ├── communities/           stage 2: Leiden / Infomap partitions, WordNet check
│   ├── text/                  stage 3: tokenise/lemmatise GECO, map to communities, switch variable
│   └── analysis/              stage 4: mixed models, random-partition baseline
├── scripts/                   numbered, runnable pipeline steps (01_load_geco.py, ...)
├── notebooks/                 exploration and figures; import from src/semfields
├── results/{figures,tables}/
└── tests/
```

Each stage writes its output to `data/interim` or `data/processed`, and the next stage
reads it from there.

## Setup

Install the environment with [uv](https://docs.astral.sh/uv/) from the repository root:

```bash
uv sync
```

## Getting the data

`data/` is not in git, so everyone downloads the files once. About 1.7 GB is needed in total.
Keep the folder and file names below, because the code looks for them.

| dataset | how to get it | where it goes |
|---|---|---|
| GECO | automatic: `scripts/01_load_geco.py` downloads it from the [GECO page](https://expsy.ugent.be/downloads/geco/) and checks the checksums | `data/geco/downloads/` |
| SWOW-EN (SWOW-EN18) | manual: the [SWOW research page](https://smallworldofwords.org/en/project/research) | `data/swow/SWOW-EN18/` |
| SWOW-NL | manual: same page | `data/swow/SWOW-NL/` |
| SUBTLEX-UK | manual: [Nottingham search page](https://shiny.psychology.nottingham.ac.uk/lpzwjv/SUBTLEX-UK/) (links to the compressed files) | `data/frequency/` |
| SUBTLEX-NL | manual: [OSF](https://osf.io/3d8cx/wiki) (the version with Zipf values and POS) | `data/frequency/` |
| WordNet | automatic: `scripts/04c_validate_partitions.py` downloads it with NLTK (about 10 MB) | `data/wordnet/` |

**SWOW-EN.** Unpack the archive so that this file exists:
`data/swow/SWOW-EN18/strength.SWOW-EN.R1.20180827.csv`. The code uses the `strength.*` files:
R1 (first responses only) by default, R123 (all three responses) if `SWOW_RESPONSES` in
`src/semfields/config.py` is changed. Keep both files so that switching works.

**SWOW-NL.** The release is raw responses. These files are needed:
`data/swow/SWOW-NL/associationData.csv` and `users.csv`. The strength tables are computed from them
on first use.

**SUBTLEX-UK.** This file is needed: `data/frequency/SUBTLEX-UK.txt` (tab-separated, with the
`Spelling`, `FreqCount` and `LogFreq(Zipf)` columns).

Check the licence terms before sharing data. SWOW is released under CC BY-NC-ND 3.0, and its
authors ask you to report the dataset name, version and release date you used.

To cite:

- GECO: Cop, Dirix, Drieghe & Duyck (2017), *Behavior Research Methods* 49, 602–615.
- SWOW-EN: De Deyne et al. (2019), *Behavior Research Methods* 51, 987–1006.
- SWOW-NL: De Deyne, Navarro & Storms (2013), *Behavior Research Methods* 45, 480–498.
- SUBTLEX-UK: van Heuven, Mandera, Keuleers & Brysbaert (2014), *QJEP* 67, 1176–1190.
- SUBTLEX-NL: Keuleers, Brysbaert & New (2010), *Behavior Research Methods* 42, 643–650.

## Running

From the repository root:

```bash
.venv/Scripts/python.exe scripts/01_load_geco.py
```

This downloads GECO (~560 MB; files that are already there are checksum-verified and
reused), parses it with pymovements and writes
`data/interim/geco/reading_measures_materials.parquet`.

Then cross-reference GECO's words with the SWOW cues (needs spaCy models, installed via `uv sync`):

```bash
.venv/Scripts/python.exe scripts/02_geco_swow_coverage.py
```

This writes `data/processed/geco_words_swow_{en,nl}.parquet` (one row per word token:
cleaned form, spaCy lemma/POS, `is_content_word`, matched `swow_cue`, `match_type`) and
coverage tables to `results/tables/`. Content words = spaCy NOUN/VERB/ADJ (no adverbs); proper
nouns are flagged separately. SWOW-NL comes as raw responses (`data/swow/SWOW-NL/associationData.csv`);
its R1/R123 strength tables are computed on first use and cached in `data/interim/swow/`.

Which SWOW responses are used (R1 or R123) is set in one place, `src/semfields/config.py`.
After changing it, rerun the scripts from `02_geco_swow_coverage.py` on; their outputs are
overwritten, not kept per setting.

Then compute surprisal and frequency for every word token of the English text (needs
`data/frequency/SUBTLEX-UK.txt`; downloads GPT-2 small on first use):

```bash
.venv/Scripts/python.exe scripts/03_token_predictors.py
```

This writes `data/interim/geco/tokens_en.parquet`: one row per word token in reading order, with
`sentence_id`, `position_in_sentence`, `surprisal_context`, `surprisal_sentence`, `zipf_frequency`
and `freq_missing`. The decisions behind these columns are in `docs/analysis_table_plan.md`.

Finally join the tokens with the readers:

```bash
.venv/Scripts/python.exe scripts/04_build_analysis_table.py
```

This writes `data/processed/analysis_en.parquet`: one row per participant x content-word token
that is a SWOW node, with `ffd`, `gd`, `trt`, `skip`, surprisal and frequency.

### Stage 2: the communities (semantic fields)

These two steps need only the SWOW data, so they can be run before or independently of 01-04:

```bash
.venv/Scripts/python.exe scripts/04b_build_partitions.py
.venv/Scripts/python.exe scripts/04c_validate_partitions.py
```

`04b` builds the partition variants of the SWOW cue network: Leiden at several resolutions
(`leiden_g1` ... `leiden_g6`) and Infomap on the directed network (`infomap`). Each variant is the
best of several runs and is written to `data/interim/communities/partition_en_<variant>.parquet`
with one row per SWOW word: `community`, `role` (cue / response_only), `stability` (how constantly
a cue stays with the same words over the runs), and for words that are SWOW responses only the
`support` of their assignment. Summary: `results/tables/partitions_en.csv`; typical words of every
community: `results/tables/partition_fields_en.csv`. The seeds are fixed, so the same `igraph`
version gives the same partitions on every machine.

`04c` compares every variant with WordNet's word classes and supersenses
(`results/tables/partition_wordnet_en.csv`).

The analysis (scripts 05-12) reads one *active* partition. Choose it with

```bash
.venv/Scripts/python.exe scripts/04b_build_partitions.py --use leiden_g2
```

(add `--response-only` to keep the response-only words named by at least two cues), then rerun
the scripts from `05_switch_variable.py` on, without `--provisional`.

In a notebook in `notebooks/`:

```python
import sys; sys.path.insert(0, "../src")
from semfields.eyetracking import geco
rm = geco.load_reading_measures()      # cached parquet after the first run
```

## GECO reading-measure table

One row per participant × word, with all original GECO columns plus:

| column | meaning |
|---|---|
| `participant_id`, `reader_group` | `mono` (English monolinguals), `bi_L1` (bilinguals reading Dutch), `bi_L2` (bilinguals reading English) |
| `language`, `language_rank` | English/Dutch, L1/L2 |
| `word_id`, `word` | GECO word id `part-trial-word`, word as displayed (with punctuation) |
| `ffd`, `gd`, `gopast` | first fixation, gaze duration, go-past time; null if the word was skipped in first pass |
| `trt` | total reading time (null if never fixated) |
| `skip`, `n_fix`, `n_runs`, `regression_out`, `reread` | skipping and regression indicators |
| `SENTENCE_ID`, `CHRON_ID`, `PART_OF_SPEECH`, `is_content_word`, `word_length` | from the GECO materials files. Do not use `SENTENCE_ID` for sentence boundaries (shifted in places); use `sentence_id` from `tokens_en.parquet` |

Cite: Cop, Dirix, Drieghe & Duyck (2017), *Behavior Research Methods* 49, 602–615.
