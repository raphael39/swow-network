"""Word frequency from SUBTLEX-UK (van Heuven, Mandera, Keuleers & Brysbaert, 2014).

Frequencies are given on the Zipf scale: log10(frequency per million words) + 3, with
Laplace smoothing, so a word that never occurs in the corpus still gets a value
(about 0.70) instead of minus infinity. Typical values run from 1 (very rare) to 7 ("the").
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from semfields.paths import FREQUENCY_DIR

SUBTLEX_UK_FILE = FREQUENCY_DIR / "SUBTLEX-UK.txt"
# Corpus size in millions of tokens and of types (van Heuven et al., 2014, eq. for the Zipf scale)
SUBTLEX_UK_TOKENS_M = 201.336
SUBTLEX_UK_TYPES_M = 0.159942


def zipf(count: pl.Expr) -> pl.Expr:
    """Zipf value of a SUBTLEX-UK count: log10((count + 1) / (tokens + types in millions)) + 3."""
    return ((count + 1) / (SUBTLEX_UK_TOKENS_M + SUBTLEX_UK_TYPES_M)).log10() + 3


def load_subtlex_uk(file: Path = SUBTLEX_UK_FILE) -> pl.DataFrame:
    """SUBTLEX-UK as (spelling, freq_count, zipf_frequency); spellings are lowercase."""
    if not file.exists():
        raise FileNotFoundError(f"SUBTLEX-UK not found at {file}; see 'Getting the data' in the README.")
    raw = pl.read_csv(file, separator="\t", quote_char=None, infer_schema_length=0)
    return (
        raw.select(
            spelling=pl.col("Spelling").str.to_lowercase(),
            freq_count=pl.col("FreqCount").cast(pl.Int64, strict=False),
        )
        .drop_nulls()
        .group_by("spelling").agg(pl.col("freq_count").sum())  # "I" is the only non-lowercase entry
        .with_columns(zipf_frequency=zipf(pl.col("freq_count")))
    )


def add_frequency(tokens: pl.DataFrame, subtlex: pl.DataFrame | None = None) -> pl.DataFrame:
    """Add `zipf_frequency`, `freq_count` and `freq_missing` to a token table.

    Lookup is on the lowercased word form as displayed (not the lemma): "ran" gets the
    frequency of "ran". Forms that SUBTLEX-UK does not list (rare names, hyphenated
    compounds such as "despatch-case", contractions) get a count of 0, i.e. the lowest
    Zipf value, and `freq_missing = True`. There is no back-off to the parts of a compound.
    """
    subtlex = load_subtlex_uk() if subtlex is None else subtlex
    return (
        tokens.with_columns(_key=pl.col("form").str.to_lowercase())
        .join(subtlex, left_on="_key", right_on="spelling", how="left")
        .with_columns(
            freq_missing=pl.col("freq_count").is_null() & (pl.col("form") != ""),
            freq_count=pl.when(pl.col("form") != "").then(pl.col("freq_count").fill_null(0)),
        )
        .with_columns(zipf_frequency=zipf(pl.col("freq_count")))
        .drop("_key")
    )
