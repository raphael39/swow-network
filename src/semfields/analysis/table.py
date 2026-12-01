"""Analysis table: one row per participant x content-word token that is a SWOW node.

Joins the token table (`scripts/03_token_predictors.py`: sentence, surprisal, frequency,
SWOW match) with the participants' reading measures. Nothing is aggregated over word
types; rows are in reading order within each participant.
"""
from __future__ import annotations

import polars as pl

from semfields.eyetracking import geco
from semfields.network import swow
from semfields.paths import INTERIM_DIR

TOKEN_FILES = {"English": INTERIM_DIR / "geco" / "tokens_en.parquet"}
# first fixations outside this range (ms) are flagged in `ffd_outlier`, not removed
FFD_RANGE = (80, 1000)


def swow_nodes(tokens: pl.DataFrame, language: str = "English") -> pl.DataFrame:
    """Add `swow_node` (the token's node in the SWOW network) and `swow_role`.

    cue            the token matched a SWOW cue (`swow_cue`); it has outgoing edges
    response_only  it only occurs as a SWOW response; the node is the first of
                   form, lowercased form, lemma, ... that is a response
    """
    _, responses = swow.vocabulary(swow.load_strength(language))

    def response_node(form: str, lemma: str, alternatives: list[str]) -> str | None:
        for candidate in (form, form.lower(), lemma, lemma.lower(), *alternatives):
            if candidate in responses:
                return candidate
        return None

    response = [
        response_node(form, lemma, alternatives or []) if match == "response_only" else None
        for form, lemma, alternatives, match in tokens.select("form", "lemma", "lemma_candidates", "match_type").iter_rows()
    ]
    return tokens.with_columns(
        swow_node=pl.coalesce("swow_cue", pl.Series(response, dtype=pl.Utf8)),
        swow_role=pl.when(pl.col("swow_cue").is_not_null()).then(pl.lit("cue"))
        .when(pl.col("match_type") == "response_only").then(pl.lit("response_only")),
    )


def build_analysis_table(language: str = "English") -> pl.DataFrame:
    """Participant x token rows for content words with a SWOW node, with reading measures.

    Interest areas that hold several words (`multi_word`) are excluded.
    """
    tokens = swow_nodes(pl.read_parquet(TOKEN_FILES[language]), language)
    tokens = tokens.filter(pl.col("is_content_word") & pl.col("swow_node").is_not_null() & ~pl.col("multi_word")).select(
        "word_id", "sentence_id", "position_in_sentence", "text_index", "part", "trial", "sentence_imputed",
        "word", "form", "lemma", pl.col("spacy_pos").alias("pos"), "word_length", "swow_node", "swow_role",
        "surprisal_context", "surprisal_sentence", "n_subtokens", "zipf_frequency", "freq_missing",
    )
    reading = geco.load_reading_measures().filter(pl.col("language") == language).select(
        "participant_id", "reader_group", "language", "word_id", "ffd", "gd", "trt", "skip",
    )
    low, high = FFD_RANGE
    return (
        reading.join(tokens, on="word_id", how="inner")
        .with_columns(ffd_outlier=(pl.col("ffd") < low) | (pl.col("ffd") > high))
        .sort("reader_group", "participant_id", "text_index")
    )
