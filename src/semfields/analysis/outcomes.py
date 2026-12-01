"""Per-token outcomes for the regression: one row per content-word token, averaged over readers.

From the analysis table (participant x token), for one reader group (monolinguals by default):

    log_ffd_c, log_gd_c   mean over readers of the participant-centred log first fixation /
                          gaze duration: log(ms) minus that reader's mean log(ms) over all their
                          valid rows. Valid = fixated in first pass and `ffd` inside `FFD_RANGE`.
                          Null when fewer than `MIN_READERS` readers have a valid row.
    n_valid               readers with a valid row (the n behind log_ffd_c / log_gd_c)
    n_readers, n_skipped  readers with a row for the token / of those, how many skipped it in
                          first pass (the binomial outcome for skipping)
    mean_ffd, mean_gd     plain means in ms over the valid rows, for description only

Centring removes differences in overall reading speed between readers, so each token's mean
does not depend on which readers happened to fixate it.
"""
from __future__ import annotations

import polars as pl

from semfields.paths import PROCESSED_DIR

ANALYSIS_FILES = {"English": PROCESSED_DIR / "analysis_en.parquet"}
MIN_READERS = 3


def participant_centred(analysis: pl.DataFrame) -> pl.DataFrame:
    """Valid rows (first-pass fixation, no ffd outlier) with participant-centred log ffd and gd."""
    valid = analysis.filter(pl.col("ffd").is_not_null() & ~pl.col("ffd_outlier"))
    return valid.with_columns(
        log_ffd_c=pl.col("ffd").log() - pl.col("ffd").log().mean().over("participant_id"),
        log_gd_c=pl.col("gd").log() - pl.col("gd").log().mean().over("participant_id"),
    )


def token_outcomes(language: str = "English", reader_group: str = "mono") -> pl.DataFrame:
    """One row per token: averaged outcomes for `reader_group` (see the module docstring)."""
    analysis = pl.read_parquet(ANALYSIS_FILES[language]).filter(pl.col("reader_group") == reader_group)
    skipping = analysis.group_by("word_id").agg(n_readers=pl.len(), n_skipped=pl.col("skip").sum().cast(pl.Int64))
    fixations = participant_centred(analysis).group_by("word_id").agg(
        n_valid=pl.len(),
        log_ffd_c=pl.col("log_ffd_c").mean(),
        log_gd_c=pl.col("log_gd_c").mean(),
        mean_ffd=pl.col("ffd").mean(),
        mean_gd=pl.col("gd").mean(),
    )
    enough = pl.col("n_valid") >= MIN_READERS
    return (
        skipping.join(fixations, on="word_id", how="left")
        .with_columns(
            n_valid=pl.col("n_valid").fill_null(0).cast(pl.Int64),
            **{c: pl.when(enough).then(pl.col(c)) for c in ("log_ffd_c", "log_gd_c", "mean_ffd", "mean_gd")},
        )
        .with_columns(skip_rate=pl.col("n_skipped") / pl.col("n_readers"))
    )


def build_model_table(switch: pl.DataFrame, language: str = "English", reader_group: str = "mono") -> pl.DataFrame:
    """Switch table joined with the token outcomes; tokens without a previous content word are dropped."""
    return (
        switch.filter(pl.col("switch").is_not_null())
        .join(token_outcomes(language, reader_group), on="word_id", how="inner")
        .sort("text_index")
    )
