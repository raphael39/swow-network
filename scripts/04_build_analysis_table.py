"""Build the analysis table: participant x content-word token (English).

Run from anywhere (after 03_token_predictors.py):
    python scripts/04_build_analysis_table.py
Output:
    data/processed/analysis_en.parquet   one row per participant x content-word token that is a
        SWOW node (cue or response), with ffd/gd/trt/skip, surprisal and frequency
Column descriptions and decisions are in docs/analysis_table_plan.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from semfields import config  # noqa: E402
from semfields.analysis import table  # noqa: E402
from semfields.paths import PROCESSED_DIR  # noqa: E402

OUT = PROCESSED_DIR / "analysis_en.parquet"


def main() -> None:
    print(f"SWOW responses: {config.SWOW_RESPONSES} (set in src/semfields/config.py)")
    df = table.build_analysis_table("English")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUT)

    print(f"{df.height:,} rows, {df['word_id'].n_unique():,} tokens, {df['swow_node'].n_unique():,} SWOW nodes, "
          f"{df['participant_id'].n_unique()} participants -> {OUT}")
    print(df.group_by("reader_group").agg(
        participants=pl.col("participant_id").n_unique(),
        rows=pl.len(),
        tokens=pl.col("word_id").n_unique(),
        response_only=(pl.col("swow_role") == "response_only").mean(),
        skipped=pl.col("ffd").is_null().mean(),
        ffd_outlier=pl.col("ffd_outlier").mean(),
        mean_ffd=pl.col("ffd").mean(),
        freq_missing=pl.col("freq_missing").mean(),
    ).sort("reader_group"))
    print("nulls:", {c: n for c, n in zip(df.columns, df.null_count().row(0)) if n and c not in ("ffd", "gd", "trt", "ffd_outlier")})
    print(df.filter(pl.col("participant_id") == df["participant_id"][0]).head(12).select(
        "participant_id", "word_id", "sentence_id", "position_in_sentence", "word", "swow_node", "swow_role",
        "ffd", "surprisal_context", "zipf_frequency"))


if __name__ == "__main__":
    main()
