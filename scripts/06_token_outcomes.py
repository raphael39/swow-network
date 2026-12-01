"""Per-token outcomes (monolinguals) joined with the switch variable: the regression input.

Run from anywhere (after 04_build_analysis_table.py and 05_switch_variable.py):
    python scripts/06_token_outcomes.py
Output:
    data/processed/model_en.parquet   one row per content-word token with a previous content word
        in its sentence: switch predictors, controls, log_ffd_c, log_gd_c (null if fewer than 3
        valid readers), n_readers, n_skipped, n_valid
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from semfields.analysis import outcomes  # noqa: E402
from semfields.paths import INTERIM_DIR, PROCESSED_DIR  # noqa: E402

SWITCH = INTERIM_DIR / "geco" / "switch_en.parquet"
OUT = PROCESSED_DIR / "model_en.parquet"


def main() -> None:
    switch = pl.read_parquet(SWITCH)
    model = outcomes.build_model_table(switch, "English", "mono")
    model.write_parquet(OUT)

    fixated = model.filter(pl.col("log_ffd_c").is_not_null())
    print(f"{model.height:,} tokens with a previous content word -> {OUT}")
    print(f"readers per token: {model['n_readers'].min()}-{model['n_readers'].max()} "
          f"(mean {model['n_readers'].mean():.2f}); valid fixations per token mean {model['n_valid'].mean():.2f}")
    print(f"ffd/gd models: {fixated.height:,} tokens with >= {outcomes.MIN_READERS} valid readers "
          f"({model.height - fixated.height:,} dropped); skipping model: {model.height:,} tokens")
    print("tokens by valid readers:", dict(model.group_by("n_valid").len().sort("n_valid").iter_rows()))
    print(fixated.group_by("switch").agg(
        n=pl.len(),
        log_ffd_c=pl.col("log_ffd_c").mean(),
        log_gd_c=pl.col("log_gd_c").mean(),
        mean_ffd=pl.col("mean_ffd").mean(),
        mean_gd=pl.col("mean_gd").mean(),
    ).sort("switch"))
    print(model.group_by("switch").agg(n=pl.len(), skip_rate=pl.col("skip_rate").mean()).sort("switch"))
    print("correlations over tokens (ffd/gd set):")
    cols = ["log_ffd_c", "log_gd_c", "surprisal_context", "zipf_frequency", "word_length", "assoc_strength", "degree"]
    print(fixated.select(cols).corr().with_columns(pl.Series("", cols)).select("", *cols))


if __name__ == "__main__":
    main()
