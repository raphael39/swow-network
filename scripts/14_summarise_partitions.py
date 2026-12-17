"""One table of the switch effect for every partition (after 13_run_partitions.py).

Run from anywhere:
    python scripts/14_summarise_partitions.py
Output:
    results/tables/switch_by_partition_en.csv   one row per partition x scope x token set x outcome:
        switch estimate (mixed model / binomial GLM), 95% CI, p, the effect in % (odds ratio for
        skipping), the permutation p (10,000 random partitions) and the stay rates
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
BY = ROOT / "results" / "by_partition"
OUT = ROOT / "results" / "tables" / "switch_by_partition_en.csv"
CLASS = {"NOUN": "noun -> noun", "VERB": "verb -> verb"}


def main() -> None:
    variants = sys.argv[1:] or ["leiden_g2", "leiden_g4", "infomap"]
    rows = []
    for v in variants:
        d = BY / v
        main_ = pl.read_csv(d / "models_en.csv").with_columns(tokens=pl.lit("all classes"), n=pl.lit(None, dtype=pl.Int64))
        same = pl.read_csv(d / "models_same_class_en.csv").with_columns(tokens=pl.col("pos").replace_strict(CLASS)).drop("pos")
        cols = ["tokens", "outcome", "n", "term", "estimate", "se", "p", "ci_low", "ci_high"]
        sentence = pl.concat([main_.select(cols), same.select(cols)]).with_columns(scope=pl.lit("sentence"))
        part = pl.read_csv(d / "models_context_en.csv").select(cols).with_columns(scope=pl.lit("part"))
        coef = pl.concat([sentence, part]).filter(pl.col("term") == "switch").drop("term")
        perm = pl.concat([
            pl.read_csv(d / "permutation_en.csv").with_columns(scope=pl.lit("sentence")),
            pl.read_csv(d / "permutation_context_en.csv").with_columns(scope=pl.lit("part")),
        ]).select("scope", "tokens", "outcome", "n_tokens", perm_p_one_sided="p_one_sided",
                  stay_rate="stay_rate", stay_rate_random_partitions="null_stay_mean")
        rows.append(coef.join(perm, on=["scope", "tokens", "outcome"], how="left").with_columns(partition=pl.lit(v)))
    table = pl.concat(rows).with_columns(
        n=pl.coalesce("n", "n_tokens"),
        effect=pl.when(pl.col("outcome") == "skipping").then(pl.col("estimate").exp())
        .otherwise(100 * (pl.col("estimate").exp() - 1)),
        effect_low=pl.when(pl.col("outcome") == "skipping").then(pl.col("ci_low").exp())
        .otherwise(100 * (pl.col("ci_low").exp() - 1)),
        effect_high=pl.when(pl.col("outcome") == "skipping").then(pl.col("ci_high").exp())
        .otherwise(100 * (pl.col("ci_high").exp() - 1)),
        effect_unit=pl.when(pl.col("outcome") == "skipping").then(pl.lit("odds ratio")).otherwise(pl.lit("% change in ms")),
    ).select("partition", "scope", "tokens", "outcome", "n", "estimate", "se", "ci_low", "ci_high", "p",
             "effect", "effect_low", "effect_high", "effect_unit", "perm_p_one_sided", "stay_rate",
             "stay_rate_random_partitions")
    table.write_csv(OUT)
    with pl.Config(tbl_rows=80, tbl_width_chars=220, float_precision=3, tbl_cols=20):
        print(table.select("partition", "scope", "tokens", "outcome", "n", "effect", "effect_low", "effect_high", "p",
                           "perm_p_one_sided", "stay_rate", "stay_rate_random_partitions"))
    tests = table.filter(pl.col("outcome") != "skipping")
    print(f"\n{table.height} tests, {int((table['p'] < 0.05).sum())} with p < 0.05; smallest p {table['p'].min():.4f}; "
          f"Bonferroni threshold {0.05 / table.height:.5f}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
