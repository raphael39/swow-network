"""Hypothesis 1 within one word class: noun -> noun and verb -> verb switches.

Run from anywhere (after 05_switch_variable.py and 06_token_outcomes.py):
    python scripts/09_same_class_models.py
A noun is compared with the previous noun in its sentence (other word classes in between are
skipped), a verb with the previous verb. The models are those of 07_fit_models.py, fitted
separately on the nouns and on the verbs; predictors are standardised within each subset.
Output:
    data/interim/geco/switch_same_pos_en.parquet   switch table with same-class previous words
    results/tables/models_same_class_en.csv         fixed effects per word class and outcome
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from semfields.analysis import models, outcomes, switch  # noqa: E402
from semfields.paths import INTERIM_DIR, TABLES_DIR  # noqa: E402

SWITCH_OUT = INTERIM_DIR / "geco" / "switch_same_pos_en.parquet"
OUT = TABLES_DIR / "models_same_class_en.csv"
CLASSES = ["NOUN", "VERB"]


def main() -> None:
    warnings.simplefilter("ignore")
    same = switch.build_switch_table("English", same_pos=True)
    same.write_parquet(SWITCH_OUT)
    table = outcomes.build_model_table(same, "English", "mono")

    results = []
    for pos in CLASSES:
        sub = table.filter(pl.col("pos") == pos)
        random_stay = ((sub.group_by("community").len()["len"] / sub.height) ** 2).sum()
        print(f"\n##### {pos} -> {pos}: {sub.height:,} pairs, {sub['swow_node'].n_unique():,} words; "
              f"stay rate {1 - sub['switch'].mean():.3f} (random grouping ~{random_stay:.3f}); "
              f"previous elicits current {(sub['assoc_strength'] > 0).mean():.1%}; "
              f"repetitions {sub['repetition'].sum()}; median words back {sub['words_back'].median():.0f}")
        data = models.prepare(sub)
        for outcome in models.DURATION_OUTCOMES:
            fit = models.fit_duration(data, outcome)
            results.append(models.coefficients(fit, outcome).with_columns(pos=pl.lit(pos), n=fit.nobs))
        fit = models.fit_skipping(data)
        results.append(models.coefficients(fit, "skipping").with_columns(pos=pl.lit(pos), n=fit.nobs))

    coef = pl.concat(results).select("pos", "outcome", "n", pl.exclude("pos", "outcome", "n"))
    coef.write_csv(OUT)
    show = coef.filter(pl.col("term").is_in(["switch", "assoc_strength_z", "surprisal_context_z"])).with_columns(
        effect=pl.when(pl.col("outcome") == "skipping")
        .then(pl.col("estimate").exp())                     # odds ratio
        .otherwise(100 * (pl.col("estimate").exp() - 1)),   # % change in ms
    )
    with pl.Config(tbl_rows=30, float_precision=4, tbl_width_chars=140):
        print(show.select("pos", "outcome", "n", "term", "estimate", "se", "p", "ci_low", "ci_high", "effect"))
    sw = coef.filter(pl.col("term") == "switch")
    for pos, outcome, lo, hi in sw.select("pos", "outcome", "ci_low", "ci_high").iter_rows():
        if outcome != "skipping":
            print(f"{pos} {outcome}: switch 95% CI {100 * (np.exp(lo) - 1):+.2f}% to {100 * (np.exp(hi) - 1):+.2f}%")
    print(f"-> {SWITCH_OUT}\n-> {OUT}")


if __name__ == "__main__":
    main()
