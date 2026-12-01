"""Fit the regression models (hypothesis 1: does a switch of community slow reading?).

Run from anywhere (after 06_token_outcomes.py):
    python scripts/07_fit_models.py
Output:
    results/tables/models_en.csv   fixed effects of the three models (log first fixation,
        log gaze duration, skipping); model details are printed
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from semfields.analysis import models  # noqa: E402
from semfields.paths import PROCESSED_DIR, TABLES_DIR  # noqa: E402

MODEL_TABLE = PROCESSED_DIR / "model_en.parquet"
OUT = TABLES_DIR / "models_en.csv"


def main() -> None:
    table = pl.read_parquet(MODEL_TABLE)
    data = models.prepare(table)
    print(f"model table: {table.height:,} tokens, {table['swow_node'].n_unique():,} SWOW words")
    print("predictors:", ", ".join(models.PREDICTORS))

    results = []
    for outcome in models.DURATION_OUTCOMES:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = models.fit_duration(data, outcome)
        print(f"\n=== {outcome}: linear mixed model, random intercept per SWOW word ===")
        print(fit.summary())
        print(f"converged: {fit.converged}; warnings: {[str(w.message)[:100] for w in caught] or 'none'}")
        sw = fit.params["switch"]
        print(f"switch: {sw:+.4f} log units = {models.percent(sw):+.2f}% (95% CI "
              f"{models.percent(fit.conf_int().loc['switch', 0]):+.2f}% to {models.percent(fit.conf_int().loc['switch', 1]):+.2f}%)")
        results.append(models.coefficients(fit, outcome))

    fit = models.fit_skipping(data)
    print("\n=== skipping: binomial GLM, SEs clustered by SWOW word ===")
    print(fit.summary())
    sw = fit.params["switch"]
    print(f"switch: odds ratio {pl.Series([sw]).exp()[0]:.3f}")
    results.append(models.coefficients(fit, "skipping"))

    coef = pl.concat(results)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    coef.write_csv(OUT)
    print(f"\n-> {OUT}")
    with pl.Config(tbl_rows=40, float_precision=4):
        print(coef.filter(pl.col("term") == "switch"))


if __name__ == "__main__":
    main()
