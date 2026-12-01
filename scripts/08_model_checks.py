"""Checks of the regression models from 07_fit_models.py.

Run from anywhere (after 06_token_outcomes.py):
    python scripts/08_model_checks.py
Output:
    results/tables/model_checks_vif_en.csv      variance inflation factor per predictor
    results/tables/model_checks_switch_en.csv   the switch coefficient under each model variant
    results/figures/model_residuals_en.png      residual distribution and residuals vs fitted
Variants (same predictors as the main model unless stated):
    main                 the model of 07_fit_models.py
    no_assoc             without association strength (switch not adjusted for direct links)
    sentence_surprisal   surprisal_sentence instead of surprisal_context
    weighted             durations only: least squares weighted by valid readers, SEs clustered by word
    min5_readers         durations only: tokens with at least 5 valid readers
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy import stats  # noqa: E402

from semfields.analysis import models  # noqa: E402
from semfields.paths import FIGURES_DIR, PROCESSED_DIR, TABLES_DIR  # noqa: E402

MODEL_TABLE = PROCESSED_DIR / "model_en.parquet"
VIF_OUT = TABLES_DIR / "model_checks_vif_en.csv"
SWITCH_OUT = TABLES_DIR / "model_checks_switch_en.csv"
FIGURE = FIGURES_DIR / "model_residuals_en.png"

MAIN = models.PREDICTORS
VARIANTS = {
    "main": MAIN,
    "no_assoc": [p for p in MAIN if p != "assoc_strength_z"],
    "sentence_surprisal": [p.replace("surprisal_context_z", "surprisal_sentence_z") for p in MAIN],
}
INK, MUTED, MARK = "#1f2328", "#6e7781", "#3b6ea8"


def switch_row(result, outcome: str, variant: str, n: int) -> dict:
    ci = result.conf_int().loc["switch"]
    return {"outcome": outcome, "variant": variant, "n_tokens": n, "estimate": result.params["switch"],
            "se": result.bse["switch"], "p": result.pvalues["switch"], "ci_low": ci[0], "ci_high": ci[1]}


def residual_figure(fits: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), constrained_layout=True)
    for row, (outcome, fit) in enumerate(fits.items()):
        resid, fitted = fit.resid, fit.fittedvalues
        ax = axes[row, 0]
        ax.hist(resid, bins=80, density=True, color=MARK, edgecolor="white", linewidth=0.3)
        grid = np.linspace(resid.min(), resid.max(), 200)
        ax.plot(grid, stats.norm.pdf(grid, resid.mean(), resid.std()), color=INK, linewidth=1.5, label="normal")
        ax.set_title(f"{outcome}: residuals (skew {stats.skew(resid):.2f}, "
                     f"excess kurtosis {stats.kurtosis(resid):.2f})", fontsize=9, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=8)
        ax = axes[row, 1]
        ax.hexbin(fitted, resid, gridsize=50, cmap="Blues", mincnt=1, bins="log")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_title(f"{outcome}: residuals vs fitted", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("fitted", fontsize=8, color=MUTED)
        for a in axes[row]:
            a.tick_params(labelsize=8, colors=MUTED)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)


def main() -> None:
    warnings.simplefilter("ignore")
    table = pl.read_parquet(MODEL_TABLE)
    data = models.prepare(table)

    vif = models.vif(data.dropna(subset=["log_ffd_c"]))
    print("variance inflation factors (duration models):")
    print(vif)
    print("correlation surprisal_context ~ surprisal_sentence:",
          round(float(np.corrcoef(data["surprisal_context"], data["surprisal_sentence"])[0, 1]), 3))

    rows, main_fits = [], {}
    for outcome in models.DURATION_OUTCOMES:
        n = int(data[outcome].notna().sum())
        for variant, predictors in VARIANTS.items():
            fit = models.fit_duration(data, outcome, predictors)
            rows.append(switch_row(fit, outcome, variant, n))
            if variant == "main":
                main_fits[outcome] = fit
            print(f"{outcome} {variant}: done")
        fit = models.fit_weighted(data, outcome)
        rows.append(switch_row(fit, outcome, "weighted", n))
        subset = data[data["n_valid"] >= 5]
        fit = models.fit_duration(subset, outcome)
        rows.append(switch_row(fit, outcome, "min5_readers", int(subset[outcome].notna().sum())))
        print(f"{outcome} weighted, min5_readers: done")
    for variant, predictors in VARIANTS.items():
        fit = models.fit_skipping(data, predictors)
        rows.append(switch_row(fit, "skipping", variant, len(data)))

    switch = pl.DataFrame(rows)
    VIF_OUT.parent.mkdir(parents=True, exist_ok=True)
    vif.write_csv(VIF_OUT)
    switch.write_csv(SWITCH_OUT)
    with pl.Config(tbl_rows=20, float_precision=4, tbl_width_chars=120):
        print(switch)

    for outcome, fit in main_fits.items():
        resid = fit.resid
        print(f"{outcome} residuals: sd {resid.std():.3f}, skew {stats.skew(resid):.2f}, "
              f"excess kurtosis {stats.kurtosis(resid):.2f}, |resid| > 4 sd: {(abs(resid) > 4 * resid.std()).sum()}")
        re = np.array([v.iloc[0] for v in fit.random_effects.values()])
        print(f"  word intercepts: sd {re.std():.4f} (residual sd {np.sqrt(fit.scale):.3f})")
    residual_figure(main_fits)
    print(f"-> {VIF_OUT}\n-> {SWITCH_OUT}\n-> {FIGURE}")


if __name__ == "__main__":
    main()
