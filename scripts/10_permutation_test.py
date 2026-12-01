"""Hypothesis 2: permutation test against random partitions of the same community sizes.

Run from anywhere (after 06_token_outcomes.py and 09_same_class_models.py):
    python scripts/10_permutation_test.py [n_perm]
For each token set (all classes, noun -> noun, verb -> verb) and duration outcome, compares the
switch effect after the controls with its distribution under 10,000 random partitions
(see src/semfields/analysis/permutation.py).
Output:
    results/tables/permutation_en.csv     statistic, null distribution summary, p values
    results/figures/permutation_en.png    null distributions with the real value
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from semfields.analysis import models, outcomes, permutation  # noqa: E402
from semfields.communities.partition import load_partition  # noqa: E402
from semfields.paths import FIGURES_DIR, INTERIM_DIR, TABLES_DIR  # noqa: E402

SWITCH_ALL = INTERIM_DIR / "geco" / "switch_en.parquet"
SWITCH_SAME = INTERIM_DIR / "geco" / "switch_same_pos_en.parquet"
OUT = TABLES_DIR / "permutation_en.csv"
FIGURE = FIGURES_DIR / "permutation_en.png"
OUTCOME_LABELS = {"log_ffd_c": "first fixation", "log_gd_c": "gaze duration"}
INK, MUTED, MARK = "#1f2328", "#6e7781", "#3b6ea8"


def main() -> None:
    warnings.simplefilter("ignore")
    n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    partition = load_partition("English")
    print(f"partition: {partition['source'][0]}; {n_perm:,} random partitions per test")
    all_classes = outcomes.build_model_table(pl.read_parquet(SWITCH_ALL))
    same = outcomes.build_model_table(pl.read_parquet(SWITCH_SAME))
    token_sets = {
        "all classes": all_classes,
        "noun -> noun": same.filter(pl.col("pos") == "NOUN"),
        "verb -> verb": same.filter(pl.col("pos") == "VERB"),
    }

    results, nulls = [], {}
    for name, table in token_sets.items():
        data = models.prepare(table)
        for outcome in models.DURATION_OUTCOMES:
            rows = permutation.control_residuals(data, outcome)
            res = permutation.permutation_test(rows, partition, n_perm=n_perm)
            nulls[(name, outcome)] = (res.pop("null_effect"), res["observed"])
            results.append({"tokens": name, "outcome": outcome, **res})
            print(f"{name:13s} {outcome}: effect {res['observed']:+.4f} (null {res['null_mean']:+.4f} "
                  f"± {res['null_sd']:.4f}), p one-sided {res['p_one_sided']:.4f}; "
                  f"stay rate {res['stay_rate']:.3f} vs random {res['null_stay_mean']:.3f} (p {res['p_stay']:.4f})")

    table = pl.DataFrame(results)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(OUT)

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), constrained_layout=True)
    for col, name in enumerate(token_sets):
        for row, outcome in enumerate(models.DURATION_OUTCOMES):
            null, observed = nulls[(name, outcome)]
            p = table.filter((pl.col("tokens") == name) & (pl.col("outcome") == outcome))["p_one_sided"][0]
            ax = axes[row, col]
            ax.hist(null, bins=60, color=MARK, edgecolor="white", linewidth=0.3)
            ax.axvline(observed, color=INK, linewidth=1.5)
            ax.annotate(f"real\np = {p:.3f}", (observed, ax.get_ylim()[1] * 0.92), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=INK, va="top",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
            ax.set_title(f"{name}: {OUTCOME_LABELS[outcome]}", fontsize=9, color=INK, loc="left")
            ax.tick_params(labelsize=8, colors=MUTED)
            ax.set_yticks([])
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            if row == 1:
                ax.set_xlabel("switch effect after controls (log units)", fontsize=8, color=MUTED)
    fig.suptitle(f"Switch effect: real partition vs {n_perm:,} random partitions of the same sizes",
                 fontsize=10, color=INK, x=0.01, ha="left")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    print(f"-> {OUT}\n-> {FIGURE}")


if __name__ == "__main__":
    main()
