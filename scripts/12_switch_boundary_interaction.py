"""Does a switch count less when it crosses a sentence boundary? switch x new_sentence interaction.

Run from anywhere (after 11_context_scope.py, whose switch tables it reads):
    python scripts/12_switch_boundary_interaction.py
Same mixed models as 11_context_scope.py plus the interaction `switch:new_sentence`. Reports the
switch effect within a sentence (previous word in the same sentence), across a sentence boundary,
and the test of their difference (the interaction).
Output:
    results/tables/switch_boundary_interaction_en.csv
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from semfields.analysis import models, outcomes  # noqa: E402
from semfields.paths import INTERIM_DIR, TABLES_DIR  # noqa: E402

SWITCH_ALL = INTERIM_DIR / "geco" / "switch_part_en.parquet"
SWITCH_SAME = INTERIM_DIR / "geco" / "switch_part_same_pos_en.parquet"
OUT = TABLES_DIR / "switch_boundary_interaction_en.csv"
PREDICTORS = [*models.PREDICTORS, "new_sentence", "switch:new_sentence"]


def pct(x: float) -> float:
    return 100 * (np.exp(x) - 1)


def main() -> None:
    warnings.simplefilter("ignore")
    all_classes = outcomes.build_model_table(pl.read_parquet(SWITCH_ALL))
    same = outcomes.build_model_table(pl.read_parquet(SWITCH_SAME))
    token_sets = {
        "all classes": all_classes,
        "noun -> noun": same.filter(pl.col("pos") == "NOUN"),
        "verb -> verb": same.filter(pl.col("pos") == "VERB"),
    }
    rows = []
    for name, table in token_sets.items():
        counts = table.group_by("new_sentence").agg(n=pl.len(), stay=1 - pl.col("switch").mean()).sort("new_sentence")
        print(f"\n##### {name}: " + "; ".join(
            f"{'across' if ns else 'within'} {n:,} pairs, stay rate {stay:.3f}" for ns, n, stay in counts.iter_rows()))
        data = models.prepare(table)
        for outcome in models.DURATION_OUTCOMES:
            fit = models.fit_duration(data, outcome, PREDICTORS)
            names = list(fit.fe_params.index)
            across = np.zeros((1, len(names)))
            across[0, names.index("switch")] = across[0, names.index("switch:new_sentence")] = 1
            across_test = fit.t_test(across)
            ci_w = fit.conf_int().loc["switch"]
            ci_a = across_test.conf_int()[0]
            row = {
                "tokens": name, "outcome": outcome, "n": int(fit.nobs),
                "within_estimate": fit.params["switch"], "within_ci_low": ci_w[0], "within_ci_high": ci_w[1],
                "within_p": fit.pvalues["switch"],
                "across_estimate": float(across_test.effect[0]), "across_ci_low": ci_a[0], "across_ci_high": ci_a[1],
                "across_p": float(across_test.pvalue),
                "interaction_estimate": fit.params["switch:new_sentence"], "interaction_p": fit.pvalues["switch:new_sentence"],
            }
            rows.append(row)
            print(f"  {outcome}: within sentence {pct(row['within_estimate']):+.2f}% "
                  f"({pct(ci_w[0]):+.2f} to {pct(ci_w[1]):+.2f}, p {row['within_p']:.3f}); "
                  f"across {pct(row['across_estimate']):+.2f}% ({pct(ci_a[0]):+.2f} to {pct(ci_a[1]):+.2f}, "
                  f"p {row['across_p']:.3f}); difference p {row['interaction_p']:.3f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(OUT)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
