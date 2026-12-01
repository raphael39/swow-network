"""Variant: the previous content word may lie anywhere earlier in the same part of the novel.

Run from anywhere (after 06_token_outcomes.py):
    python scripts/11_context_scope.py [n_perm]
The main analysis looks back only within the sentence, so the first content word of every
sentence has no switch value. Here the look-back crosses sentence and screen boundaries within a
part (the context unit of `surprisal_context`), which keeps those tokens. `new_sentence` (the
previous word lies in an earlier sentence) is added as a control. Fits the models of
07_fit_models.py and the permutation test of 10_permutation_test.py for all classes,
noun -> noun and verb -> verb.
Output:
    data/interim/geco/switch_part_en.parquet, switch_part_same_pos_en.parquet
    results/tables/models_context_en.csv        fixed effects
    results/tables/permutation_context_en.csv   permutation test
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from semfields.analysis import models, outcomes, permutation, switch  # noqa: E402
from semfields.communities.partition import load_partition  # noqa: E402
from semfields.paths import INTERIM_DIR, TABLES_DIR  # noqa: E402

SWITCH_ALL = INTERIM_DIR / "geco" / "switch_part_en.parquet"
SWITCH_SAME = INTERIM_DIR / "geco" / "switch_part_same_pos_en.parquet"
MODELS_OUT = TABLES_DIR / "models_context_en.csv"
PERM_OUT = TABLES_DIR / "permutation_context_en.csv"
PREDICTORS = [*models.PREDICTORS, "new_sentence"]
CONTROLS = [p for p in PREDICTORS if p != "switch"]


def main() -> None:
    warnings.simplefilter("ignore")
    n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    partition = load_partition("English")
    print(f"partition: {partition['source'][0]}")
    all_switch = switch.build_switch_table("English", partition, scope="part")
    same_switch = switch.build_switch_table("English", partition, same_pos=True, scope="part")
    all_switch.write_parquet(SWITCH_ALL)
    same_switch.write_parquet(SWITCH_SAME)
    all_classes = outcomes.build_model_table(all_switch)
    same = outcomes.build_model_table(same_switch)
    token_sets = {
        "all classes": all_classes,
        "noun -> noun": same.filter(pl.col("pos") == "NOUN"),
        "verb -> verb": same.filter(pl.col("pos") == "VERB"),
    }

    coef, perm = [], []
    for name, table in token_sets.items():
        random_stay = ((table.group_by("community").len()["len"] / table.height) ** 2).sum()
        print(f"\n##### {name}: {table.height:,} pairs ({table['new_sentence'].mean():.1%} across a sentence "
              f"boundary), stay rate {1 - table['switch'].mean():.3f} (random grouping ~{random_stay:.3f}), "
              f"median words back {table['words_back'].median():.0f}")
        data = models.prepare(table)
        for outcome in models.DURATION_OUTCOMES:
            fit = models.fit_duration(data, outcome, PREDICTORS)
            coef.append(models.coefficients(fit, outcome).with_columns(tokens=pl.lit(name), n=fit.nobs))
            ci = fit.conf_int().loc["switch"]
            print(f"  {outcome}: switch {100 * (np.exp(fit.params['switch']) - 1):+.2f}% "
                  f"(95% CI {100 * (np.exp(ci[0]) - 1):+.2f}% to {100 * (np.exp(ci[1]) - 1):+.2f}%), "
                  f"p {fit.pvalues['switch']:.3f}; new_sentence {100 * (np.exp(fit.params['new_sentence']) - 1):+.2f}%")
            rows = permutation.control_residuals(data, outcome, CONTROLS)
            res = permutation.permutation_test(rows, partition, n_perm=n_perm)
            res.pop("null_effect")
            perm.append({"tokens": name, "outcome": outcome, **res})
            print(f"    permutation: p one-sided {res['p_one_sided']:.4f}; stay rate vs random partitions "
                  f"{res['stay_rate']:.3f} vs {res['null_stay_mean']:.3f}")
        fit = models.fit_skipping(data, PREDICTORS)
        coef.append(models.coefficients(fit, "skipping").with_columns(tokens=pl.lit(name), n=fit.nobs))
        print(f"  skipping: switch odds ratio {np.exp(fit.params['switch']):.3f}, p {fit.pvalues['switch']:.3f}")

    pl.concat(coef).select("tokens", "outcome", "n", pl.exclude("tokens", "outcome", "n")).write_csv(MODELS_OUT)
    pl.DataFrame(perm).write_csv(PERM_OUT)
    print(f"-> {MODELS_OUT}\n-> {PERM_OUT}")


if __name__ == "__main__":
    main()
