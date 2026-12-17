"""Switch variable over a context window: is the word's field among the last k content words?

Run from anywhere (after 04_build_analysis_table.py and 04b_build_partitions.py):
    python scripts/16_context_window.py [n_perm]

Why: with one previous word, only 2-6% of the pairs are stays, so the test rests on a few hundred
tokens. A window raises the share of stays and is closer to the idea of a topic.

    stay_k = 1 if one of the previous k content words (with a community, same part of the novel,
             across sentences) is in the same community as the current word; switch = 1 - stay_k

Fixed before any reading time was used (2026-12-17): k is the smallest window for which stays reach
20% of the pairs with leiden_g2, all word classes. Stay shares for k = 1..6: 5.5, 9.5, 13.2, 16.7,
19.9, 22.7% -> k = 6. Other k are reported as a sensitivity analysis only. Exploratory: the window
variable was introduced after the single-previous-word analysis showed no effect.

Models as in 11_context_scope.py (mixed model, random intercept per word, controls incl.
`new_sentence`); `repetition` becomes "the same word occurs in the window". Noun rows: window over
the previous k nouns. Permutation test (k = 6 only): community labels shuffled over all cues.
Output:
    results/tables/context_window_en.csv
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from semfields.analysis import models, outcomes, permutation, switch  # noqa: E402
from semfields.analysis.table import TOKEN_FILES  # noqa: E402
from semfields.communities.partition import load_partition  # noqa: E402
from semfields.paths import TABLES_DIR  # noqa: E402

OUT = TABLES_DIR / "context_window_en.csv"
VARIANTS = ["leiden_g2", "leiden_g4", "infomap"]
K_MAIN, K_ALL = 6, [1, 2, 3, 4, 5, 6]
PREDICTORS = [*models.PREDICTORS, "new_sentence"]
CONTROLS = [p for p in PREDICTORS if p != "switch"]


def previous_rows(parts: np.ndarray, kmax: int) -> np.ndarray:
    """(n, kmax) row index of the 1st..kmax-th previous token in the same part; -1 if there is none."""
    n = len(parts)
    idx = np.full((n, kmax), -1)
    for j in range(1, kmax + 1):
        same = np.zeros(n, bool)
        same[j:] = parts[j:] == parts[:-j]
        idx[same, j - 1] = np.arange(n)[same] - j
    return idx


def in_window(values: np.ndarray, prev: np.ndarray, k: int) -> np.ndarray:
    """True where one of the previous k rows has the same value; `values` may be (n_perm, n)."""
    values = np.atleast_2d(values)
    p = prev[:, :k]
    window = np.where(p >= 0, values[:, np.clip(p, 0, None)], -1)
    return (window == values[:, :, None]).any(axis=2)


def main() -> None:
    warnings.simplefilter("ignore")
    n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    parts_of = pl.read_parquet(TOKEN_FILES["English"]).select("word_id", "part")
    rows = []
    for variant in VARIANTS:
        partition = load_partition("English", variant).filter(pl.col("role") == "cue")
        index = {node: i for i, node in enumerate(partition["swow_node"].to_list())}
        labels = partition["community"].to_numpy()
        for tokens, same_pos in (("all classes", False), ("noun -> noun", True)):
            sw = switch.build_switch_table("English", partition, same_pos=same_pos, scope="part")
            sw = sw.join(parts_of, on="word_id", how="left").sort("text_index")
            if same_pos:
                sw = sw.filter(pl.col("pos") == "NOUN")
            prev = previous_rows(sw["part"].to_numpy(), max(K_ALL))
            node = np.array([index[n] for n in sw["swow_node"]])
            for k in K_ALL:
                stay = in_window(labels[node], prev, k)[0]
                table = sw.with_columns(
                    switch=pl.Series((~stay).astype(np.int8)),
                    repetition=pl.Series(in_window(node, prev, k)[0].astype(np.int8)),
                    _row=pl.int_range(pl.len()),
                ).filter(pl.col("prev_node").is_not_null())
                model = outcomes.build_model_table(table, "English", "mono")
                data = models.prepare(model)
                for outcome in models.DURATION_OUTCOMES:
                    fit = models.fit_duration(data, outcome, PREDICTORS)
                    ci = fit.conf_int().loc["switch"]
                    row = {
                        "partition": variant, "tokens": tokens, "k": k, "outcome": outcome, "n": int(fit.nobs),
                        "stay_share": float(1 - model["switch"].mean()),
                        "estimate": fit.params["switch"], "se": fit.bse["switch"], "p": fit.pvalues["switch"],
                        "effect_pct": models.percent(fit.params["switch"]),
                        "effect_low": models.percent(ci[0]), "effect_high": models.percent(ci[1]),
                        "perm_p_one_sided": None, "stay_share_random": None, "main": k == K_MAIN,
                    }
                    if k == K_MAIN:
                        res = permutation.control_residuals(data, outcome, CONTROLS)
                        r = res["_row"].to_numpy()
                        resid = res["resid"].to_numpy()
                        observed = permutation.switch_effect(resid, res["switch"].to_numpy())[0]
                        rng = np.random.default_rng(0)
                        null, null_stay = [], []
                        for start in range(0, n_perm, 250):
                            shuffled = np.stack([rng.permutation(labels) for _ in range(min(250, n_perm - start))])
                            s = ~in_window(shuffled[:, node], prev, k)[:, r]
                            null.append(permutation.switch_effect(resid, s))
                            null_stay.append(1 - s.mean(axis=1))
                        null = np.concatenate(null)
                        row["perm_p_one_sided"] = float(((null >= observed).sum() + 1) / (n_perm + 1))
                        row["stay_share_random"] = float(np.concatenate(null_stay).mean())
                    rows.append(row)
                    print(f"{variant:10s} {tokens:13s} k={k} {outcome:10s} n={row['n']:6d} stays {row['stay_share']:.3f} "
                          f"{row['effect_pct']:+.2f}% ({row['effect_low']:+.2f} to {row['effect_high']:+.2f}) p={row['p']:.3f}"
                          + (f" perm={row['perm_p_one_sided']:.3f} random stays {row['stay_share_random']:.3f}  <- MAIN"
                             if k == K_MAIN else ""), flush=True)
    pl.DataFrame(rows).write_csv(OUT)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
