"""Replication on the L2 readers and total reading time as a third outcome.

Run from anywhere (after 04_build_analysis_table.py and 04b_build_partitions.py):
    python scripts/15_l2_and_total_time.py [n_perm]

Fixed before this script was first run (2026-12-17):
    CONFIRMATORY test: noun -> noun switch, log first fixation, bilinguals reading English (bi_L2),
    look-back within the part of the novel (scope "part"), in each of the three partitions
    (leiden_g2, leiden_g4, infomap). Three tests, threshold 0.05 / 3 = 0.0167, expected sign positive.
    Everything else in the output is exploratory.

Per partition (cues only) x reader group (mono, bi_L2) x token set (all classes within the sentence,
noun -> noun within the sentence, noun -> noun within the part): the mixed models of 07_fit_models.py
for log first fixation, log gaze duration and log total reading time, plus the permutation test of
10_permutation_test.py.

log_trt_c: log total reading time (trt >= 80 ms; includes rereading), centred per reader and averaged
over the token's readers; null when fewer than 3 readers fixated the token.
Output:
    results/tables/l2_total_time_en.csv
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from semfields.analysis import models, outcomes, permutation, switch  # noqa: E402
from semfields.communities.partition import load_partition  # noqa: E402
from semfields.paths import TABLES_DIR  # noqa: E402

OUT = TABLES_DIR / "l2_total_time_en.csv"
VARIANTS = ["leiden_g2", "leiden_g4", "infomap"]
GROUPS = ["mono", "bi_L2"]
OUTCOMES = ["log_ffd_c", "log_gd_c", "log_trt_c"]
MIN_TRT = 80


def total_time(reader_group: str) -> pl.DataFrame:
    """(word_id, log_trt_c, n_trt): participant-centred log total reading time per token."""
    analysis = pl.read_parquet(outcomes.ANALYSIS_FILES["English"]).filter(pl.col("reader_group") == reader_group)
    rows = analysis.filter(pl.col("trt").is_not_null() & (pl.col("trt") >= MIN_TRT)).with_columns(
        log_trt_c=pl.col("trt").log() - pl.col("trt").log().mean().over("participant_id"))
    per_token = rows.group_by("word_id").agg(n_trt=pl.len(), log_trt_c=pl.col("log_trt_c").mean())
    return per_token.with_columns(log_trt_c=pl.when(pl.col("n_trt") >= outcomes.MIN_READERS).then(pl.col("log_trt_c")))


def main() -> None:
    warnings.simplefilter("ignore")
    n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    rows = []
    for variant in VARIANTS:
        part = load_partition("English", variant).filter(pl.col("role") == "cue")
        tables = {
            ("all classes", "sentence"): switch.build_switch_table("English", part),
            ("noun -> noun", "sentence"): switch.build_switch_table("English", part, same_pos=True),
            ("noun -> noun", "part"): switch.build_switch_table("English", part, same_pos=True, scope="part"),
        }
        for group in GROUPS:
            trt = total_time(group)
            for (tokens, scope), sw in tables.items():
                table = outcomes.build_model_table(sw, "English", group).join(trt, on="word_id", how="left")
                if tokens == "noun -> noun":
                    table = table.filter(pl.col("pos") == "NOUN")
                predictors = [*models.PREDICTORS, "new_sentence"] if scope == "part" else models.PREDICTORS
                controls = [p for p in predictors if p != "switch"]
                data = models.prepare(table)
                for outcome in OUTCOMES:
                    fit = models.fit_duration(data, outcome, predictors)
                    ci = fit.conf_int().loc["switch"]
                    res = permutation.permutation_test(
                        permutation.control_residuals(data, outcome, controls), part, n_perm=n_perm)
                    rows.append({
                        "partition": variant, "reader_group": group, "tokens": tokens, "scope": scope,
                        "outcome": outcome, "n": int(fit.nobs), "readers_per_token": float(table["n_readers"].mean()),
                        "estimate": fit.params["switch"], "se": fit.bse["switch"], "p": fit.pvalues["switch"],
                        "effect_pct": models.percent(fit.params["switch"]),
                        "effect_low": models.percent(ci[0]), "effect_high": models.percent(ci[1]),
                        "perm_p_one_sided": res["p_one_sided"], "stay_rate": res["stay_rate"],
                        "confirmatory": group == "bi_L2" and tokens == "noun -> noun" and scope == "part"
                        and outcome == "log_ffd_c",
                    })
                    r = rows[-1]
                    print(f"{variant:10s} {group:6s} {tokens:13s} {scope:8s} {outcome:10s} n={r['n']:6d} "
                          f"{r['effect_pct']:+.2f}% ({r['effect_low']:+.2f} to {r['effect_high']:+.2f}) p={r['p']:.3f} "
                          f"perm={r['perm_p_one_sided']:.3f}{'  <- CONFIRMATORY' if r['confirmatory'] else ''}", flush=True)
    pl.DataFrame(rows).write_csv(OUT)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
