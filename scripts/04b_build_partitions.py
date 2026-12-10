"""Stage 2: community partitions of the SWOW cue network (the semantic fields).

Run from anywhere (needs only the SWOW data):
    python scripts/04b_build_partitions.py                     build all variants
    python scripts/04b_build_partitions.py --use leiden_g2     make one variant the active partition
Options:
    --gammas 1 1.5 2 3 4 6    Leiden resolutions (default as shown)
    --runs 30                 Leiden runs per resolution (Infomap: a third of it)
    --responses R1|R123       SWOW responses; default is config.SWOW_RESPONSES. Another value only
                              writes the comparison table partitions_en_<responses>.csv.
    --use VARIANT             copy a variant to the active partition file read by scripts 05-12
    --response-only           with --use: keep the words that are SWOW responses only
    --min-cues N              with --response-only: only those named by at least N cues (default 2)

Per variant (leiden_g<gamma>, infomap) the run with the best quality is kept.
Output:
    data/interim/communities/partition_en_<variant>.parquet
        swow_node, community (0 = largest), source, role (cue / response_only),
        stability (cues), support and n_cues (response-only words)
    results/tables/partitions_en.csv          one row per variant: sizes, modularity, stability
    results/tables/partition_fields_en.csv    typical words of every community
    results/figures/partitions_en.png
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from semfields import config  # noqa: E402
from semfields.communities import detect, partition  # noqa: E402
from semfields.paths import FIGURES_DIR, TABLES_DIR  # noqa: E402

LANGUAGE = "English"
COLOR = "#2a78d6"


def variant_name(gamma: float) -> str:
    return f"leiden_g{gamma:g}"


def build(gammas: list[float], n_runs: int, responses: str) -> None:
    write = responses == config.SWOW_RESPONSES
    suffix = "en" if write else f"en_{responses}"
    start = time.time()
    directed, undirected = detect.cue_graphs(LANGUAGE, responses)
    print(f"SWOW {responses}: {directed.vcount():,} cues, {directed.ecount():,} directed edges, "
          f"{undirected.ecount():,} undirected")

    settings = [(variant_name(g), f"Leiden gamma={g:g}, best of {n_runs} runs", g) for g in gammas]
    settings.append(("infomap", f"Infomap directed, best of {max(n_runs // 3, 2)} runs", None))
    rows, fields = [], []
    for name, method, gamma in settings:
        if gamma is None:
            best, runs = detect.best_infomap(directed, max(n_runs // 3, 2))
        else:
            best, runs = detect.best_leiden(undirected, gamma, n_runs)
        stability = detect.word_stability(best, runs)
        counts = [int(m.max()) + 1 for m in runs]
        table = detect.partition_table(directed, best, stability, method, LANGUAGE, responses)
        extra = table.filter(pl.col("role") == "response_only")
        rows.append({
            "variant": name,
            "gamma": gamma,
            "runs": len(runs),
            **detect.describe(undirected, best),
            "communities (min)": min(counts),
            "communities (max)": max(counts),
            **detect.agreement(runs),
            "median stability": float(np.median(stability)),
            "stability >= 0.9": float((stability >= 0.9).mean()),
            "stability < 0.5": float((stability < 0.5).mean()),
            "response-only words": extra.height,
            "of them named by >= 2 cues": extra.filter(pl.col("n_cues") >= 2).height,
            "median support (>= 2 cues)": extra.filter(pl.col("n_cues") >= 2)["support"].median(),
        })
        fields.append(detect.typical_words(directed, best).with_columns(variant=pl.lit(name)))
        if write:
            partition.save_partition(table, LANGUAGE, name)
        print(f"  {name:13s} {rows[-1]['communities']:4d} communities, Q {rows[-1]['Q']:.3f}, "
              f"ARI between runs {rows[-1]['ARI between runs']:.2f}, median stability {rows[-1]['median stability']:.2f}"
              f"  [{time.time() - start:.0f}s]")

    summary = pl.DataFrame(rows).with_columns(responses=pl.lit(responses))
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.write_csv(TABLES_DIR / f"partitions_{suffix}.csv", float_precision=4)
    if write:
        pl.concat(fields).select("variant", "community", "words", "typical").write_csv(
            TABLES_DIR / "partition_fields_en.csv")
        figure(summary, FIGURES_DIR / "partitions_en.png", responses)
    with pl.Config(tbl_rows=20, tbl_cols=20, tbl_width_chars=200, float_precision=3):
        print(summary.select("variant", "communities", "median size", "largest", "Q", "weight inside",
                             "switch (random pair)", "ARI between runs", "median stability", "stability < 0.5"))
    if write:
        print(f"\npartitions -> {partition.PARTITION_DIR}/partition_en_<variant>.parquet")
        print("activate one with: python scripts/04b_build_partitions.py --use <variant>")
    print(f"table -> {TABLES_DIR}/partitions_{suffix}.csv")


def figure(summary: pl.DataFrame, out: Path, responses: str) -> None:
    lei = summary.filter(pl.col("gamma").is_not_null())
    info = summary.filter(pl.col("variant") == "infomap").row(0, named=True)
    panels = [
        ("communities", "communities (best run; min–max)", None),
        ("ARI between runs", "agreement between runs (ARI)", (0, 1)),
        ("median stability", "median stability of a word", (0, 1)),
        ("Q", "modularity $Q$", (0, 0.6)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, (column, label, ylim) in zip(axes, panels):
        ax.plot(lei["gamma"], lei[column], marker="o", ms=3, color=COLOR, label="Leiden")
        if column == "communities":
            ax.fill_between(lei["gamma"], lei["communities (min)"], lei["communities (max)"], color=COLOR, alpha=0.2, lw=0)
            ax.set_yscale("log")
            ax.set_yticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
            ax.minorticks_off()
        ax.axhline(info[column], color="#eb6834", ls="--", lw=1, label="Infomap")
        ax.set(xlabel="resolution $\\gamma$", ylabel=label)
        if ylim:
            ax.set_ylim(*ylim)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"SWOW-EN {responses} cue network: partitions by resolution", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def use(variant: str, response_only: bool, min_cues: int) -> None:
    available = partition.variants(LANGUAGE)
    if variant not in available:
        sys.exit(f"No variant '{variant}'. Available: {', '.join(available) or 'none (build them first)'}")
    active = partition.activate(LANGUAGE, variant, response_only, min_cues)
    roles = active.group_by("role").len().sort("role")
    print(f"active partition: {active['source'][0]}")
    print(f"{active.height:,} words in {active['community'].n_unique()} communities "
          f"({', '.join(f'{n:,} {role}' for role, n in roles.iter_rows())}) -> {partition.partition_file(LANGUAGE)}")
    print("now rerun the scripts from 05_switch_variable.py on (without --provisional)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gammas", type=float, nargs="+", default=[1, 1.5, 2, 3, 4, 6])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--responses", choices=["R1", "R123"], default=config.SWOW_RESPONSES)
    parser.add_argument("--use", metavar="VARIANT")
    parser.add_argument("--response-only", action="store_true")
    parser.add_argument("--min-cues", type=int, default=2)
    args = parser.parse_args()
    if args.use:
        use(args.use, args.response_only, args.min_cues)
    else:
        build(args.gammas, args.runs, args.responses)


if __name__ == "__main__":
    main()
