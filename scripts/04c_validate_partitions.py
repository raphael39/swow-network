"""Stage 2: compare the partition variants with WordNet.

Run from anywhere (after 04b_build_partitions.py; downloads WordNet, about 10 MB, on first use):
    python scripts/04c_validate_partitions.py
Output:
    results/tables/partition_wordnet_en.csv   one row per variant: agreement of the communities with
        WordNet's word classes and supersenses (see semfields.communities.validate)
    data/interim/communities/wordnet_labels_en.parquet   WordNet word class and supersense of every cue
    results/figures/partition_wordnet_en.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from semfields.communities import partition, validate  # noqa: E402
from semfields.paths import FIGURES_DIR, TABLES_DIR  # noqa: E402

LANGUAGE = "English"
COLORS = {"noun supersense": "#2a78d6", "verb supersense": "#eb6834", "word class": "#7a7a7a"}


def main() -> None:
    names = partition.variants(LANGUAGE)
    if not names:
        sys.exit("No partition variants found. Run scripts/04b_build_partitions.py first.")
    partitions = {name: partition.load_partition(LANGUAGE, name) for name in names}
    cues = next(iter(partitions.values())).filter(pl.col("role") == "cue")["swow_node"].to_list()
    labels = validate.wordnet_labels(cues)
    print(f"{labels.height:,} of {len(cues):,} cues are in WordNet: "
          + ", ".join(f"{n:,} {pos}" for pos, n in labels.group_by("wn_pos").len().sort("len", descending=True).iter_rows()))

    rows = []
    for name, table in partitions.items():
        communities = table.filter(pl.col("role") == "cue")["community"].n_unique()
        rows.append({"variant": name, "source": table["source"][0], "communities": communities,
                     **validate.validate(table, labels)})
    result = pl.DataFrame(rows).sort("communities")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    result.write_csv(TABLES_DIR / "partition_wordnet_en.csv", float_precision=4)
    labels.sort("swow_node").write_parquet(partition.PARTITION_DIR / "wordnet_labels_en.parquet")
    figure(result, FIGURES_DIR / "partition_wordnet_en.png")

    with pl.Config(tbl_rows=20, tbl_cols=20, tbl_width_chars=220, float_precision=3):
        for group in ["noun supersense", "verb supersense", "word class"]:
            print(f"\n{group}")
            print(result.select("variant", "communities",
                                *[pl.col(f"{group}: {c}").alias(c) for c in
                                  ["words", "NMI", "NMI shuffled", "NMI above chance", "same category in community", "lift"]]))
        print("\nWordNet path similarity of noun pairs")
        print(result.select("variant", "communities", pl.col("^nouns: .*$").name.map(lambda c: c.removeprefix("nouns: "))))
    print(f"\n-> {TABLES_DIR}/partition_wordnet_en.csv; {FIGURES_DIR}/partition_wordnet_en.png")


def figure(result: pl.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    x = result["communities"]
    for group, color in COLORS.items():
        axes[0].plot(x, result[f"{group}: NMI above chance"], marker="o", ms=3, color=color, label=group)
        axes[1].plot(x, result[f"{group}: lift"], marker="o", ms=3, color=color, label=group)
    axes[2].plot(x, result["nouns: path similarity inside"], marker="o", ms=3, color=COLORS["noun supersense"],
                 label="inside a community")
    axes[2].plot(x, result["nouns: path similarity across"], marker="o", ms=3, color=COLORS["word class"],
                 ls="--", label="across communities")
    axes[0].set(ylabel="NMI with WordNet, above shuffled labels")
    axes[1].set(ylabel="lift: same category inside a community")
    axes[1].axhline(1, color="black", lw=0.5)
    axes[2].set(ylabel="WordNet path similarity (noun pairs)")
    ticks = [f"{name.removeprefix('leiden_')}\n{n}" for name, n in zip(result["variant"], x)]
    for ax in axes:
        ax.set(xlabel="partition / communities (log scale)", xscale="log")
        ax.set_xticks(x.to_list(), ticks, fontsize=7)
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Agreement of the SWOW communities with WordNet", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
