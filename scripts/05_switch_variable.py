"""Switch variable and network predictors for the English content-word tokens.

Run from anywhere (after 04_build_analysis_table.py):
    python scripts/05_switch_variable.py [--provisional]
Reads the partition from data/interim/communities/partition_en.parquet. With --provisional, a
placeholder Louvain partition is (re)built there first; replace it with stage 2's partition later.
Output:
    data/interim/geco/switch_en.parquet   one row per content-word token with a community:
        community, previous content word in the sentence, switch, repetition, assoc_strength, degree
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from semfields import config  # noqa: E402
from semfields.analysis import switch  # noqa: E402
from semfields.communities import partition  # noqa: E402
from semfields.paths import INTERIM_DIR  # noqa: E402

OUT = INTERIM_DIR / "geco" / "switch_en.parquet"


def main() -> None:
    if "--provisional" in sys.argv:
        partition.build_provisional_partition("English")
    part = partition.load_partition("English")
    print(f"SWOW responses: {config.SWOW_RESPONSES}; partition: {part['source'][0]}")
    sizes = part.group_by("community").len()["len"]
    print(f"{part.height:,} words in {sizes.len()} communities (largest {sizes.max():,}, median {sizes.median():.0f})")

    table = switch.build_switch_table("English", part)
    table.write_parquet(OUT)

    pairs = table.filter(pl.col("switch").is_not_null())
    print(f"\n{table.height:,} content-word tokens with a community -> {OUT}")
    print(f"{pairs.height:,} have a previous content word in their sentence "
          f"({table.height - pairs.height:,} are the first one)")
    print(f"switch rate {pairs['switch'].mean():.3f}; repetitions {pairs['repetition'].sum()}; "
          f"previous word directly elicits current word in {(pairs['assoc_strength'] > 0).mean():.1%} of pairs")

    # stay rate a random grouping of the same sizes would give: P(two random words share a community)
    used = table.group_by("community").len()["len"]
    random_stay = ((used / used.sum()) ** 2).sum()
    print(f"stay rate: observed {1 - pairs['switch'].mean():.3f}, random grouping of the same sizes ~{random_stay:.3f}")
    print(pairs.group_by("switch").agg(
        n=pl.len(),
        assoc_strength=pl.col("assoc_strength").mean(),
        linked=(pl.col("assoc_strength") > 0).mean(),
        surprisal=pl.col("surprisal_context").mean(),
        zipf=pl.col("zipf_frequency").mean(),
    ).sort("switch"))


if __name__ == "__main__":
    main()
