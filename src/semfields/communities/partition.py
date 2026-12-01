"""The community partition used by the analysis: one community label per SWOW word.

The analysis reads the partition from one file (`PARTITION_FILE`, columns `swow_node`,
`community`, `source`), so stage 2 can replace it without touching the analysis code.

Until stage 2 delivers its partition, `build_provisional_partition` writes a placeholder:
Louvain on the undirected cue graph at default resolution. It is marked as provisional
in the `source` column and must not be used for the final results.
"""
from __future__ import annotations

import networkx as nx
import polars as pl

from semfields import config
from semfields.network import swow
from semfields.paths import INTERIM_DIR

PARTITION_DIR = INTERIM_DIR / "communities"
PARTITION_FILES = {"English": PARTITION_DIR / "partition_en.parquet"}


def cue_graph(strength: pl.DataFrame) -> nx.Graph:
    """Undirected graph between SWOW cues; an edge's weight is the summed strength of both directions."""
    # sorted: Louvain's result depends on the order nodes and edges are added, even with a fixed seed
    cues = strength["cue"].unique().sort()
    edges = (
        strength.filter(pl.col("response").is_in(cues.implode()) & (pl.col("cue") != pl.col("response")))
        .select(a=pl.min_horizontal("cue", "response"), b=pl.max_horizontal("cue", "response"), w="strength")
        .group_by("a", "b").agg(pl.col("w").sum())
        .sort("a", "b")
    )
    graph = nx.Graph()
    graph.add_nodes_from(cues.to_list())
    graph.add_weighted_edges_from(edges.rows())
    return graph


def build_provisional_partition(language: str = "English", resolution: float = 1.0, seed: int = 0) -> pl.DataFrame:
    """Placeholder partition (Louvain on the cue graph) written to `PARTITION_FILES[language]`.

    Only cues get a community: words that are SWOW responses only are not in the cue graph.
    """
    graph = cue_graph(swow.load_strength(language))
    communities = nx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)
    source = f"PROVISIONAL louvain {config.SWOW_RESPONSES} cue graph resolution={resolution} seed={seed}"
    partition = pl.DataFrame(
        [(node, i) for i, members in enumerate(sorted(communities, key=len, reverse=True)) for node in members],
        schema={"swow_node": pl.Utf8, "community": pl.Int64},
        orient="row",
    ).with_columns(source=pl.lit(source))
    PARTITION_FILES[language].parent.mkdir(parents=True, exist_ok=True)
    partition.write_parquet(PARTITION_FILES[language])
    return partition


def load_partition(language: str = "English") -> pl.DataFrame:
    """The current partition (`swow_node`, `community`, `source`)."""
    file = PARTITION_FILES[language]
    if not file.exists():
        raise FileNotFoundError(
            f"No partition at {file}. Put stage 2's partition there, or create a provisional one with "
            "semfields.communities.partition.build_provisional_partition().",
        )
    return pl.read_parquet(file)
