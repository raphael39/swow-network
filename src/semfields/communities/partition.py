"""The community partition used by the analysis: one community label per SWOW word.

The analysis reads the *active* partition from one file (`PARTITION_FILES[language]`, columns
`swow_node`, `community`, `source`), so stage 2 can replace it without touching the analysis code.

Stage 2 (`semfields.communities.detect`, run by `scripts/04b_build_partitions.py`) writes several
*variants* next to it (`partition_en_<variant>.parquet`, e.g. `leiden_g2`, `infomap`). `activate`
copies one of them to the active file; the analysis scripts from 05 on then use it.

`build_provisional_partition` writes a placeholder (Louvain on the undirected cue graph at default
resolution). It is marked as provisional in the `source` column and must not be used for the final
results.
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import polars as pl

from semfields import config
from semfields.network import swow
from semfields.paths import INTERIM_DIR

PARTITION_DIR = INTERIM_DIR / "communities"
PARTITION_FILES = {"English": PARTITION_DIR / "partition_en.parquet"}
LANGUAGE_CODES = {"English": "en", "Dutch": "nl"}


def partition_file(language: str = "English", variant: str | None = None) -> Path:
    """File of a stage-2 variant ("leiden_g2", "infomap", ...); without `variant`, the active partition."""
    code = LANGUAGE_CODES[language]
    return PARTITION_DIR / (f"partition_{code}_{variant}.parquet" if variant else f"partition_{code}.parquet")


def variants(language: str = "English") -> list[str]:
    """Names of the stage-2 variants on disk."""
    prefix = f"partition_{LANGUAGE_CODES[language]}_"
    return sorted(f.stem.removeprefix(prefix) for f in PARTITION_DIR.glob(f"{prefix}*.parquet"))


def save_partition(partition: pl.DataFrame, language: str, variant: str) -> Path:
    """Write a stage-2 variant; returns its file."""
    file = partition_file(language, variant)
    file.parent.mkdir(parents=True, exist_ok=True)
    partition.write_parquet(file)
    return file


def activate(language: str, variant: str, response_only: bool = False, min_cues: int = 1) -> pl.DataFrame:
    """Make `variant` the active partition, i.e. the one the analysis reads.

    By default only the cues are kept, as in the provisional partition. With `response_only` the
    words that are SWOW responses only are kept too, if at least `min_cues` cues named them.
    """
    partition = load_partition(language, variant)
    keep = pl.col("role") == "cue"
    if response_only:
        keep = keep | ((pl.col("role") == "response_only") & (pl.col("n_cues") >= min_cues))
        note = f"; response-only words named by >= {min_cues} cue(s) assigned"
    else:
        note = "; cues only"
    partition = partition.filter(keep).with_columns(source=pl.col("source") + pl.lit(note))
    partition.write_parquet(partition_file(language))
    return partition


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


def load_partition(language: str = "English", variant: str | None = None) -> pl.DataFrame:
    """The active partition (`swow_node`, `community`, `source`), or the stage-2 `variant`."""
    file = partition_file(language, variant)
    if not file.exists():
        raise FileNotFoundError(
            f"No partition at {file}. Build the stage-2 variants with scripts/04b_build_partitions.py and "
            "activate one with its --use option, or create a provisional partition with "
            "semfields.communities.partition.build_provisional_partition().",
        )
    return pl.read_parquet(file)
