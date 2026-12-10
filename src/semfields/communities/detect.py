"""Stage 2: community detection on the SWOW cue network.

Graph: the SWOW cues are the nodes; an edge cue -> response (between two cues) is weighted by the
association strength. It is built from the responses set in `config.SWOW_RESPONSES`. Leiden runs on
the undirected graph (weights of a -> b and b -> a added), Infomap on the directed one.

Leiden instead of Louvain: it maximises the same objective (modularity with resolution gamma), but
its communities are always connected and `igraph` runs it in under a second. Every setting is
therefore run many times: the run with the best quality is kept as the partition, and the agreement
of the other runs with it is reported as each word's `stability`.

Words that occur in SWOW only as responses have no outgoing edges and are not in the cue graph.
`assign_response_only` gives each of them the community whose cues named it most.
"""
from __future__ import annotations

import random
from itertools import combinations

import igraph as ig
import numpy as np
import polars as pl

from semfields import config
from semfields.network import swow


def cue_graphs(language: str = "English", responses: str | None = None) -> tuple[ig.Graph, ig.Graph]:
    """(directed, undirected) graph between the SWOW cues; node attribute `name`, edge attribute `weight`.

    Nodes and edges are added in sorted order, so that a seed gives the same partition on every machine.
    Both graphs share their node ids, so a membership array fits either of them.
    """
    strength = swow.load_strength(language, responses)
    cues = strength["cue"].unique().sort()
    edges = strength.filter(
        pl.col("response").is_in(cues.implode()) & (pl.col("cue") != pl.col("response"))
    ).sort("cue", "response")
    index = {name: i for i, name in enumerate(cues.to_list())}
    directed = ig.Graph(
        n=len(index),
        edges=[(index[a], index[b]) for a, b in edges.select("cue", "response").iter_rows()],
        directed=True,
    )
    directed.vs["name"] = cues.to_list()
    directed.es["weight"] = edges["strength"].to_list()
    return directed, directed.as_undirected(mode="collapse", combine_edges="sum")


def by_size(membership) -> np.ndarray:
    """The same partition with the communities numbered by size (0 = largest)."""
    membership = np.asarray(membership)
    sizes = np.bincount(membership)
    first = np.full(len(sizes), len(membership))
    np.minimum.at(first, membership, np.arange(len(membership)))  # tie-break: community of the earliest node
    rank = np.empty(len(sizes), dtype=np.int64)
    rank[np.lexsort((first, -sizes))] = np.arange(len(sizes))
    return rank[membership]


def leiden(undirected: ig.Graph, gamma: float = 1.0, seed: int = 0) -> np.ndarray:
    """One weighted Leiden run: modularity with resolution `gamma`."""
    random.seed(seed)  # igraph draws from Python's random module
    return by_size(undirected.community_leiden(
        objective_function="modularity", weights="weight", resolution=gamma, n_iterations=-1,
    ).membership)


def infomap(directed: ig.Graph, seed: int = 0) -> tuple[np.ndarray, float]:
    """One Infomap run on the directed, weighted graph: (membership, code length)."""
    random.seed(seed)
    clustering = directed.community_infomap(edge_weights="weight", trials=1)
    return by_size(clustering.membership), clustering.codelength


def best_leiden(undirected: ig.Graph, gamma: float, n_runs: int = 30) -> tuple[np.ndarray, list[np.ndarray]]:
    """(best, all runs) of `n_runs` Leiden runs with seeds 0..n_runs-1; best = highest modularity at `gamma`."""
    runs = [leiden(undirected, gamma, seed) for seed in range(n_runs)]
    quality = [undirected.modularity(m, weights="weight", resolution=gamma) for m in runs]
    return runs[int(np.argmax(quality))], runs


def best_infomap(directed: ig.Graph, n_runs: int = 10) -> tuple[np.ndarray, list[np.ndarray]]:
    """(best, all runs) of `n_runs` Infomap runs; best = shortest code length."""
    results = [infomap(directed, seed) for seed in range(n_runs)]
    runs = [membership for membership, _ in results]
    return runs[int(np.argmin([length for _, length in results]))], runs


def word_stability(reference: np.ndarray, runs: list[np.ndarray]) -> np.ndarray:
    """Per word: how constantly it stays together with the words of its reference community.

    For each other run, the share of the word's reference-community companions that are in the
    word's community in that run too; averaged over the runs (1 = always with the same words).
    """
    others = [m for m in runs if m is not reference]
    sizes = np.bincount(reference)
    companions = np.maximum(sizes[reference] - 1, 1)
    total = np.zeros(len(reference))
    for m in others:
        table = np.zeros((reference.max() + 1, m.max() + 1), dtype=np.int64)
        np.add.at(table, (reference, m), 1)
        total += (table[reference, m] - 1) / companions
    stability = total / max(len(others), 1)
    stability[sizes[reference] == 1] = 1.0  # a singleton has no companions to lose
    return stability


def agreement(runs: list[np.ndarray]) -> dict[str, float]:
    """Mean agreement between two runs: NMI, and ARI (corrected for chance)."""
    pairs = list(combinations(runs, 2))
    return {
        "NMI between runs": float(np.mean([ig.compare_communities(a, b, method="nmi") for a, b in pairs])),
        "ARI between runs": float(np.mean([ig.compare_communities(a, b, method="adjusted_rand") for a, b in pairs])),
    }


def describe(undirected: ig.Graph, membership: np.ndarray) -> dict[str, float]:
    """Size statistics of one partition of the cue graph."""
    sizes = np.bincount(membership)
    share = sizes / sizes.sum()
    ends, weight = np.array(undirected.get_edgelist()), np.array(undirected.es["weight"])
    inside = membership[ends[:, 0]] == membership[ends[:, 1]]
    return {
        "communities": len(sizes),
        "median size": float(np.median(sizes)),
        "largest": float(share.max()),
        "Q": undirected.modularity(membership, weights="weight"),
        "weight inside": float(weight[inside].sum() / weight.sum()),
        "switch (random pair)": float(1 - (share**2).sum()),
    }


def typical_words(directed: ig.Graph, membership: np.ndarray, k: int = 8) -> pl.DataFrame:
    """(community, words, typical): per community its size and the k words its own members name most."""
    rows = []
    for community in range(membership.max() + 1):
        sub = directed.induced_subgraph(np.flatnonzero(membership == community).tolist())
        order = np.argsort(-np.array(sub.strength(mode="in", weights="weight")), kind="stable")[:k]
        rows.append((community, sub.vcount(), ", ".join(sub.vs[int(i)]["name"] for i in order)))
    return pl.DataFrame(rows, schema={"community": pl.Int64, "words": pl.Int64, "typical": pl.Utf8}, orient="row")


def assign_response_only(cue_partition: pl.DataFrame, language: str = "English",
                         responses: str | None = None) -> pl.DataFrame:
    """Community for every SWOW word that is a response only: the one whose cues named it most.

    `cue_partition` has `swow_node` and `community` for the cues. For each response-only word the
    association strengths cue -> word are added up per community of the cue; the word gets the
    community with the largest sum (ties: the lower community number, i.e. the larger community).

    Returns swow_node, community, support (share of the word's incoming strength that comes from
    the chosen community) and n_cues (how many cues named the word). Words named by a single cue
    have support 1 by construction, so `n_cues` says how much the assignment rests on.
    """
    strength = swow.load_strength(language, responses)
    cues = cue_partition.select(cue="swow_node", community="community")
    return (
        strength.join(cues.select(response="cue"), on="response", how="anti")
        .join(cues, on="cue")
        .group_by("response", "community").agg(strength=pl.col("strength").sum(), cues=pl.len())
        .with_columns(total=pl.col("strength").sum().over("response"), n_cues=pl.col("cues").sum().over("response"))
        .sort(["response", "strength", "community"], descending=[False, True, False])
        .group_by("response", maintain_order=True).first()
        .select(swow_node="response", community="community", support=pl.col("strength") / pl.col("total"),
                n_cues=pl.col("n_cues").cast(pl.Int64))
    )


def partition_table(directed: ig.Graph, membership: np.ndarray, stability: np.ndarray, method: str,
                    language: str = "English", responses: str | None = None) -> pl.DataFrame:
    """The partition as a table: one row per SWOW word (cues, then the assigned response-only words).

    Columns: swow_node, community, source, role (cue / response_only), stability (cues),
    support and n_cues (response-only words).
    """
    responses = responses or config.SWOW_RESPONSES
    cues = pl.DataFrame({
        "swow_node": directed.vs["name"],
        "community": membership.astype(np.int64),
        "role": "cue",
        "stability": stability,
    })
    extra = assign_response_only(cues, language, responses).with_columns(role=pl.lit("response_only"))
    source = f"{method}; SWOW {responses} cue graph; igraph {ig.__version__}"
    return pl.concat([cues, extra], how="diagonal").select(
        "swow_node", "community", pl.lit(source).alias("source"), "role", "stability", "support", "n_cues",
    )
