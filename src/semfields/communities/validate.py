"""Stage 2: external check of the partitions against WordNet.

The communities come from word associations only. WordNet is an independent, hand-built
classification of word meanings, so agreement with it is evidence that a partition groups words by
meaning, and it gives a criterion for choosing a resolution that does not look at reading times.

Per SWOW word (looked up as given, WordNet folds case):

    wn_pos         its dominant word class in WordNet (noun / verb / adj / adv): the class whose
                   senses are most frequent in WordNet's sense-tagged corpus; without counts, the
                   class of the first sense
    wn_supersense  the lexicographer category ("noun.food", "verb.motion", ...) of the most frequent
                   sense in that class. Nouns have 25 informative categories, verbs 15; adjectives
                   and adverbs have none ("adj.all"), so they are left out of the supersense comparison.

Per partition:

    NMI, and NMI of the same partition with shuffled labels (NMI grows with the number of
    communities even for random groupings, so only the difference to the shuffle counts);
    lift = P(two words of one community share the category) / P(two words share the category);
    WordNet path similarity of noun pairs inside a community vs pairs from two communities.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import polars as pl

from semfields.paths import WORDNET_DIR

POS_NAMES = {"n": "noun", "v": "verb", "a": "adj", "s": "adj", "r": "adv"}
UNINFORMATIVE = {"noun.Tops", "adj.all", "adj.pert", "adj.ppl", "adv.all"}


def wordnet():
    """NLTK's WordNet reader; the corpus is downloaded to `data/wordnet/` on first use (about 10 MB)."""
    import nltk

    if str(WORDNET_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(WORDNET_DIR))
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        WORDNET_DIR.mkdir(parents=True, exist_ok=True)
        nltk.download("wordnet", download_dir=str(WORDNET_DIR), quiet=True)
    from nltk.corpus import wordnet as wn

    return wn


def wordnet_labels(words: list[str]) -> pl.DataFrame:
    """(swow_node, wn_pos, wn_supersense, wn_synset) for the words WordNet knows."""
    wn = wordnet()
    rows = []
    for word in words:
        key = word.replace(" ", "_")
        synsets = wn.synsets(key)
        if not synsets:
            continue
        counts = Counter()
        for synset in synsets:
            pos = POS_NAMES[synset.pos()]
            counts[pos] += sum(lemma.count() for lemma in synset.lemmas() if lemma.name().lower() == key.lower())
        first = POS_NAMES[synsets[0].pos()]
        pos = max(counts, key=lambda p: (counts[p], p == first))  # most frequent class; ties: the first sense's
        synset = next(s for s in synsets if POS_NAMES[s.pos()] == pos)
        rows.append((word, pos, synset.lexname(), synset.name()))
    return pl.DataFrame(rows, schema=["swow_node", "wn_pos", "wn_supersense", "wn_synset"], orient="row")


def _codes(values) -> np.ndarray:
    return np.unique(np.asarray(values), return_inverse=True)[1]


def _table(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    return table


def nmi(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised mutual information 2 I(a; b) / (H(a) + H(b)) of two labellings."""
    joint = _table(a, b) / len(a)
    pa, pb = joint.sum(axis=1), joint.sum(axis=0)
    nonzero = joint > 0
    mutual = (joint[nonzero] * np.log(joint[nonzero] / np.outer(pa, pb)[nonzero])).sum()
    entropy = -(pa[pa > 0] * np.log(pa[pa > 0])).sum() - (pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(2 * mutual / entropy) if entropy else 0.0


def same_category_lift(community: np.ndarray, category: np.ndarray) -> tuple[float, float, float]:
    """(P(same category | same community), P(same category), their ratio) over pairs of words."""
    table = _table(community, category)
    sizes, totals, n = table.sum(axis=1), table.sum(axis=0), len(community)
    inside = (table * (table - 1)).sum() / (sizes * (sizes - 1)).sum()
    overall = (totals * (totals - 1)).sum() / (n * (n - 1))
    return float(inside), float(overall), float(inside / overall)


def compare(community, category, n_shuffles: int = 20, seed: int = 0) -> dict[str, float]:
    """Agreement of a partition with a categorisation of the same words."""
    community, category = _codes(community), _codes(category)
    rng = np.random.default_rng(seed)
    shuffled = float(np.mean([nmi(rng.permutation(community), category) for _ in range(n_shuffles)]))
    inside, overall, lift = same_category_lift(community, category)
    observed = nmi(community, category)
    return {
        "words": len(community),
        "NMI": observed,
        "NMI shuffled": shuffled,
        "NMI above chance": observed - shuffled,
        "same category in community": inside,
        "same category overall": overall,
        "lift": lift,
    }


def path_similarity(community, synsets: list[str], n_pairs: int = 3000, seed: int = 0) -> dict[str, float]:
    """Mean WordNet path similarity of random noun pairs inside one community and across two."""
    wn = wordnet()
    community = _codes(community)
    rng = np.random.default_rng(seed)
    loaded = {}

    def similarity(i: int, j: int) -> float:
        a, b = (loaded.setdefault(k, wn.synset(synsets[k])) for k in (i, j))
        return a.path_similarity(b) or 0.0

    members = [np.flatnonzero(community == c) for c in range(community.max() + 1)]
    weights = np.array([len(m) * (len(m) - 1) for m in members], dtype=float)  # every pair equally likely
    inside = []
    for c in rng.choice(len(members), size=n_pairs, p=weights / weights.sum()):
        i, j = rng.choice(members[c], size=2, replace=False)
        inside.append(similarity(i, j))
    across = []
    while len(across) < n_pairs:
        i, j = rng.integers(len(community), size=2)
        if community[i] != community[j]:
            across.append(similarity(i, j))
    return {
        "path similarity inside": float(np.mean(inside)),
        "path similarity across": float(np.mean(across)),
        "path similarity ratio": float(np.mean(inside) / np.mean(across)),
    }


def validate(partition: pl.DataFrame, labels: pl.DataFrame) -> dict[str, float]:
    """All WordNet comparisons for one partition (its cues only)."""
    cues = partition.filter(pl.col("role") == "cue") if "role" in partition.columns else partition
    known = cues.join(labels, on="swow_node").sort("swow_node")
    informative = known.filter(~pl.col("wn_supersense").is_in(list(UNINFORMATIVE)))
    nouns = informative.filter(pl.col("wn_pos") == "noun")
    verbs = informative.filter(pl.col("wn_pos") == "verb")
    result = {"cues": cues.height, "in WordNet": known.height / cues.height}
    for name, rows, column in [("word class", known, "wn_pos"), ("noun supersense", nouns, "wn_supersense"),
                               ("verb supersense", verbs, "wn_supersense")]:
        result |= {f"{name}: {key}": value for key, value in compare(rows["community"], rows[column]).items()}
    result |= {f"nouns: {key}": value
               for key, value in path_similarity(nouns["community"], nouns["wn_synset"].to_list()).items()}
    return result
