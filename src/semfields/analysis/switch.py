"""Switch variable and network predictors, one row per content-word token.

For each content-word token with a community, look back within its sentence to the
previous content-word token that also has a community:

    switch          1 if that previous word is in a different community, 0 if in the same;
                    null for the first such word of a sentence (no previous word)
    repetition      the previous word is the same SWOW word (always a "stay")
    assoc_strength  SWOW strength previous word (cue) -> current word (response); 0 if the
                    previous word never elicited the current one
    words_back      how many tokens back the previous word is

plus `degree`: the word's in-degree in the SWOW network (number of cues that elicited it).

With `same_pos=True` the previous word is the previous content word *of the same word class*
(spaCy NOUN / VERB / ADJ) in the sentence: a noun is compared with the previous noun, words of
other classes in between are skipped.

`scope` sets how far back the previous word may be: "sentence" (default, within the sentence) or
"part" (within the same part of the novel, across sentence and screen boundaries; the same
context as `surprisal_context`). With "part" only the first content word of each part has no
previous word, and `new_sentence` flags pairs whose previous word lies in an earlier sentence.
Proper nouns, adverbs and function words are not content words and are passed over.
"""
from __future__ import annotations

import polars as pl

from semfields.analysis.table import TOKEN_FILES, swow_nodes
from semfields.communities.partition import load_partition
from semfields.network import swow


def in_degree(strength: pl.DataFrame) -> pl.DataFrame:
    """(swow_node, degree): number of distinct cues that elicited the word."""
    return strength.group_by("response").agg(degree=pl.col("cue").n_unique()).rename({"response": "swow_node"})


def build_switch_table(
    language: str = "English", partition: pl.DataFrame | None = None, same_pos: bool = False,
    scope: str = "sentence",
) -> pl.DataFrame:
    """One row per content-word token that is a SWOW node and has a community."""
    scope_column = {"sentence": "sentence_id", "part": "part"}[scope]
    window = [scope_column, "spacy_pos"] if same_pos else [scope_column]
    partition = load_partition(language) if partition is None else partition
    strength = swow.load_strength(language)
    tokens = swow_nodes(pl.read_parquet(TOKEN_FILES[language]), language)

    words = (
        tokens.filter(pl.col("is_content_word") & pl.col("swow_node").is_not_null() & ~pl.col("multi_word"))
        .join(partition.select("swow_node", "community"), on="swow_node", how="inner")
        .sort("text_index")
        .with_columns(
            prev_node=pl.col("swow_node").shift(1).over(window),
            prev_word=pl.col("word").shift(1).over(window),
            prev_community=pl.col("community").shift(1).over(window),
            words_back=(pl.col("text_index") - pl.col("text_index").shift(1)).over(window),
            prev_sentence=pl.col("sentence_id").shift(1).over(window),
        )
    )
    links = strength.select(prev_node="cue", swow_node="response", assoc_strength="strength")
    return (
        words.join(links, on=["prev_node", "swow_node"], how="left")
        .join(in_degree(strength), on="swow_node", how="left")
        .with_columns(
            switch=pl.when(pl.col("prev_community").is_not_null())
            .then((pl.col("community") != pl.col("prev_community")).cast(pl.Int8)),
            repetition=pl.when(pl.col("prev_node").is_not_null())
            .then((pl.col("swow_node") == pl.col("prev_node")).cast(pl.Int8)),
            assoc_strength=pl.when(pl.col("prev_node").is_not_null()).then(pl.col("assoc_strength").fill_null(0.0)),
            degree=pl.col("degree").fill_null(0),
            new_sentence=pl.when(pl.col("prev_node").is_not_null())
            .then((pl.col("sentence_id") != pl.col("prev_sentence")).cast(pl.Int8)),
        )
        .select(
            "word_id", "text_index", "sentence_id", "position_in_sentence", "word", "swow_node", "swow_role",
            "community", "prev_word", "prev_node", "prev_community", "words_back",
            "new_sentence", "switch", "repetition", "assoc_strength", "degree",
            pl.col("spacy_pos").alias("pos"), "word_length", "surprisal_context", "surprisal_sentence",
            "zipf_frequency", "freq_missing",
        )
        .sort("text_index")
    )
