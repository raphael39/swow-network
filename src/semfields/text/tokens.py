"""Token table: every word token of the GECO novel in reading order, with its sentence.

Built on the word table from `scripts/02_geco_swow_coverage.py` (form, lemma, POS, SWOW
match). This module adds what sequence-level predictors need: the sentence each token
belongs to, its position in the sentence and its running position in the text.

Sentences come from the SENTENCE sheet of GECO's materials file (the sentence texts),
aligned word by word with the token stream. The per-word SENTENCE_ID column of the ALL
sheet is not used: ~4% of the words are missing from that sheet, and around them its
sentence ids are shifted by one word ("see." carries the id of the following sentence).
"""
from __future__ import annotations

import difflib
import re

import polars as pl

from semfields.eyetracking import geco
from semfields.paths import PROCESSED_DIR

LANG_CODES = {"English": "en", "Dutch": "nl"}
# a letter or digit, then an ellipsis or a space, then (after punctuation) another letter or digit
MULTI_WORD = r"\w(\.\.\.|…|\s)+\W*\w"


def _normalise(word: str) -> str:
    return re.sub(r"[\W_]", "", word).lower()


def load_sentences(language: str = "English") -> pl.DataFrame:
    """GECO's sentence texts: sentence_id ("part-number"), part, number, sentence."""
    file = geco.GECO_DIR / "downloads" / geco.MATERIAL_FILES[language]
    ids = pl.col("SENTENCE_ID").str.split("-")
    return (
        pl.read_excel(file, sheet_name="SENTENCE", infer_schema_length=0)
        .select(
            sentence_id="SENTENCE_ID",
            part=ids.list.get(0).cast(pl.Int64),
            number=ids.list.get(1).cast(pl.Int64),
            sentence="SENTENCE",
        )
        .sort("part", "number")
    )


def _align_sentences(words: list[str], sentences: pl.DataFrame) -> tuple[list[str], list[bool]]:
    """Sentence id for each token of one part, and whether it was matched exactly.

    Tokens that don't match a sentence word one-to-one take the sentence of the first
    sentence word in the differing stretch. These are GECO interest areas that hold two
    words across a sentence boundary ('pouf!" ...he'), which go to the earlier sentence.
    """
    sheet = [(sentence_id, _normalise(word))
             for sentence_id, text in sentences.select("sentence_id", "sentence").iter_rows()
             for word in text.split()]
    matcher = difflib.SequenceMatcher(None, [w for _, w in sheet], [_normalise(w) for w in words], autojunk=False)
    sentence_ids, exact = [""] * len(words), [False] * len(words)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        for offset, j in enumerate(range(j1, j2)):
            if tag == "equal":
                sentence_ids[j], exact[j] = sheet[i1 + offset][0], True
            else:  # replace / insert: no one-to-one counterpart in the sentence sheet
                sentence_ids[j] = sheet[min(i1, len(sheet) - 1)][0]
    return sentence_ids, exact


def build_token_table(language: str = "English") -> pl.DataFrame:
    """Word table plus `sentence_id`, `position_in_sentence`, `text_index`, `word_length`, `multi_word`.

    `sentence_imputed` marks the few tokens without an exact match in the sentence sheet.
    """
    words = pl.read_parquet(PROCESSED_DIR / f"geco_words_swow_{LANG_CODES[language]}.parquet")
    words = words.sort("part", "trial", "position")
    sentences = load_sentences(language)

    sentence_ids, exact = [], []
    for (part,), group in words.group_by("part", maintain_order=True):
        ids, matched = _align_sentences(group["word"].to_list(), sentences.filter(pl.col("part") == part))
        sentence_ids += ids
        exact += matched

    lengths = geco.load_materials(language).select(word_id="WORD_ID", word_length="WORD_LENGTH")
    return (
        words.with_columns(
            sentence_id=pl.Series(sentence_ids),
            sentence_imputed=~pl.Series(exact),
            # interest areas that hold several words ("again...after", 'pouf!" ...he')
            multi_word=pl.col("word").str.contains(MULTI_WORD),
        )
        .join(lengths, on="word_id", how="left")
        .with_row_index("text_index")
        .with_columns(
            position_in_sentence=pl.col("text_index").rank("ordinal").over("sentence_id"),
            # word_length is missing for words absent from the materials; count letters and digits
            word_length=pl.coalesce("word_length", pl.col("form").str.count_matches(r"[^\W_]")),
        )
    )


def check_sentences(tokens: pl.DataFrame, language: str = "English") -> pl.DataFrame:
    """Sentences whose token count differs from the word count of GECO's sentence text."""
    expected = load_sentences(language).select(
        "sentence_id", expected=pl.col("sentence").str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.len(),
    )
    counted = tokens.group_by("sentence_id").agg(n_words=pl.len(), n_imputed=pl.col("sentence_imputed").sum())
    return counted.join(expected, on="sentence_id", how="full", coalesce=True).filter(
        pl.col("n_words").is_null() | pl.col("expected").is_null() | (pl.col("n_words") != pl.col("expected")),
    )
