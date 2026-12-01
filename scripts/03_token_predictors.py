"""Surprisal and frequency for every word token of the English GECO text.

Run from anywhere (after 02_geco_swow_coverage.py; needs data/frequency/SUBTLEX-UK.txt):
    python scripts/03_token_predictors.py
Output:
    data/interim/geco/tokens_en.parquet   one row per word token in reading order, with
        sentence_id, position_in_sentence, text_index, surprisal_context, surprisal_sentence,
        n_subtokens, zipf_frequency, freq_count, freq_missing (+ the columns of the word table)
The decisions behind these columns are in docs/analysis_table_plan.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from semfields.eyetracking import geco  # noqa: E402
from semfields.paths import INTERIM_DIR  # noqa: E402
from semfields.text import frequency, surprisal, tokens as token_table  # noqa: E402

LANGUAGE = "English"
OUT = INTERIM_DIR / "geco" / "tokens_en.parquet"


def main() -> None:
    tokens = token_table.build_token_table(LANGUAGE)
    mismatches = token_table.check_sentences(tokens, LANGUAGE)
    print(f"{tokens.height:,} tokens in {tokens['sentence_id'].n_unique():,} sentences; "
          f"{tokens['sentence_imputed'].sum():,} tokens with imputed sentence; "
          f"{mismatches.height:,} sentences differ from GECO's word count")

    tokens = frequency.add_frequency(tokens)
    tokens = surprisal.add_surprisal(tokens)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tokens.write_parquet(OUT)

    # --- sanity checks -------------------------------------------------------------
    scored = tokens.filter(pl.col("surprisal_context").is_not_null())
    print(f"\ntokens without surprisal (pure punctuation): {tokens.height - scored.height}")
    print(scored.group_by("is_content_word").agg(
        n=pl.len(),
        surprisal_context=pl.col("surprisal_context").mean(),
        surprisal_sentence=pl.col("surprisal_sentence").mean(),
        zipf=pl.col("zipf_frequency").mean(),
        freq_missing=pl.col("freq_missing").mean(),
    ).sort("is_content_word"))
    print("correlations:", scored.select(
        context_vs_sentence=pl.corr("surprisal_context", "surprisal_sentence"),
        context_vs_zipf=pl.corr("surprisal_context", "zipf_frequency"),
        sentence_vs_zipf=pl.corr("surprisal_sentence", "zipf_frequency"),
    ).row(0, named=True))

    # do the predictors relate to reading times as expected? (monolinguals, mean per token)
    ffd = (geco.load_reading_measures().filter(pl.col("reader_group") == "mono")
           .group_by("word_id").agg(ffd=pl.col("ffd").mean(), gd=pl.col("gd").mean(), skip=pl.col("skip").mean()))
    joined = scored.join(ffd, on="word_id")
    print("with reading measures:", {
        f"{predictor}~{measure}": round(joined.select(pl.corr(predictor, measure)).item(), 3)
        for predictor in ("surprisal_context", "zipf_frequency", "word_length")
        for measure in ("ffd", "gd", "skip")
    })

    with pl.Config(tbl_rows=15):
        print("highest surprisal:")
        print(scored.sort("surprisal_context", descending=True)
              .select("word_id", "word", "surprisal_context", "surprisal_sentence", "zipf_frequency").head(15))
        print("most frequent content words missing from SUBTLEX-UK:")
        print(tokens.filter(pl.col("freq_missing") & (pl.col("is_content_word") | pl.col("is_proper_noun")))
              .group_by(pl.col("form").str.to_lowercase()).len().sort("len", descending=True).head(15))


if __name__ == "__main__":
    main()
