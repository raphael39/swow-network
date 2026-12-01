"""Word surprisal from GPT-2: -log2 P(word | context), in bits.

The model reads the text exactly as displayed in GECO (punctuation and capitals
included). A GECO word is usually split into several model tokens ("subsided." ->
" subs", "ided", "."); the word's surprisal is the plain sum over its tokens that contain
a letter or digit. Pure punctuation tokens are part of the context but are not
counted, so "subsided." and "subsided" are scored alike.

Two context settings:
    context   all preceding text of the same part of the novel, limited by the model's
              1024-token window (every token has at least 512 tokens of context)
    sentence  only the preceding words of the same sentence
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "gpt2"  # GPT-2 small, 124M parameters
MAX_LENGTH = 1024    # GPT-2 context window, in tokens
MIN_CONTEXT = 512    # tokens of left context guaranteed when sliding the window


def load_model(name: str = MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name)
    model.eval()
    return model, tokenizer


def _encode(words: list[str], tokenizer) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Tokenise words joined by spaces; return ids, the word index of each token, and
    whether each token counts (contains a letter or digit)."""
    text = " ".join(words)
    char_to_word = np.full(len(text), -1)
    start = 0
    for i, word in enumerate(words):
        char_to_word[start:start + len(word)] = i
        start += len(word) + 1
    encoding = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False, verbose=False)
    # GPT-2 attaches the space to the start of a token, so a token's last character is in its word
    # (rarely the space is a token of its own, e.g. before the misprint "erything"; it goes with the next word)
    token_word = np.array([char_to_word[end if text[end - 1] == " " else end - 1]
                           for _, end in encoding["offset_mapping"]])
    assert (token_word >= 0).all(), "token not inside a word"
    counts = np.array([any(c.isalnum() for c in text[s:e]) for s, e in encoding["offset_mapping"]])
    return encoding["input_ids"], token_word, counts


@torch.inference_mode()
def _token_surprisal(ids: list[int], model, bos: int) -> np.ndarray:
    """Surprisal (bits) of each token given all preceding tokens, with a sliding window."""
    ids = [bos, *ids]
    out = np.full(len(ids), np.nan)
    start = 0
    while True:
        window = torch.tensor([ids[start:start + MAX_LENGTH]])
        log_probs = torch.log_softmax(model(window).logits[0, :-1], dim=-1)
        surprisal = -log_probs.gather(1, window[0, 1:, None])[:, 0].numpy() / math.log(2)
        first = 1 if start == 0 else MIN_CONTEXT  # tokens before `first` were scored by the previous window
        out[start + first:start + window.shape[1]] = surprisal[first - 1:]
        if start + MAX_LENGTH >= len(ids):
            return out[1:]
        start += MAX_LENGTH - MIN_CONTEXT


def _word_surprisal(words: list[str], model, tokenizer) -> tuple[np.ndarray, np.ndarray]:
    """(surprisal per word, number of counted tokens per word); NaN for pure punctuation."""
    ids, token_word, counts = _encode(words, tokenizer)
    surprisal = _token_surprisal(ids, model, tokenizer.bos_token_id)
    total = np.bincount(token_word[counts], weights=surprisal[counts], minlength=len(words))
    n_tokens = np.bincount(token_word[counts], minlength=len(words))
    return np.where(n_tokens > 0, total, np.nan), n_tokens


def add_surprisal(tokens: pl.DataFrame, model=None, tokenizer=None) -> pl.DataFrame:
    """Add `surprisal_context`, `surprisal_sentence` and `n_subtokens` to a token table.

    `tokens` needs `word` (as displayed), `part` and `sentence_id`, in reading order.
    """
    if model is None:
        model, tokenizer = load_model()
    # a few GECO words carry stray spaces ("No, "); words must not start or end with whitespace
    words = [" ".join(word.split()) for word in tokens["word"].to_list()]
    columns = {name: np.full(len(words), np.nan) for name in ("surprisal_context", "surprisal_sentence")}
    n_subtokens = np.zeros(len(words), dtype=np.int64)

    index = tokens.with_row_index("_row")
    for name, unit in (("surprisal_context", "part"), ("surprisal_sentence", "sentence_id")):
        for _key, group in index.group_by(unit, maintain_order=True):
            rows = group["_row"].to_numpy()
            columns[name][rows], n = _word_surprisal([words[r] for r in rows], model, tokenizer)
            n_subtokens[rows] = n

    return tokens.with_columns(
        *(pl.Series(name, values).fill_nan(None) for name, values in columns.items()),
        n_subtokens=pl.Series(n_subtokens),
    )
