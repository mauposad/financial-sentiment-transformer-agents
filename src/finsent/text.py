"""FinBERT's WordPiece tokenizer, shared by Model A and FinBERT ("both read the same tokens")."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

FINBERT = "yiyanghkust/finbert-tone"
MAXLEN = 64


def load_tokenizer(name_or_path: str | Path = FINBERT):
    from transformers import BertTokenizer

    return BertTokenizer.from_pretrained(str(name_or_path))


def encode(tokenizer, texts: Iterable[str], maxlen: int = MAXLEN) -> np.ndarray:
    """Token ids padded / truncated to ``maxlen``, as the notebook's ``encode``."""
    ids = tokenizer(list(texts), padding="max_length", truncation=True, max_length=maxlen)
    return np.asarray(ids["input_ids"], dtype=np.int32)


def token_lengths(tokenizer, texts: Iterable[str]) -> np.ndarray:
    """Untruncated length of each text in tokens, [CLS] and [SEP] included."""
    ids = tokenizer(list(texts), truncation=False)["input_ids"]
    return np.asarray([len(x) for x in ids])
