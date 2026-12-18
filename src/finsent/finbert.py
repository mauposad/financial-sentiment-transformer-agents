"""Model B: FinBERT (``yiyanghkust/finbert-tone``) as an off-the-shelf classifier."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import CLASS_NAMES
from .text import FINBERT, MAXLEN


def label_order(id2label: dict) -> list[int]:
    """Column indices that put a model's outputs in the dataset's order (neg, neu, pos).

    FinBERT's head is ordered neutral, positive, negative, so this returns ``[2, 0, 1]``:
    the notebook's hand-written ``[p[2], p[0], p[1]]``, read from the model config instead.
    """
    by_name = {str(v).lower(): int(k) for k, v in id2label.items()}
    missing = set(CLASS_NAMES) - set(by_name)
    if missing:
        raise ValueError(f"model labels {sorted(by_name)} lack {sorted(missing)}")
    return [by_name[c] for c in CLASS_NAMES]


class FinBERT:
    """Batched inference returning probabilities in the dataset's label order."""

    def __init__(self, model, tokenizer, device=None, batch_size: int = 64, maxlen: int = MAXLEN):
        import torch

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.maxlen = maxlen
        self.order = label_order(model.config.id2label)

    @classmethod
    def load(cls, tokenizer, name: str = FINBERT, **kw) -> FinBERT:
        from transformers import BertForSequenceClassification

        return cls(BertForSequenceClassification.from_pretrained(name), tokenizer, **kw)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def probs(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        texts = list(texts)
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(
                texts[i : i + self.batch_size],
                padding=True,
                truncation=True,
                max_length=self.maxlen,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**batch).logits
            out.append(torch.softmax(logits, dim=-1).cpu().numpy()[:, self.order])
        return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.float32)
