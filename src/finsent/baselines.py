"""Non-neural reference points: the notebook's majority-class guess and (ext.) TF-IDF + logistic
regression, a conventionally sized bag-of-words model next to the 2M-parameter Transformer."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline


def majority_probs(y_train: np.ndarray, n: int) -> np.ndarray:
    """One-hot "probabilities" for always guessing the training set's most common class."""
    out = np.zeros((n, 3), dtype=np.float32)
    out[:, np.bincount(y_train, minlength=3).argmax()] = 1.0
    return out


def tfidf_logreg(class_weight: str | None = None, seed: int = 0) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=10.0, max_iter=2000, class_weight=class_weight, random_state=seed),
    )
