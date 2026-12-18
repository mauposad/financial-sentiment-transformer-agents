"""Scores computed from saved probabilities, so every number is reproducible from the cache."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from . import CLASS_NAMES

#: the notebook's confidence-check groups: below 0.6, 0.6 to 0.8, 0.8 and up
CONFIDENCE_BINS = (0.0, 0.6, 0.8, 1.0001)
CONFIDENCE_LABELS = ("below 0.6", "0.6 to 0.8", "0.8 and up")


def accuracy(y, pred) -> float:
    return float(accuracy_score(y, pred))


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0))


def classification(y: np.ndarray, probs_or_pred: np.ndarray) -> dict:
    """Accuracy, macro F1, per-class precision / recall / F1 / support and the confusion matrix."""
    y = np.asarray(y)
    p = np.asarray(probs_or_pred)
    pred = p.argmax(axis=1) if p.ndim == 2 else p
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": accuracy(y, pred),
        "macro_f1": macro_f1(y, pred),
        "per_class": {
            c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                "support": int(sup[i])}
            for i, c in enumerate(CLASS_NAMES)
        },
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }  # fmt: skip


def confidence_table(probs: np.ndarray, y: np.ndarray) -> list[dict]:
    """The notebook's confidence check: sentences and accuracy per confidence group."""
    conf = probs.max(axis=1)
    right = probs.argmax(axis=1) == np.asarray(y)
    group = pd.cut(conf, bins=list(CONFIDENCE_BINS), right=False, labels=list(CONFIDENCE_LABELS))
    t = pd.DataFrame({"g": group, "right": right}).groupby("g", observed=False)["right"]
    out = []
    for label, s in t:
        out.append(
            {"group": str(label), "n": int(len(s)), "accuracy": float(s.mean()) if len(s) else None}
        )
    return out


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error: confidence vs accuracy over equal-width bins (ext.)."""
    conf = probs.max(axis=1)
    right = (probs.argmax(axis=1) == np.asarray(y)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(right[m].mean() - conf[m].mean())
    return float(total)


def reliability(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Per-bin mean confidence, accuracy and count (for a reliability diagram)."""
    conf = probs.max(axis=1)
    right = probs.argmax(axis=1) == np.asarray(y)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    return [
        {"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int((idx == b).sum()),
         "confidence": float(conf[idx == b].mean()) if (idx == b).any() else None,
         "accuracy": float(right[idx == b].mean()) if (idx == b).any() else None}
        for b in range(n_bins)
    ]  # fmt: skip


def by_group(y: np.ndarray, pred: np.ndarray, groups: np.ndarray) -> dict:
    """Accuracy and macro F1 within each group (e.g. annotator-agreement level)."""
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    out = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        out[str(g)] = {"n": int(m.sum()), "accuracy": accuracy(y[m], pred[m]),
                       "macro_f1": macro_f1(y[m], pred[m])}  # fmt: skip
    return out


def summarize(values: list[float | None]) -> dict:
    """Mean and sample standard deviation (ddof=1) of seed scores; None values are skipped."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(arr):
        return {"values": [], "mean": None, "std": None, "min": None, "max": None}
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"values": arr.tolist(), "mean": float(arr.mean()), "std": std,
            "min": float(arr.min()), "max": float(arr.max())}  # fmt: skip


def paired_bootstrap(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = accuracy,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """metric(a) - metric(b) on the same sentences, with a 95% percentile bootstrap interval
    and the share of resamples in which a wins."""
    y, a, b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        diffs[i] = metric(y[ix], a[ix]) - metric(y[ix], b[ix])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(metric(y, a) - metric(y, b)), "lo": float(lo), "hi": float(hi),
            "p_a_better": float((diffs > 0).mean()), "n": int(len(y))}  # fmt: skip


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% Wilson interval for a proportion k / n (repeated agent runs)."""
    if n == 0:
        return None, None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))
