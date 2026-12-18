"""The on-disk cache and cached runs of every model.

Every individual fit or inference pass (one model x one seed x one data split) is cached
under ``models/cache/{full,quick}`` keyed by everything that changes its outcome, including
a fingerprint of the arrays it reads. Probabilities for each named eval set are kept, so
every metric can be recomputed without retraining, an interrupted run resumes where it
stopped, and adding an experiment only runs the new pieces.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import models

log = logging.getLogger("finsent")


def fingerprint(*arrays) -> str:
    h = hashlib.sha1()
    for a in arrays:
        if isinstance(a, list | tuple) or (isinstance(a, np.ndarray) and a.dtype == object):
            h.update(json.dumps([str(x) for x in a]).encode())
            continue
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:12]


class Cache:
    """``<key>.json`` (metadata) + ``<key>.npz`` (arrays) [+ weights]; no-op when root is None."""

    def __init__(self, root: Path | None):
        self.root = root

    @staticmethod
    def key(**parts) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    def weights_path(self, key: str) -> Path | None:
        return None if self.root is None else self.root / f"{key}.weights.h5"

    def get(self, key: str) -> tuple[dict, dict[str, np.ndarray]] | None:
        if self.root is None or not (self.root / f"{key}.json").exists():
            return None
        meta = json.loads((self.root / f"{key}.json").read_text())
        arrays = {}
        if (self.root / f"{key}.npz").exists():
            with np.load(self.root / f"{key}.npz") as f:
                arrays = {k: f[k] for k in f.files}
        return meta, arrays

    def put(self, key: str, meta: dict, arrays: dict[str, np.ndarray] | None = None) -> None:
        if self.root is None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        if arrays:
            np.savez_compressed(self.root / f"{key}.npz", **arrays)
        (self.root / f"{key}.json").write_text(json.dumps(meta))  # written last = complete


@dataclass
class Run:
    meta: dict  # seconds, history, timings ...
    preds: dict[str, np.ndarray]  # eval-set name -> probabilities, shape (n, 3)
    key: str
    cached: bool


def cached(cache: Cache, label: str, fn: Callable[[], tuple[dict, dict]], **key_parts) -> Run:
    """Run ``fn`` (returning ``meta, arrays``) once per key; later calls read the cache."""
    key = Cache.key(**key_parts)
    hit = cache.get(key)
    if hit is not None:
        log.info("   %-34s cached", label)
        return Run(hit[0], hit[1], key, cached=True)
    start = time.perf_counter()
    meta, arrays = fn()
    meta.setdefault("seconds", time.perf_counter() - start)
    cache.put(key, meta, arrays)
    log.info("   %-34s %6.1fs", label, meta["seconds"])
    return Run(meta, arrays, key, cached=False)


def balanced_weights(y: np.ndarray) -> dict[int, float]:
    """scikit-learn's "balanced" class weights: n / (k * count)."""
    counts = np.bincount(y, minlength=3)
    return {i: float(len(y) / (3 * c)) for i, c in enumerate(counts) if c}


def fit_model_a(
    x_train: np.ndarray,
    y_train: np.ndarray,
    evals: dict[str, np.ndarray],
    *,
    vocab_size: int,
    maxlen: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    cache: Cache,
    tag: str,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
    class_weighted: bool = False,
    save_weights: bool = False,
) -> Run:
    """Train Model A once and predict on every array in ``evals`` (cached).

    ``validation`` is passed to ``fit`` as in the notebook: monitored, never trained on.
    """
    key = Cache.key(
        tag=tag,
        model="model_a",
        vocab_size=vocab_size,
        maxlen=maxlen,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        class_weighted=class_weighted,
        train=fingerprint(x_train, y_train),
        validation=None if validation is None else fingerprint(*validation),
        evals={k: fingerprint(v) for k, v in sorted(evals.items())},
    )
    label = f"Model A {tag} seed {seed}" + (" (weighted)" if class_weighted else "")
    wpath = cache.weights_path(key)
    hit = cache.get(key)
    if hit is not None and (not save_weights or (wpath is not None and wpath.exists())):
        log.info("   %-34s cached", label)
        return Run(hit[0], hit[1], key, cached=True)

    models.set_seed(seed)
    model = models.build_transformer(vocab_size, maxlen=maxlen, learning_rate=learning_rate)
    start = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        validation_data=validation,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=balanced_weights(y_train) if class_weighted else None,
        verbose=0,
    )
    seconds = time.perf_counter() - start
    preds, predict_seconds = {}, {}
    for name, x in evals.items():
        t0 = time.perf_counter()
        preds[name] = model.predict(x, verbose=0)
        predict_seconds[name] = time.perf_counter() - t0
    meta = {
        "seconds": seconds,
        "epochs": epochs,
        "seed": seed,
        "params": int(model.count_params()),
        "predict_seconds": predict_seconds,
        "history": {k: [float(v) for v in vs] for k, vs in history.history.items()},
    }
    if save_weights and wpath is not None:
        wpath.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(wpath)
    cache.put(key, meta, preds)
    log.info("   %-34s %6.1fs", label, seconds)
    return Run(meta, preds, key, cached=False)


def load_model_a(weights: Path, vocab_size: int, maxlen: int, learning_rate: float = 1e-4):
    """Rebuild Model A and load the weights a cached fit saved."""
    model = models.build_transformer(vocab_size, maxlen=maxlen, learning_rate=learning_rate)
    with warnings.catch_warnings():  # optimizer slots are not restored; inference only
        warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
        model.load_weights(weights)
    return model
