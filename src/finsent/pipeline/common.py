"""Data and model runs shared by the stages.

Every run goes through the cache, so a later stage that asks for "Model A's final fit" or
"FinBERT on the test set" gets the train stage's result instead of recomputing it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from .. import data, experiments, text
from ..config import PipelineConfig
from ..experiments import Cache, Run, fingerprint


@dataclass
class Prep:
    cfg: PipelineConfig
    splits: dict[str, pd.DataFrame]
    tokenizer: object
    _models: dict = field(default_factory=dict)

    @property
    def vocab_size(self) -> int:
        return int(self.tokenizer.vocab_size)

    @cached_property
    def cache(self) -> Cache:
        return Cache(self.cfg.run_cache)

    def encode(self, texts) -> np.ndarray:
        return text.encode(self.tokenizer, list(texts), maxlen=self.cfg.study.maxlen)

    @cached_property
    def x(self) -> dict[str, np.ndarray]:
        return {k: self.encode(self.splits[k]["sentence"]) for k in ("tr", "val", "train", "test")}

    def y(self, split: str) -> np.ndarray:
        return self.splits[split]["label"].to_numpy()


def prepare(cfg: PipelineConfig) -> Prep:
    """The notebook's splits (subsampled for --quick) and FinBERT's tokenizer."""
    s = cfg.study
    splits = data.load_splits(cfg.paths.raw_dir, s.test_size, s.val_size, cfg.seed)
    if s.n_train is not None or s.n_test is not None:
        train = data.subsample(splits["train"], s.n_train, cfg.seed)
        test = data.subsample(splits["test"], s.n_test, cfg.seed)
        tr, val = data.split(train, s.val_size, cfg.seed)
        splits = {"all": splits["all"], "train": train, "test": test, "tr": tr, "val": val}
    return Prep(cfg, splits, text.load_tokenizer(s.tokenizer))


# ---- Model A -------------------------------------------------------------------------------


def _model_a_kw(prep: Prep, seed: int) -> dict:
    s = prep.cfg.study
    return {
        "vocab_size": prep.vocab_size,
        "maxlen": s.maxlen,
        "batch_size": s.batch_size,
        "learning_rate": s.learning_rate,
        "seed": seed,
        "cache": prep.cache,
    }


def model_a_validation(prep: Prep, epochs: int | None = None, seed: int | None = None) -> Run:
    """Step 3: train on ``tr``, monitor ``val`` every epoch, predict ``val``."""
    x, s = prep.x, prep.cfg.study
    return experiments.fit_model_a(
        x["tr"],
        prep.y("tr"),
        {"val": x["val"]},
        validation=(x["val"], prep.y("val")),
        epochs=epochs or s.epochs,
        tag="val",
        **_model_a_kw(prep, prep.cfg.seed if seed is None else seed),
    )


def model_a_final(prep: Prep, seed: int | None = None, class_weighted: bool = False) -> Run:
    """Step 4: train on the full training set, predict the test set (weights kept)."""
    x = prep.x
    return experiments.fit_model_a(
        x["train"],
        prep.y("train"),
        {"test": x["test"]},
        epochs=prep.cfg.study.epochs,
        tag="final",
        class_weighted=class_weighted,
        save_weights=True,
        **_model_a_kw(prep, prep.cfg.seed if seed is None else seed),
    )


def model_a(prep: Prep):
    """The notebook's final Model A (seed = config seed) as a live Keras model."""
    if "a" not in prep._models:
        run = model_a_final(prep)
        s = prep.cfg.study
        prep._models["a"] = experiments.load_model_a(
            prep.cache.weights_path(run.key), prep.vocab_size, s.maxlen, s.learning_rate
        )
    return prep._models["a"]


def model_a_probs(prep: Prep, texts: list[str], tag: str) -> Run:
    """Final Model A's probabilities on extra sentences (probes, filings), cached."""
    final = model_a_final(prep)

    def fn():
        t0 = time.perf_counter()
        p = model_a(prep).predict(prep.encode(texts), verbose=0)
        return {"seconds": time.perf_counter() - t0, "n": len(texts)}, {"probs": p}

    return experiments.cached(
        prep.cache, f"Model A on {tag}", fn, model="model_a", fit=final.key, tag=tag,
        texts=fingerprint(texts),
    )  # fmt: skip


# ---- FinBERT ---------------------------------------------------------------------------------


def finbert(prep: Prep):
    if "b" not in prep._models:
        from ..finbert import FinBERT

        s = prep.cfg.study
        prep._models["b"] = FinBERT.load(
            prep.tokenizer, s.finbert, batch_size=s.finbert_batch_size, maxlen=s.maxlen
        )
    return prep._models["b"]


def finbert_probs(prep: Prep, texts: list[str], tag: str) -> Run:
    """FinBERT's probabilities (dataset order) on ``texts``, timed and cached."""
    s = prep.cfg.study

    def fn():
        model = finbert(prep)
        t0 = time.perf_counter()
        p = model.probs(texts)
        meta = {"seconds": time.perf_counter() - t0, "n": len(texts), "params": model.n_params}
        return meta, {"probs": p}

    return experiments.cached(
        prep.cache, f"FinBERT on {tag}", fn, model=s.finbert, tag=tag, maxlen=s.maxlen,
        batch_size=s.finbert_batch_size, texts=fingerprint(texts),
    )  # fmt: skip
