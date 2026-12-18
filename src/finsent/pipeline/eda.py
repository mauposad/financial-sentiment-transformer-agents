"""Stage ``eda``: the data the models see, into ``reports/eda.json`` and EDA figures.

Covers the notebook's Step 2 statistics plus what it didn't look at: annotator agreement
by class, sentence length against the 64-token cut, how the shared tokenizer splits words,
and the words that separate the classes.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

import numpy as np

from .. import CLASS_NAMES, metrics, plots, runinfo
from ..baselines import majority_probs
from ..config import PipelineConfig
from ..text import token_lengths
from . import common

log = logging.getLogger("finsent")

#: the notebook's two tokenization examples (Step 3)
EXAMPLES = (
    "Nokia reported a stronger than expected operating profit in Finland.",
    "AstraZeneca's sales slumped due to regulatory headwinds in the EU.",
)


def run(cfg: PipelineConfig) -> dict:
    prep = common.prepare(cfg)
    sp, tok = prep.splits, prep.tokenizer
    df, train, test = sp["all"], sp["train"], sp["test"]
    fig_dir = cfg.paths.figures_dir / "eda"

    lengths = token_lengths(tok, df["sentence"])
    words = df["sentence"].str.split().str.len().to_numpy()
    pieces = [p for s in df["sentence"] for p in tok.tokenize(s)]
    agreement = {}
    if "agreement" in df:
        agreement = {
            c: {str(k): int(v) for k, v in df[df["sentiment"] == c]["agreement"].value_counts()
                .sort_index(ascending=False).items()}
            for c in CLASS_NAMES
        }  # fmt: skip
    y = test["label"].to_numpy()
    base = metrics.classification(y, majority_probs(train["label"].to_numpy(), len(test)))

    out = {
        "meta": {"created": runinfo.now(), "seed": cfg.seed, "tokenizer": cfg.study.tokenizer},
        "n_raw": int(len(df) + _n_duplicates(cfg)),
        "n_clean": int(len(df)),
        "n_duplicates": _n_duplicates(cfg),
        "splits": {k: int(len(v)) for k, v in sp.items() if k != "all"},
        "class_counts": {k: _counts(v) for k, v in sp.items()},
        "agreement_by_class": agreement,
        "unanimous_share": {
            c: (agreement[c].get("100", 0) / sum(agreement[c].values())) if agreement else None
            for c in CLASS_NAMES
        },
        "baseline_test": {"accuracy": base["accuracy"], "macro_f1": base["macro_f1"]},
        "words": _describe(words),
        "tokens": _describe(lengths)
        | {
            "maxlen": cfg.study.maxlen,
            "truncated": int((lengths > cfg.study.maxlen).sum()),
            "truncated_share": float((lengths > cfg.study.maxlen).mean()),
        },
        "tokenizer": {
            "vocab_size": prep.vocab_size,
            "max_train_id": int(prep.x["tr"].max()),
            "fits_vocabulary": bool(prep.x["tr"].max() < prep.vocab_size),
            "subword_share": float(np.mean([p.startswith("##") for p in pieces])),
            "unk_share": float(np.mean([p == tok.unk_token for p in pieces])),
            "examples": [
                {"sentence": s, "tokens": tok.tokenize(s), "ids": tok(s)["input_ids"]}
                for s in EXAMPLES
            ],
        },  # fmt: skip
        "polar_words": polar_words(train),
    }
    runinfo.write_json(cfg.paths.report("eda"), out)
    if agreement:
        plots.class_by_agreement(agreement, fig_dir / "class_agreement.png")
    plots.token_lengths(lengths, cfg.study.maxlen, fig_dir / "token_lengths.png")
    plots.polar_words(out["polar_words"], fig_dir / "polar_words.png")
    log.info("   %d sentences; %.1f%% longer than %d tokens; baseline macro F1 %.4f",
             len(df), 100 * out["tokens"]["truncated_share"], cfg.study.maxlen,
             base["macro_f1"])  # fmt: skip
    return out


def _n_duplicates(cfg: PipelineConfig) -> int:
    from ..data import CSV_NAME, read_phrasebank

    raw = read_phrasebank(cfg.paths.raw_dir / CSV_NAME)
    return int(raw["sentence"].duplicated().sum())


def _counts(df) -> dict[str, int]:
    return {c: int((df["sentiment"] == c).sum()) for c in CLASS_NAMES}


def _describe(x: np.ndarray) -> dict:
    return {"mean": float(np.mean(x)), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)), "max": int(np.max(x))}  # fmt: skip


def polar_words(train, k: int = 15, min_count: int = 5) -> dict[str, list[dict]]:
    """Per polar class, the words with the highest add-one smoothed log-odds vs neutral."""

    def counts(df):
        c = Counter()
        for s in df["sentence"]:
            c.update(set(re.findall(r"[a-z][a-z\-]+", s.lower())))
        return c

    neutral = counts(train[train["sentiment"] == "neutral"])
    n_neu = max(1, (train["sentiment"] == "neutral").sum())
    out = {}
    for cls in ("negative", "positive"):
        sub = train[train["sentiment"] == cls]
        c, n = counts(sub), max(1, len(sub))
        rows = []
        for w, k_ in c.items():
            if k_ < min_count:
                continue
            lo = np.log((k_ + 1) / (n - k_ + 1)) - np.log(
                (neutral[w] + 1) / (n_neu - neutral[w] + 1)
            )
            rows.append({"word": w, "count": int(k_), "log_odds": float(lo)})
        out[cls] = sorted(rows, key=lambda r: -r["log_odds"])[:k]
    return out
