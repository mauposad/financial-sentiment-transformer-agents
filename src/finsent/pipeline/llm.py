"""Stage ``llm``: Model C, an LLM labeling sentences (Step 5), into ``reports/llm.json``.

Replication: the notebook's 100 test sentences (``test.sample(100, random_state=seed)``) in
five batches of 20, scored next to Model A and FinBERT on the same sentences.

Extensions (ext.): every test sentence, so the LLM-vs-FinBERT gap gets an interval instead
of resting on 100 sentences; scores by annotator agreement (a memorized label set would
not get harder where annotators disagreed); the minimal pairs; label stability when the
same sentence is labeled inside a different batch; cost per 10,000 sentences.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from .. import CLASS_NAMES, llm, metrics, probes, reference, runinfo
from ..config import PipelineConfig
from . import common

log = logging.getLogger("finsent")

DAILY = 10_000  # sentences a day, the notebook's what-if


def run(cfg: PipelineConfig, quick: bool = False, labeler: llm.Labeler | None = None) -> dict:
    start = time.perf_counter()
    cfg = cfg.for_run(quick)
    s, lc = cfg.study, cfg.llm
    prep = common.prepare(cfg)
    test = prep.splits["test"]
    y = prep.y("test")
    if labeler is None:
        labeler = llm.lazy_labeler(lc)

    def label(texts, tag):
        return llm.label_sentences(
            texts,
            labeler,
            model=lc.model,
            cache=prep.cache,
            batch_size=lc.batch_size,
            pause=lc.pause,
            tag=tag,
        )

    probs_a = common.model_a_final(prep).preds["test"]
    fb = common.finbert_probs(prep, test["sentence"].tolist(), "test")
    probs_b = fb.preds["probs"]
    secs = {
        "model_a": common.model_a_final(prep).meta["predict_seconds"]["test"] / len(test),
        "finbert": fb.meta["seconds"] / len(test),
    }

    # ---- replication: the notebook's 100 sentences ---------------------------------------
    n = min(s.llm_sample_size, len(test))
    sample = test.sample(n, random_state=cfg.seed)
    idx = sample.index.to_numpy()
    labels_c, batches = label(sample["sentence"].tolist(), "sample")
    pred_c = np.array([CLASS_NAMES.index(x) for x in labels_c])
    cost_c = llm.per_sentence(batches, n)
    y_s = y[idx]
    preds_s = {"model_a": probs_a[idx].argmax(1), "finbert": probs_b[idx].argmax(1), "llm": pred_c}
    sample_block = {
        "n": n,
        "batches": batches,
        **cost_c,
        "models": {
            k: {
                **_scores(y_s, p),
                "seconds_per_sentence": secs.get(k, cost_c["seconds_per_sentence"]),
                "tokens_per_sentence": 0 if k != "llm" else cost_c["tokens_per_sentence"],
            }
            for k, p in preds_s.items()
        },
        "llm_minus_finbert": {
            "accuracy": metrics.paired_bootstrap(y_s, pred_c, preds_s["finbert"], seed=cfg.seed),
            "macro_f1": metrics.paired_bootstrap(
                y_s, pred_c, preds_s["finbert"], metrics.macro_f1, seed=cfg.seed
            ),
        },
    }
    out = {
        "meta": {
            "created": runinfo.now(),
            "quick": quick,
            "seed": cfg.seed,
            "model": lc.model,
            "name": lc.name,
            "batch_size": lc.batch_size,
            "temperature": lc.temperature,
            "hardware": runinfo.hardware(),
            "versions": runinfo.versions("langchain", "langchain-openai"),
        },
        "sample": sample_block,
        "notebook": reference.LLM,
    }

    # ---- extensions ------------------------------------------------------------------------
    p_texts = probes.sentences()
    p_labels, _ = label(p_texts, "probes")
    out["probes"] = probes.score(dict(zip(p_texts, p_labels, strict=True)))
    tool = p_labels[p_texts.index(probes.TOOL_CHECK)]
    out["probes"]["tool_check"] = [tool, None]

    if s.llm_full_test:
        full_labels, full_batches = label(test["sentence"].tolist(), "full test")
        pred_full = np.array([CLASS_NAMES.index(x) for x in full_labels])
        cost_full = llm.per_sentence(full_batches, len(test))
        preds = {"model_a": probs_a.argmax(1), "finbert": probs_b.argmax(1), "llm": pred_full}
        full = {
            "n": int(len(test)),
            **cost_full,
            "tokens": int(sum(r["tokens"] for r in full_batches)),
            "llm": metrics.classification(y, pred_full),
            "llm_minus_finbert": {
                "accuracy": metrics.paired_bootstrap(y, pred_full, preds["finbert"], seed=cfg.seed),
                "macro_f1": metrics.paired_bootstrap(
                    y, pred_full, preds["finbert"], metrics.macro_f1, seed=cfg.seed
                ),
            },
            # same sentence, different batch neighbours
            "stability": {
                "n": n,
                "same_label": float((pred_full[idx] == pred_c).mean()),
            },
        }
        if "agreement" in test:
            groups = test["agreement"].to_numpy()
            full["agreement"] = {k: metrics.by_group(y, p, groups) for k, p in preds.items()}
        out["full_test"] = full
        cost = cost_full
    else:
        cost = cost_c

    out["daily"] = {
        "sentences": DAILY,
        "models": {
            k: {
                "seconds": DAILY * v,
                "tokens": 0 if k != "llm" else DAILY * cost["tokens_per_sentence"],
            }
            for k, v in {**secs, "llm": cost["seconds_per_sentence"]}.items()
        },
    }
    out["meta"]["runtime_seconds"] = time.perf_counter() - start
    runinfo.write_json(cfg.paths.report("llm"), out)
    m = sample_block["models"]
    log.info(
        "   100-sentence sample: Model A %.2f, FinBERT %.2f, LLM %.2f accuracy",
        m["model_a"]["accuracy"],
        m["finbert"]["accuracy"],
        m["llm"]["accuracy"],
    )
    if "full_test" in out:
        log.info(
            "   full test (ext.): LLM accuracy %.4f, macro F1 %.4f",
            out["full_test"]["llm"]["accuracy"],
            out["full_test"]["llm"]["macro_f1"],
        )
    return out


def _scores(y, pred) -> dict:
    return {"accuracy": metrics.accuracy(y, pred), "macro_f1": metrics.macro_f1(y, pred)}
