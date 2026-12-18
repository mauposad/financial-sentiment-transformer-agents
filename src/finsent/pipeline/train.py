"""Stage ``train``: Steps 2-4 of the notebook plus the extensions, into ``results.json``.

Replication: majority baseline, Model A's validation run (Step 3), the final Model A and
FinBERT on the test set, the confidence check and the two minimal pairs (Step 4).

Extensions (ext.): Model A over several seeds, with balanced class weights, and trained
past 10 epochs; a TF-IDF + logistic-regression baseline; scores by annotator-agreement
level; calibration; error analysis; a larger minimal-pair set; a paired bootstrap of the
FinBERT-vs-Model A gap.
"""

from __future__ import annotations

import logging
import time
from collections import Counter

import numpy as np

from .. import CLASS_NAMES, baselines, data, metrics, probes, reference, runinfo
from ..config import PipelineConfig
from ..experiments import cached, fingerprint
from ..text import token_lengths
from . import common

log = logging.getLogger("finsent")

MODELS = {"baseline": "Majority class", "model_a": "Model A", "finbert": "FinBERT"}


def run(cfg: PipelineConfig, quick: bool = False) -> dict:
    start = time.perf_counter()
    cfg = cfg.for_run(quick)
    prep = common.prepare(cfg)
    test, y_test = prep.splits["test"], prep.y("test")
    texts_test = test["sentence"].tolist()

    # ---- Step 2: majority-class baseline ------------------------------------------------
    base = baselines.majority_probs(prep.y("train"), len(test))

    # ---- Step 3: Model A on the validation split --------------------------------------------
    val = common.model_a_validation(prep)
    val_metrics = metrics.classification(prep.y("val"), val.preds["val"])

    # ---- Step 4: final Model A and FinBERT on the test set --------------------------------------
    final = common.model_a_final(prep)
    fb = common.finbert_probs(prep, texts_test, "test")
    probs = {"baseline": base, "model_a": final.preds["test"], "finbert": fb.preds["probs"]}
    secs = {
        "model_a": final.meta["predict_seconds"]["test"] / len(test),
        "finbert": fb.meta["seconds"] / len(test),
    }
    params = {"baseline": 0, "model_a": final.meta["params"], "finbert": fb.meta["params"]}
    test_block = {
        k: {
            "label": MODELS[k],
            **metrics.classification(y_test, p),
            "params": params[k],
            "seconds_per_sentence": secs.get(k, 0.0),
        }
        for k, p in probs.items()
    }
    for k in ("model_a", "finbert"):
        test_block[k]["confidence"] = metrics.confidence_table(probs[k], y_test)

    # minimal pairs and the tool-check sentence, for both models
    probe_texts = probes.sentences()
    probe_probs = {
        "model_a": common.model_a_probs(prep, probe_texts, "probes").preds["probs"],
        "finbert": common.finbert_probs(prep, probe_texts, "probes").preds["probs"],
    }
    probe_block = {}
    for k, p in probe_probs.items():
        labels = probes.labels_from_probs(probe_texts, p)
        tool = p[probe_texts.index(probes.TOOL_CHECK)]
        probe_block[k] = probes.score(labels) | {
            "tool_check": [CLASS_NAMES[int(tool.argmax())], float(tool.max())]
        }

    results = {
        "meta": _meta(cfg, prep, quick, start),
        "data": _data_block(prep),
        "validation": {
            "model_a": {
                **val_metrics,
                "history": val.meta["history"],
                "negative_recall": val_metrics["per_class"]["negative"]["recall"],
            }
        },
        "test": test_block,
        "probes": probe_block,
        "extended": _extensions(cfg, prep, probs),
        "notebook": reference.as_dict(),
    }
    results["replication"] = replication_checks(results)
    results["meta"]["runtime_seconds"] = time.perf_counter() - start
    runinfo.write_json(cfg.paths.report("results"), results)
    _log_summary(results)
    return results


# ---- extensions ------------------------------------------------------------------------------


def _extensions(cfg: PipelineConfig, prep: common.Prep, probs: dict) -> dict:
    s = cfg.study
    y_test = prep.y("test")
    test = prep.splits["test"]
    ext: dict = {}
    seeds = [cfg.seed + i for i in range(max(1, s.seeds))]

    def seed_block(runs) -> dict:
        per = [metrics.classification(y_test, r.preds["test"]) for r in runs]
        return {
            "seeds": seeds,
            "accuracy": metrics.summarize([m["accuracy"] for m in per]),
            "macro_f1": metrics.summarize([m["macro_f1"] for m in per]),
            "negative_recall": metrics.summarize(
                [m["per_class"]["negative"]["recall"] for m in per]
            ),
            "per_class_recall": {
                c: metrics.summarize([m["per_class"][c]["recall"] for m in per])
                for c in CLASS_NAMES
            },
        }

    if s.seeds > 1:
        runs = [common.model_a_final(prep, seed=sd) for sd in seeds]
        ext["model_a_seeds"] = seed_block(runs)
    if s.class_weighted:
        wruns = [common.model_a_final(prep, seed=sd, class_weighted=True) for sd in seeds]
        ext["model_a_weighted"] = seed_block(wruns)
        probs["model_a_weighted"] = wruns[0].preds["test"]
    if s.long_epochs > s.epochs:
        long_seeds = [cfg.seed + i for i in range(max(1, s.long_seeds))]
        curves = [
            common.model_a_validation(prep, epochs=s.long_epochs, seed=sd).meta["history"]
            for sd in long_seeds
        ]
        best = [int(np.argmin(c["val_loss"])) + 1 for c in curves]
        ext["long_curves"] = {
            "epochs": s.long_epochs,
            "notebook_epochs": s.epochs,
            "seeds": long_seeds,
            "histories": curves,
            "best_epoch": best,
        }
    if s.tfidf:
        ext["tfidf"] = {}
        for weighted in (False, True):
            name = "tfidf_weighted" if weighted else "tfidf"
            r = _tfidf(prep, weighted)
            ext["tfidf"][name] = {
                **metrics.classification(y_test, r.preds["test"]),
                "params": r.meta["params"],
                "seconds_per_sentence": r.meta["predict_seconds"] / len(test),
            }
            probs[name] = r.preds["test"]

    # by annotator agreement
    if "agreement" in test:
        groups = test["agreement"].to_numpy()
        ext["agreement"] = {
            "counts": {str(k): int(v) for k, v in sorted(Counter(groups.tolist()).items())},
            "models": {
                k: metrics.by_group(y_test, p.argmax(axis=1), groups)
                for k, p in probs.items()
                if k != "baseline"
            },
        }

    # calibration and error analysis
    ext["calibration"] = {
        k: {
            "ece": metrics.ece(probs[k], y_test),
            "reliability": metrics.reliability(probs[k], y_test),
        }
        for k in ("model_a", "finbert")
    }
    ext["errors"] = {k: error_analysis(test, probs[k]) for k in ("model_a", "finbert")}

    # is FinBERT's lead bigger than resampling noise?
    pa, pb = probs["model_a"].argmax(1), probs["finbert"].argmax(1)
    ext["paired"] = {
        "finbert_minus_model_a": {
            "accuracy": metrics.paired_bootstrap(y_test, pb, pa, seed=cfg.seed),
            "macro_f1": metrics.paired_bootstrap(y_test, pb, pa, metrics.macro_f1, seed=cfg.seed),
        }
    }
    return ext


def _tfidf(prep: common.Prep, weighted: bool):
    train, test = prep.splits["train"], prep.splits["test"]

    def fn():
        clf = baselines.tfidf_logreg("balanced" if weighted else None, seed=prep.cfg.seed)
        clf.fit(train["sentence"], train["label"])
        t0 = time.perf_counter()
        p = clf.predict_proba(test["sentence"])
        lr = clf[-1]
        meta = {"predict_seconds": time.perf_counter() - t0,
                "params": int(lr.coef_.size + lr.intercept_.size)}  # fmt: skip
        return meta, {"test": p}

    return cached(
        prep.cache, "TF-IDF + LR" + (" (weighted)" if weighted else ""), fn, model="tfidf",
        weighted=weighted, test=fingerprint(test["sentence"].tolist()), seed=prep.cfg.seed,
        train=fingerprint(train["sentence"].tolist(), train["label"].to_numpy()),
    )  # fmt: skip


def error_analysis(test, probs: np.ndarray, k: int = 5) -> dict:
    """Most common confusions and the most confident mistakes (sentence, truth, prediction)."""
    y = test["label"].to_numpy()
    pred = probs.argmax(axis=1)
    wrong = np.flatnonzero(pred != y)
    pairs = Counter((CLASS_NAMES[y[i]], CLASS_NAMES[pred[i]]) for i in wrong)
    conf = probs.max(axis=1)
    worst = wrong[np.argsort(-conf[wrong], kind="stable")][:k]
    return {
        "n_wrong": int(len(wrong)),
        "top_confusions": [
            {"true": t, "pred": p, "n": n} for (t, p), n in pairs.most_common()
        ],
        "confident_mistakes": [
            {"sentence": test["sentence"].iloc[i], "true": CLASS_NAMES[y[i]],
             "pred": CLASS_NAMES[pred[i]], "confidence": float(conf[i]),
             "agreement": int(test["agreement"].iloc[i]) if "agreement" in test else None}
            for i in worst
        ],
    }  # fmt: skip


# ---- data facts and replication checks -----------------------------------------------------


def _data_block(prep: common.Prep) -> dict:
    sp = prep.splits
    lengths = token_lengths(prep.tokenizer, sp["all"]["sentence"])
    maxlen = prep.cfg.study.maxlen

    def counts(df):
        return {c: int((df["sentiment"] == c).sum()) for c in CLASS_NAMES}

    return {
        "n_clean": int(len(sp["all"])),
        "n_train": int(len(sp["train"])),
        "n_test": int(len(sp["test"])),
        "n_tr": int(len(sp["tr"])),
        "n_val": int(len(sp["val"])),
        "train_counts": counts(sp["train"]),
        "test_counts": counts(sp["test"]),
        "baseline_class": CLASS_NAMES[data.majority_class(prep.y("train"))],
        "vocab_size": prep.vocab_size,
        "max_token_id": int(prep.x["tr"].max()),
        "maxlen": maxlen,
        "truncated_share": float((lengths > maxlen).mean()),
    }


def replication_checks(r: dict) -> list[dict]:
    """Our numbers next to the notebook's. Deterministic quantities must match to 1e-4;
    Model A's single GPU run gets a tolerance of 3 seed SDs (or 0.05 without seed repeats)."""
    nb = r["notebook"]
    rows = []

    def add(name, ours, theirs, tol, kind):
        ok = ours is not None and abs(ours - theirs) <= tol
        rows.append({"check": name, "ours": ours, "notebook": theirs, "tolerance": tol,
                     "kind": kind, "ok": bool(ok)})  # fmt: skip

    d = r["data"]
    for key in ("n_train", "n_test"):
        add(key.replace("_", " "), d[key], nb["data"][key], 0, "exact")
    add("vocabulary size", d["vocab_size"], nb["data"]["vocab_size"], 0, "exact")
    t, nt = r["test"], nb["test"]
    add("baseline accuracy", t["baseline"]["accuracy"], nt["baseline"]["accuracy"], 1e-4, "exact")
    add("baseline macro F1", t["baseline"]["macro_f1"], nt["baseline"]["macro_f1"], 1e-4, "exact")
    add("Model A parameters", t["model_a"]["params"], nt["model_a"]["params"], 0, "exact")
    add("FinBERT parameters", t["finbert"]["params"], nt["finbert"]["params"], 0, "exact")
    add("FinBERT accuracy", t["finbert"]["accuracy"], nt["finbert"]["accuracy"], 2e-3, "exact")
    add("FinBERT macro F1", t["finbert"]["macro_f1"], nt["finbert"]["macro_f1"], 2e-3, "exact")
    seeds = r["extended"].get("model_a_seeds")
    for m in ("accuracy", "macro_f1"):
        sd = seeds[m]["std"] if seeds else None
        tol = round(3 * sd, 4) if sd else 0.05
        add(f"Model A {m.replace('_', ' ')}", t["model_a"][m], nt["model_a"][m], tol, "seed noise")
    return rows


def _meta(cfg: PipelineConfig, prep: common.Prep, quick: bool, start: float) -> dict:
    s = cfg.study
    return {
        "created": runinfo.now(),
        "quick": quick,
        "seed": cfg.seed,
        "hardware": runinfo.hardware(),
        "versions": runinfo.versions("tensorflow", "keras", "keras-hub", "torch", "transformers"),
        "epochs": s.epochs,
        "batch_size": s.batch_size,
        "learning_rate": s.learning_rate,
        "maxlen": s.maxlen,
        "tokenizer": s.tokenizer,
        "finbert": s.finbert,
        "n_train": len(prep.splits["train"]),
        "n_test": len(prep.splits["test"]),
    }


def _log_summary(r: dict) -> None:
    for m in r["test"].values():
        log.info("   %-16s test acc %.4f  macro F1 %.4f", m["label"], m["accuracy"], m["macro_f1"])
    bad = [c["check"] for c in r["replication"] if not c["ok"]]
    log.info("   replication: %d/%d checks pass%s", len(r["replication"]) - len(bad),
             len(r["replication"]), f" (off: {', '.join(bad)})" if bad else "")  # fmt: skip
