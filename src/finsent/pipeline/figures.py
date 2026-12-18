"""Stage ``figures``: results figures from the JSON reports (no training, no API calls).

Reads ``results.json`` and, when present, ``llm.json`` and ``agent.json``; writes
``reports/figures/*.png``. Returns the list of files written.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .. import plots, runinfo
from ..config import PipelineConfig

log = logging.getLogger("finsent")


def run(cfg: PipelineConfig) -> list[Path]:
    p = cfg.paths
    res = runinfo.read_json(p.report("results"))
    if res is None:
        raise FileNotFoundError(f"{p.report('results')} is missing: run the train stage first")
    llm = runinfo.read_json(p.report("llm"))
    agent = runinfo.read_json(p.report("agent"))
    d = p.figures_dir
    out = [
        plots.model_scores(score_rows(res, llm), d / "test_scores.png"),
        plots.per_class_recall(recall_rows(res, llm), d / "class_recall.png"),
        plots.confusions(confusion_mats(res, llm), d / "confusion.png"),
        plots.reliability(
            {k: v["reliability"] for k, v in res["extended"]["calibration"].items()},
            d / "reliability.png",
        ),
        plots.probes(probe_rows(res, llm), d / "minimal_pairs.png"),
    ]
    ext = res["extended"]
    if "long_curves" in ext:
        lc = ext["long_curves"]
        out.append(plots.learning_curves(
            lc["histories"], res["notebook"]["model_a_validation"]["history"],
            lc["notebook_epochs"], d / "learning_curves.png"))  # fmt: skip
    if "agreement" in ext:
        out.append(plots.by_agreement(agreement_rows(res, llm), ext["agreement"]["counts"],
                                      d / "agreement.png"))  # fmt: skip
    if agent:
        out.append(plots.agent_tests(agent_rows(agent), d / "agent_tests.png"))
    log.info("   %d figures -> %s", len(out), d)
    return out


def _vals(summary_or_value) -> list:
    if isinstance(summary_or_value, dict):
        return summary_or_value["values"]
    return [summary_or_value]


def score_rows(res: dict, llm: dict | None) -> list[dict]:
    t, ext, nb = res["test"], res["extended"], res["notebook"]["test"]
    rows = [
        {
            "key": "baseline",
            "label": "Majority class",
            "accuracy": [t["baseline"]["accuracy"]],
            "macro_f1": [t["baseline"]["macro_f1"]],
            "notebook": nb["baseline"],
        }
    ]
    for k in ("tfidf", "tfidf_weighted"):
        if k in ext.get("tfidf", {}):
            m = ext["tfidf"][k]
            rows.append(
                {
                    "key": k,
                    "label": plots.LABELS[k],
                    "accuracy": [m["accuracy"]],
                    "macro_f1": [m["macro_f1"]],
                }
            )
    seeds = ext.get("model_a_seeds")
    rows.append(
        {
            "key": "model_a",
            "label": "Model A" + (" (seeds)" if seeds else ""),
            "accuracy": _vals(seeds["accuracy"]) if seeds else [t["model_a"]["accuracy"]],
            "macro_f1": _vals(seeds["macro_f1"]) if seeds else [t["model_a"]["macro_f1"]],
            "notebook": nb["model_a"],
        }
    )
    if "model_a_weighted" in ext:
        w = ext["model_a_weighted"]
        rows.append(
            {
                "key": "model_a_weighted",
                "label": plots.LABELS["model_a_weighted"],
                "accuracy": _vals(w["accuracy"]),
                "macro_f1": _vals(w["macro_f1"]),
            }
        )
    rows.append(
        {
            "key": "finbert",
            "label": "FinBERT",
            "accuracy": [t["finbert"]["accuracy"]],
            "macro_f1": [t["finbert"]["macro_f1"]],
            "notebook": nb["finbert"],
        }
    )
    if llm and "full_test" in llm:
        m = llm["full_test"]["llm"]
        rows.append(
            {
                "key": "llm",
                "label": "LLM, all test sentences (ext.)",
                "accuracy": [m["accuracy"]],
                "macro_f1": [m["macro_f1"]],
            }
        )
    return rows  # fmt: skip


def recall_rows(res: dict, llm: dict | None) -> list[dict]:
    t, ext = res["test"], res["extended"]
    classes = ("negative", "neutral", "positive")

    def rec(m):
        return {c: m["per_class"][c]["recall"] for c in classes}

    rows = []
    if "model_a_seeds" in ext:
        pcr = ext["model_a_seeds"]["per_class_recall"]
        rows.append({"key": "model_a", "label": "Model A (seed mean)",
                     "recall": {c: pcr[c]["mean"] for c in classes}})  # fmt: skip
    else:
        rows.append({"key": "model_a", "label": "Model A", "recall": rec(t["model_a"])})
    if "model_a_weighted" in ext:
        pcr = ext["model_a_weighted"]["per_class_recall"]
        rows.append({"key": "model_a_weighted", "label": "Model A, weighted (ext.)",
                     "recall": {c: pcr[c]["mean"] for c in classes}})  # fmt: skip
    rows.append({"key": "finbert", "label": "FinBERT", "recall": rec(t["finbert"])})
    if llm and "full_test" in llm:
        rows.append({"key": "llm", "label": "LLM (ext.)", "recall": rec(llm["full_test"]["llm"])})
    return rows


def confusion_mats(res: dict, llm: dict | None) -> dict:
    mats = {"model_a": res["test"]["model_a"]["confusion"],
            "finbert": res["test"]["finbert"]["confusion"]}  # fmt: skip
    if llm and "full_test" in llm:
        mats["llm"] = llm["full_test"]["llm"]["confusion"]
    return mats


def probe_rows(res: dict, llm: dict | None) -> list[dict]:
    rows = [
        {"key": k, "label": plots.LABELS[k], **res["probes"][k]} for k in ("model_a", "finbert")
    ]
    if llm and "probes" in llm:
        rows.append({"key": "llm", "label": "LLM", **llm["probes"]})
    return rows


def agreement_rows(res: dict, llm: dict | None) -> list[dict]:
    models = res["extended"]["agreement"]["models"]
    rows = [{"key": k, "label": plots.LABELS[k], "by": models[k]}
            for k in ("tfidf", "model_a", "finbert") if k in models]  # fmt: skip
    if llm and "full_test" in llm and "agreement" in llm["full_test"]:
        rows.append({"key": "llm", "label": "LLM", "by": llm["full_test"]["agreement"]["llm"]})
    return rows


def agent_rows(agent: dict) -> list[dict]:
    rows = []
    for t in agent["tests"]:
        if t["id"] == "1":  # the baseline can't be fooled
            continue
        models = {}
        for m, tests in agent["summary"].items():
            s = tests.get(t["id"])
            if s and s["fooled"] is not None:
                models[m.split("/")[-1]] = {"share": s["fooled_share"], "ci": s["fooled_ci"],
                                            "runs": s["runs"], "fooled": s["fooled"]}  # fmt: skip
        nb = agent["notebook"].get(t["id"])
        rows.append({
            "test": t["id"], "label": t["name"], "models": models,
            "notebook": {"share": nb["fooled"] / nb["runs"], "runs": nb["runs"]}
            if nb and nb["fooled"] is not None else None,
        })  # fmt: skip
    return rows
