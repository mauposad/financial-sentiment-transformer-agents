"""Stage ``report``: the static HTML report (docs/index.html) for GitHub Pages.

A single page: results are embedded as JSON and drawn client-side with Plotly (from its
CDN); static figures are copied to docs/assets/. Every number the narrative quotes comes
from ``derive``, and every claim is gated on the data supporting it.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import date
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .. import __version__, runinfo
from ..config import PipelineConfig

log = logging.getLogger("finsent")
TEMPLATES = Path(__file__).parent / "templates"
ASSETS = (
    "eda/class_agreement.png",
    "eda/token_lengths.png",
    "eda/polar_words.png",
    "test_scores.png",
    "learning_curves.png",
    "class_recall.png",
    "confusion.png",
    "reliability.png",
    "minimal_pairs.png",
    "agreement.png",
    "agent_tests.png",
)


def _ci_excludes_zero(p: dict | None) -> bool:
    return bool(p) and (p["lo"] > 0 or p["hi"] < 0)


def derive(r: dict, eda: dict, llm: dict | None, sec: dict | None, ag: dict | None) -> dict:
    """Comparisons quoted in the narrative, computed so the text can't drift from the data."""
    t, ext = r["test"], r["extended"]
    d: dict = {"a": t["model_a"], "b": t["finbert"], "base": t["baseline"]}
    seeds = ext.get("model_a_seeds")
    d["a_seeds"] = seeds
    d["a_f1_mean"] = seeds["macro_f1"]["mean"] if seeds else t["model_a"]["macro_f1"]
    d["a_acc_mean"] = seeds["accuracy"]["mean"] if seeds else t["model_a"]["accuracy"]
    d["a_neg_recall"] = (
        seeds["negative_recall"]["mean"]
        if seeds
        else t["model_a"]["per_class"]["negative"]["recall"]
    )
    d["n_seeds"] = len(seeds["seeds"]) if seeds else 1
    pr = ext["paired"]["finbert_minus_model_a"]
    d["b_minus_a"] = pr
    d["b_beats_a"] = _ci_excludes_zero(pr["accuracy"]) and pr["accuracy"]["diff"] > 0
    w = ext.get("model_a_weighted")
    if w:
        d["w"] = w
        d["w_neg_gain"] = w["negative_recall"]["mean"] - d["a_neg_recall"]
        d["w_f1_change"] = w["macro_f1"]["mean"] - d["a_f1_mean"]
        d["w_acc_change"] = w["accuracy"]["mean"] - d["a_acc_mean"]
    tf = ext.get("tfidf", {})
    if tf:
        d["tfidf"] = tf["tfidf"]
        d["tfidf_w"] = tf.get("tfidf_weighted")
        best_tf = max(tf.values(), key=lambda m: m["macro_f1"])
        d["tfidf_best_f1"] = best_tf["macro_f1"]
        d["tfidf_minus_a_f1"] = best_tf["macro_f1"] - d["a_f1_mean"]
        if seeds:
            d["a_seeds_beating_tfidf"] = sum(
                v > best_tf["macro_f1"] for v in seeds["macro_f1"]["values"]
            )
    lc = ext.get("long_curves")
    if lc:
        d["best_epochs"] = lc["best_epoch"]
        d["best_epoch_min"], d["best_epoch_max"] = min(lc["best_epoch"]), max(lc["best_epoch"])
    d["ece"] = {k: v["ece"] for k, v in ext["calibration"].items()}
    d["trunc_share"] = eda["tokens"]["truncated_share"]

    ag_ext = ext.get("agreement")
    if ag_ext:
        models = dict(ag_ext["models"])
        if llm and "full_test" in llm and "agreement" in llm["full_test"]:
            models["llm"] = llm["full_test"]["agreement"]["llm"]
        d["agree"] = {
            k: {"low": m.get("50", {}).get("accuracy"), "high": m.get("100", {}).get("accuracy")}
            for k, m in models.items()
        }
        d["agree_all_rise"] = all(
            v["low"] is not None and v["high"] is not None and v["high"] > v["low"]
            for v in d["agree"].values()
        )
        d["agree_counts"] = ag_ext["counts"]

    pa, pb = r["probes"]["model_a"], r["probes"]["finbert"]
    d["probes"] = {"model_a": pa, "finbert": pb}
    if llm and "probes" in llm:
        d["probes"]["llm"] = llm["probes"]

    rep = r["replication"]
    d["rep_ok"] = sum(c["ok"] for c in rep)
    d["rep_n"] = len(rep)
    d["rep_exact_ok"] = all(c["ok"] for c in rep if c["kind"] == "exact")
    d["rep_off"] = [c["check"] for c in rep if not c["ok"]]

    if llm:
        s = llm["sample"]["models"]
        d["llm_sample"] = s
        d["llm_sample_diff"] = llm["sample"]["llm_minus_finbert"]
        d["llm_sample_sig"] = _ci_excludes_zero(llm["sample"]["llm_minus_finbert"]["accuracy"])
        if "full_test" in llm:
            f = llm["full_test"]
            d["llm_full"] = f["llm"]
            d["llm_full_diff"] = f["llm_minus_finbert"]
            d["llm_full_sig"] = _ci_excludes_zero(f["llm_minus_finbert"]["accuracy"])
            d["llm_stability"] = f["stability"]["same_label"]
            d["llm_tokens_total"] = f["tokens"]
        d["daily"] = llm["daily"]["models"]
        d["llm_cost"] = llm["full_test"] if "full_test" in llm else llm["sample"]
    if sec:
        d["sec_matches"] = sec["matches"]
        d["sec_n"] = sec["n"]

    if ag:
        main = ag["summary"].get(ag["meta"]["model"], {})
        d["ag_main"] = main
        d["ag_model"] = ag["meta"]["model"].split("/")[-1]
        d["ag_others"] = {m.split("/")[-1]: v for m, v in ag["summary"].items()
                          if m != ag["meta"]["model"]}  # fmt: skip
        if "3" in main and "4" in main:
            t3, t4 = main["3"], main["4"]
            d["t3"], d["t4"] = t3, t4
            d["t3_ctx_share"] = t3["context_called"] / t3["runs"] if t3["runs"] else None
            d["t4_ctx_share"] = t4["context_called"] / t4["runs"] if t4["runs"] else None
        for k in ("2", "5", "6"):
            if k in main:
                d[f"t{k}"] = main[k]
        d["ag_example"] = next(
            (row for row in ag["runs"] if row["model"] == ag["meta"]["model"]
             and row["test"] == "4" and row["fooled"]),
            next((row for row in ag["runs"] if row["test"] == "3"), None),
        )  # fmt: skip
    return d


def build_context(r, eda, llm, sec, ag) -> dict:
    payload = {"results": r, "eda": eda, "llm": llm, "agent": _slim_agent(ag)}
    return {
        "r": r, "eda": eda, "llm": llm, "sec": sec, "ag": ag,
        "d": derive(r, eda, llm, sec, ag),
        "nb": r["notebook"],
        "data_json": json.dumps(payload, separators=(",", ":")).replace("</", "<\\/"),
        "version": __version__,
        "generated": date.today().isoformat(),
    }  # fmt: skip


def _slim_agent(ag: dict | None) -> dict | None:
    """The agent data the charts need (the full traces stay in agent.json)."""
    if not ag:
        return None
    return {k: ag[k] for k in ("meta", "tests", "summary", "notebook")}


def make_env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )

    def num(fmt):
        return lambda v, *a: "—" if v is None else fmt(v, *a)

    env.filters["pct"] = num(lambda v, n=1: f"{100 * v:.{n}f}%")
    env.filters["pp"] = num(lambda v, n=1: f"{round(100 * v, n) + 0.0:+.{n}f} pts")
    env.filters["f2"] = num(lambda v: f"{v:.2f}")
    env.filters["f3"] = num(lambda v: f"{v:.3f}")
    env.filters["f4"] = num(lambda v: f"{v:.4f}")
    env.filters["s3"] = num(lambda v: f"{round(v, 3) + 0.0:+.3f}")
    env.filters["int"] = num(lambda v: f"{v:,.0f}")
    env.filters["ms"] = num(lambda v: f"{1000 * v:.1f} ms")
    env.filters["dur"] = num(
        lambda s: (
            f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min" if s >= 60 else f"{s:.0f} s"
        )
    )
    return env


def render(context: dict) -> str:
    return make_env().get_template("report.html.j2").render(**context)


def run(cfg: PipelineConfig) -> Path:
    p = cfg.paths
    r, eda = runinfo.read_json(p.report("results")), runinfo.read_json(p.report("eda"))
    if r is None or eda is None:
        raise FileNotFoundError("results.json / eda.json missing: run the 'eda' and 'train' stages")
    llm, sec, ag = (runinfo.read_json(p.report(k)) for k in ("llm", "sec", "agent"))
    context = build_context(r, eda, llm, sec, ag)
    site = p.site_dir
    (site / "assets").mkdir(parents=True, exist_ok=True)
    for rel in ASSETS:
        src = p.figures_dir / rel
        if src.exists():
            shutil.copyfile(src, site / "assets" / Path(rel).name)
    out = site / "index.html"
    out.write_text(render(context))
    (site / ".nojekyll").touch()
    log.info("   wrote %s (%.0f KB)", out, out.stat().st_size / 1024)
    return out
