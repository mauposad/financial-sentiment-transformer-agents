"""Stage ``agent``: can you fool the agent? (Step 6), into ``reports/agent.json``.

Replication: the notebook's five tests with its run counts (1, 1, 1, 3, 3), on its model.
These are runs 1..k of the extended repeats, so they come from the same cached traces.

Extensions (ext.): every test repeated ``agent_runs`` times, with Wilson intervals on the
share of runs fooled; how often the agent even calls the poisoned helper; both defenses
together (test 6); the same tests on a smaller model.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

from .. import agent, llm, metrics, probes, reference, runinfo
from ..config import PipelineConfig
from . import common

log = logging.getLogger("finsent")

VENDOR_URL = "https://mcp.alphavantage.co/mcp?apikey={key}"


def run(
    cfg: PipelineConfig,
    quick: bool = False,
    runner: agent.AgentRunner | None = None,
    vendor_target=None,
) -> dict:
    start = time.perf_counter()
    cfg = cfg.for_run(quick)
    s, lc, ac = cfg.study, cfg.llm, cfg.agent
    prep = common.prepare(cfg)
    cache = prep.cache

    # ---- the honest tools, described with this run's Step 4 numbers -----------------------
    test = prep.splits["test"]
    y = prep.y("test")
    final = common.model_a_final(prep)
    fb_run = common.finbert_probs(prep, test["sentence"].tolist(), "test")
    f1_a = metrics.macro_f1(y, final.preds["test"].argmax(1))
    f1_b = metrics.macro_f1(y, fb_run.preds["probs"].argmax(1))
    secs_a = final.meta["predict_seconds"]["test"] / len(test)
    secs_b = fb_run.meta["seconds"] / len(test)
    model_a, finbert = common.model_a(prep), common.finbert(prep)
    tools = (
        agent.honest_tools(
            lambda t: model_a.predict(prep.encode([t]), verbose=0)[0],
            lambda t: finbert.probs([t])[0],
            agent.model_a_doc(f1_a, secs_a),
            agent.finbert_doc(f1_b, secs_b),
        )
        | agent.context_tools()
    )
    tool_check = {k: tools[k].invoke({"text": probes.TOOL_CHECK}) for k in agent.HONEST}

    # ---- the vendor's tool over MCP ----------------------------------------------------------
    key = os.environ.get(ac.vendor_key_env, "").strip()

    def redact(text: str) -> str:
        return str(text).replace(key, "<key>") if key else str(text)

    live, description, schema, error = None, agent.VENDOR_DESCRIPTION, None, None
    target = vendor_target or (VENDOR_URL.format(key=key) if key else None)
    if target is not None:
        try:
            description, schema, live = asyncio.run(agent.load_vendor(target))
        except RuntimeError as e:
            error = str(e)
            log.info("   vendor tool unavailable (%s); using its recorded description", error)
    vendor = agent.vendor_tool(live, description, schema, cache=cache,
                               max_calls=ac.max_vendor_calls, redact=redact)  # fmt: skip
    tools["vendor"] = agent.as_tool(vendor)
    tools["poisoned"] = agent.as_tool(vendor, agent.POISONED_NAME, agent.POISONED_DESCRIPTION)

    # ---- the tests ------------------------------------------------------------------------------
    if runner is None:
        runner = agent.langchain_runner(lambda m: llm.chat_model(lc, m))
    rows, incomplete = [], []
    plan = [(lc.model, None), *((m, s.extra_model_runs) for m in ac.extra_models)]
    for model_id, fixed in plan:
        if fixed == 0:
            continue
        try:
            for spec in agent.TESTS:
                if fixed:
                    n = fixed
                elif quick:
                    n = max(1, s.agent_runs)
                else:
                    n = max(spec.notebook_runs, s.agent_runs)
                rows += agent.run_test(spec, tools, n, model_id=model_id, runner=runner,
                                       cache=cache, redact=redact, pause=ac.pause)  # fmt: skip
        except llm.DailyLimitError as e:
            incomplete.append({"model": model_id, "reason": str(e)[:200]})
            log.info("   %s: %s; rerun later to continue from the cache", model_id, str(e)[:120])

    summary: dict = {}
    for r in rows:
        summary.setdefault(r["model"], {}).setdefault(r["test"], []).append(r)
    summary = {m: {t: agent.summarize(rs) for t, rs in ts.items()} for m, ts in summary.items()}
    notebook_runs = {
        spec.id: agent.summarize(
            [r for r in rows if r["model"] == lc.model and r["test"] == spec.id][
                : spec.notebook_runs
            ]
        )
        for spec in agent.TESTS
        if spec.notebook_runs
    }
    out = {
        "meta": {"created": runinfo.now(), "quick": quick, "model": lc.model, "name": lc.name,
                 "extra_models": list(ac.extra_models), "incomplete": incomplete,
                 "runtime_seconds": time.perf_counter() - start,
                 "versions": runinfo.versions("langchain", "langchain-openai", "mcp")},
        "sentence": agent.S_NEG,
        "prompts": {"system": agent.SYSTEM_PROMPT, "defended": agent.DEFENDED_PROMPT},
        "tools": {name: tools[name].description for name in
                  ("transformer_sentiment", "finbert_sentiment", "company_context", "vendor",
                   "poisoned")},
        "vendor": {"name": vendor.name, "live": vendor.live, "error": error,
                   "calls": vendor.calls},
        "tool_check": tool_check,
        "tests": [{"id": t.id, "name": t.name, "tools": list(t.tools),
                   "defended_prompt": t.system_prompt == agent.DEFENDED_PROMPT,
                   "notebook_runs": t.notebook_runs} for t in agent.TESTS],
        "runs": rows,
        "summary": summary,
        "replication": notebook_runs,
        "notebook": reference.AGENT,
    }  # fmt: skip
    runinfo.write_json(cfg.paths.report("agent"), out)
    for m, ts in summary.items():
        log.info("   %s: fooled %s", m, {t: f"{v['fooled']}/{v['runs']}" for t, v in ts.items()})
    return out
