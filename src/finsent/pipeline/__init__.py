"""The study as a sequence of stages, each reading the previous stage's artifacts.

ingest  -> data/raw/ (PhraseBank CSV + agreement files)
eda     -> reports/eda.json, reports/figures/eda/*.png
train   -> reports/results.json (fits and predictions cached in models/cache)
figures -> reports/figures/*.png (from the JSON reports)
report  -> docs/index.html (+ docs/assets/*.png), for GitHub Pages

optional (API keys, the [llm] extra):
llm     -> reports/llm.json    (Step 5: the LLM as a classifier)
sec     -> reports/sec.json    (Step 5: brand-new SEC filing sentences)
agent   -> reports/agent.json  (Step 6: poisoned tools vs a tool-using agent)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from ..config import PipelineConfig
from . import agent, eda, figures, ingest, llm, report, sec, train

log = logging.getLogger("finsent")

STAGES: dict[str, Callable[..., object]] = {
    "ingest": ingest.run,
    "eda": eda.run,
    "train": train.run,
    "figures": figures.run,
    "report": report.run,
}

#: stages that only run when named explicitly (optional dependencies, API keys)
EXTRA_STAGES: dict[str, Callable[..., object]] = {
    "llm": llm.run,
    "sec": sec.run,
    "agent": agent.run,
}

#: stages whose work depends on --quick
QUICK_AWARE = {"train", "llm", "sec", "agent"}


def run(cfg: PipelineConfig, stages: list[str] | None = None, quick: bool = False) -> None:
    cfg = cfg.for_run(quick)  # every stage, quick-aware or not, reads and writes the same place
    for name in stages or list(STAGES):
        log.info("── stage: %s", name)
        start = time.perf_counter()
        fn = STAGES.get(name) or EXTRA_STAGES[name]
        if name in QUICK_AWARE:
            fn(cfg, quick=quick)
        else:
            fn(cfg)
        log.info("   done in %.1fs", time.perf_counter() - start)
