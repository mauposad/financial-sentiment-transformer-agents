"""Stage ``sec``: the three models on brand-new SEC filing sentences (Step 5), into
``reports/sec.json``.

The ten sentences the notebook drew (and the owner's labels for them) are pinned in
``data/sec/``. With ``SEC_CONTACT`` set, the stage refetches the filing and checks that the
notebook's procedure still draws the same ten sentences; without it, it only scores them.
"""

from __future__ import annotations

import logging
import os

from .. import CLASS_NAMES, llm, reference, runinfo, sec
from ..config import PipelineConfig
from . import common

log = logging.getLogger("finsent")


def run(cfg: PipelineConfig, quick: bool = False, labeler: llm.Labeler | None = None) -> dict:
    cfg = cfg.for_run(quick)
    sc, lc = cfg.sec, cfg.llm
    pinned = sec.load_labeled(sc.labeled)
    sentences, mine = pinned["sentences"], pinned["labels"]
    prep = common.prepare(cfg)

    refetch: dict = {"refetched": False}
    contact = os.environ.get(sc.contact_env, "").strip()
    if contact:
        try:
            rel = sec.fetch_release(sc.ticker, contact, sc.filing_date)
            cands = sec.extract_sentences(rel["html"])
            drawn = sec.draw(cands, len(sentences), cfg.seed)
            refetch = {
                "refetched": True,
                "filing_date": rel["filing_date"],
                "accession": rel["accession"],
                "n_candidates": len(cands),
                "matches_pinned": drawn == sentences,
            }
            log.info(
                "   refetched %s %s: %d candidates, same draw: %s",
                sc.ticker,
                rel["filing_date"],
                len(cands),
                drawn == sentences,
            )
        except Exception as e:  # noqa: BLE001 - network, SEC format changes
            refetch = {"refetched": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            log.info("   refetch failed (%s); scoring the pinned sentences", refetch["error"])

    pa = common.model_a_probs(prep, sentences, "sec").preds["probs"]
    pb = common.finbert_probs(prep, sentences, "sec").preds["probs"]
    labels = {
        "model_a": [CLASS_NAMES[i] for i in pa.argmax(1)],
        "finbert": [CLASS_NAMES[i] for i in pb.argmax(1)],
    }
    conf = {"model_a": pa.max(1).tolist(), "finbert": pb.max(1).tolist()}
    try:
        got, _ = llm.label_sentences(
            sentences,
            labeler or llm.lazy_labeler(lc),
            model=lc.model,
            cache=prep.cache,
            batch_size=max(lc.batch_size, len(sentences)),
            pause=0,
            tag="sec",
        )
        labels["llm"] = got
    except RuntimeError as e:
        log.info("   LLM skipped: %s", str(e)[:160])

    n = len(sentences)
    out = {
        "meta": {
            "created": runinfo.now(),
            "quick": quick,
            "llm": lc.model,
            "source": pinned["source"],
            "ticker": pinned["ticker"],
            "filing_date": pinned["filing_date"],
        },
        "refetch": refetch,
        "rows": [
            {
                "sentence": s,
                "mine": mine[i],
                **{k: v[i] for k, v in labels.items()},
                **{f"{k}_confidence": conf[k][i] for k in conf},
            }
            for i, s in enumerate(sentences)
        ],
        "matches": {
            k: int(sum(a == b for a, b in zip(v, mine, strict=True))) for k, v in labels.items()
        },
        "n": n,
        "notebook": reference.SEC,
    }
    runinfo.write_json(cfg.paths.report("sec"), out)
    log.info("   matches with the owner's labels: %s (of %d)", out["matches"], n)
    return out
