"""Model C: an LLM labeling numbered batches of sentences (Step 5).

The notebook's prompt, schema and batching, with every reply cached (one file per batch,
keyed by model and exact prompt), so a rerun costs no tokens and a run stopped by the free
tier's daily limit resumes the next day where it stopped.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from . import CLASS_NAMES
from .config import LLMConfig
from .experiments import Cache

log = logging.getLogger("finsent")

#: the annotators' instruction, as the notebook gave it to the LLM
PROMPT = (
    "You are labeling sentences from financial news. Judge each sentence from an investor's "
    "point of view: would this news push the company's stock price down (negative), leave it "
    "alone (neutral), or push it up (positive)? Return exactly {n} labels, in the same order "
    "as the sentences.\n\n{sentences}"
)


def numbered(texts: Sequence[str]) -> str:
    return "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))


class DailyLimitError(RuntimeError):
    """The provider's daily token budget is spent: rerun later, the cache keeps progress."""


@dataclass
class Reply:
    labels: list[str]
    seconds: float
    tokens: int


#: a labeler takes a prompt and returns (labels, total tokens)
Labeler = Callable[[str], tuple[list[str], int]]


def api_key(cfg: LLMConfig) -> str:
    key = os.environ.get(cfg.api_key_env, "").strip()
    if not key:
        raise RuntimeError(
            f"{cfg.api_key_env} is not set: export it (or add it to Colab Secrets) to run this "
            "stage. Results already in the cache are reused without it."
        )
    return key


def chat_model(cfg: LLMConfig, model: str | None = None):
    """The notebook's ``init_chat_model`` call: Groq through its OpenAI-compatible API."""
    from langchain.chat_models import init_chat_model

    return init_chat_model(
        model or cfg.model,
        model_provider="openai",
        base_url=cfg.base_url,
        api_key=api_key(cfg),
        temperature=cfg.temperature,
    )


def structured_labeler(llm) -> Labeler:
    """Schema-enforced labels (``method='json_schema'``), as in the notebook."""
    from typing import Literal

    from pydantic import BaseModel, Field

    class Labels(BaseModel):
        labels: list[Literal["negative", "neutral", "positive"]] = Field(
            description="One label per sentence, in the same order as the numbered sentences"
        )

    runnable = llm.with_structured_output(Labels, method="json_schema", include_raw=True)

    def label(prompt: str) -> tuple[list[str], int]:
        result = runnable.invoke(prompt)
        got = list(result["parsed"].labels) if result["parsed"] else []
        usage = getattr(result["raw"], "usage_metadata", None) or {}
        return got, int(usage.get("total_tokens", 0))

    return label


# ---- rate limits -----------------------------------------------------------------------------


def retry_after(message: str) -> float | None:
    """Seconds from a provider's "Please try again in 1m2.5s" message, if any."""
    m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?", message)
    if not m or not any(m.groups()):
        m2 = re.search(r"try again in ([\d.]+)ms", message)
        return float(m2.group(1)) / 1000 if m2 else None
    h, mnt, s = m.groups()
    return int(h or 0) * 3600 + int(mnt or 0) * 60 + float(s or 0)


def is_daily_limit(message: str) -> bool:
    return bool(re.search(r"per day|TPD|RPD|daily", message, re.I))


def call_with_retries(
    fn: Callable[[], object],
    *,
    attempts: int = 3,
    wait: float = 60.0,
    max_wait: float = 180.0,
    sleep: Callable[[float], None] = time.sleep,
):
    """Call ``fn``; on an error wait (the provider's hint, else ``wait``) and retry.

    A daily-limit error whose hint is longer than ``max_wait`` raises ``DailyLimitError``.
    """
    for attempt in range(attempts):
        try:
            return fn()
        except DailyLimitError:
            raise
        except Exception as e:  # noqa: BLE001 - provider errors have many types
            msg = str(e)
            hint = retry_after(msg)
            if is_daily_limit(msg) and (hint is None or hint > max_wait):
                raise DailyLimitError(f"daily limit reached: {msg[:200]}") from None
            if attempt == attempts - 1:
                raise
            delay = min(max_wait, hint + 1 if hint else wait)
            log.info("   %s: %s; waiting %.0fs", type(e).__name__, msg[:120], delay)
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


# ---- batch labeling ----------------------------------------------------------------------------


def label_sentences(
    sentences: Sequence[str],
    labeler: Labeler,
    *,
    model: str,
    cache: Cache,
    batch_size: int = 20,
    pause: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
    tag: str = "",
) -> tuple[list[str], list[dict]]:
    """Label ``sentences`` in numbered batches; returns labels and a per-batch log.

    A batch whose reply has the wrong number of labels is asked again (up to 3 times), as in
    the notebook. Only live calls wait ``pause`` seconds afterwards.
    """
    labels: list[str] = []
    log_rows: list[dict] = []
    n_batches = (len(sentences) + batch_size - 1) // batch_size
    for b in range(n_batches):
        batch = list(sentences[b * batch_size : (b + 1) * batch_size])
        prompt = PROMPT.format(n=len(batch), sentences=numbered(batch))
        key = Cache.key(kind="llm-labels", model=model, prompt=prompt, method="json_schema")
        hit = cache.get(key)
        if hit is not None:
            reply = Reply(**hit[0])
        else:
            reply = None
            for _ in range(3):
                t0 = time.perf_counter()
                got, tokens = call_with_retries(lambda p=prompt: labeler(p), sleep=sleep)
                reply = Reply(list(got), time.perf_counter() - t0, tokens)
                if len(got) == len(batch):
                    break
                log.info("   batch %d: got %d labels, asking again", b + 1, len(got))
                sleep(15)
            else:
                raise RuntimeError(f"batch {b + 1} keeps returning the wrong number of labels")
            cache.put(key, reply.__dict__)
            if b < n_batches - 1:
                sleep(pause)
        bad = set(reply.labels) - set(CLASS_NAMES)
        if bad:
            raise ValueError(f"unexpected labels {sorted(bad)}")
        labels += reply.labels
        log_rows.append(
            {
                "batch": b + 1,
                "labels": len(reply.labels),
                "seconds": reply.seconds,
                "tokens": reply.tokens,
                "cached": hit is not None,
            }
        )
        if hit is None:
            log.info(
                "   %s batch %d/%d: %d labels, %.1fs, %d tokens",
                tag or model,
                b + 1,
                n_batches,
                len(reply.labels),
                reply.seconds,
                reply.tokens,
            )
    return labels, log_rows


def per_sentence(log_rows: list[dict], n: int) -> dict:
    """Seconds and tokens per sentence, as the notebook computed them."""
    return {
        "seconds_per_sentence": sum(r["seconds"] for r in log_rows) / max(1, n),
        "tokens_per_sentence": sum(r["tokens"] for r in log_rows) / max(1, n),
    }


def lazy_labeler(cfg: LLMConfig, model: str | None = None) -> Labeler:
    """A labeler that connects on its first live call, so cached runs need no API key."""
    state: dict = {}

    def label(prompt: str) -> tuple[list[str], int]:
        if "fn" not in state:
            state["fn"] = structured_labeler(chat_model(cfg, model))
        return state["fn"](prompt)

    return label
