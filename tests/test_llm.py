import json

import pytest

from finsent import llm, sec
from finsent.experiments import Cache


@pytest.mark.parametrize(
    "msg, secs",
    [
        ("Rate limit reached ... Please try again in 7m12.5s. Visit", 432.5),
        ("Please try again in 2.3s.", 2.3),
        ("Please try again in 450ms.", 0.45),
        ("Please try again in 1h2m3s", 3723),
        ("no hint here", None),
    ],
)
def test_retry_after(msg, secs):
    assert llm.retry_after(msg) == (pytest.approx(secs) if secs is not None else None)


def test_call_with_retries_waits_then_succeeds():
    slept, attempts = [], []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("429 tokens per minute (TPM): Please try again in 4s")
        return "ok"

    assert llm.call_with_retries(flaky, sleep=slept.append) == "ok"
    assert slept == [5.0, 5.0]


def test_daily_limit_stops():
    def spent():
        raise RuntimeError("Rate limit on tokens per day (TPD). Please try again in 20m1s")

    with pytest.raises(llm.DailyLimitError):
        llm.call_with_retries(spent, sleep=lambda s: None)


def test_label_sentences_batches_and_caches(tmp_path, fake_labeler):
    sents = [f"Net sales rose {i} %." for i in range(25)] + ["The loss widened."]
    cache = Cache(tmp_path)
    kw = dict(model="m", cache=cache, batch_size=10, pause=0, sleep=lambda s: None)
    labels, rows = llm.label_sentences(sents, fake_labeler, **kw)
    assert len(labels) == 26 and labels[0] == "positive" and labels[-1] == "negative"
    assert [r["labels"] for r in rows] == [10, 10, 6] and len(fake_labeler.calls) == 3
    again, rows2 = llm.label_sentences(sents, fake_labeler, **kw)
    assert again == labels and len(fake_labeler.calls) == 3 and all(r["cached"] for r in rows2)
    cost = llm.per_sentence(rows, 26)
    assert cost["tokens_per_sentence"] == pytest.approx(40.0)


def test_short_reply_is_asked_again(tmp_path):
    replies = [(["neutral"], 5), (["neutral", "positive"], 9)]

    def labeler(prompt):
        return replies.pop(0)

    labels, rows = llm.label_sentences(["a", "b"], labeler, model="m", cache=Cache(tmp_path),
                                       batch_size=20, pause=0, sleep=lambda s: None)  # fmt: skip
    assert labels == ["neutral", "positive"] and rows[0]["tokens"] == 9


def test_missing_key_is_explained(monkeypatch):
    from finsent.config import LLMConfig

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.api_key(LLMConfig())


HTML = """<html><body>
<p>REDMOND, Wash. — October 28, 2026 — Contoso Corp. today announced results for the quarter
ended September 30, 2026, as compared to the corresponding period of last fiscal year:</p>
<ul><li>Revenue was $65.6 billion and increased 18% (up 17% in constant currency)</li>
<li>Operating income was $45.9 billion and increased 21% (up 22% in constant currency)</li></ul>
<table><tr><td>Revenue 65,585 increased 18% compared with the prior period</td></tr></table>
<p>The webcast will be available at 2:30 p.m. Pacific time on our investor relations site today.</p>
<p>Short 1 sentence.</p>
<div>Net income was $36.6 billion and increased 32% on a GAAP basis. Diluted earnings per share
was $4.92 and increased 32% on a GAAP basis this quarter.</div>
</body></html>"""


def test_extract_sentences_applies_the_notebook_filters():
    out = sec.extract_sentences(HTML)
    assert any(s.startswith("Revenue was $65.6 billion") for s in out)
    assert any(s.startswith("Diluted earnings") for s in out)  # split after "basis."
    assert not any("webcast" in s for s in out)  # boilerplate
    assert not any("65,585" in s for s in out)  # tables dropped
    assert not any(s.startswith("Short") for s in out)  # under 10 words
    assert len(out) == len(set(out))


def test_draw_is_reproducible():
    cands = [f"s{i}" for i in range(30)]
    assert sec.draw(cands, 10, 2027) == sec.draw(cands, 10, 2027)
    with pytest.raises(ValueError):
        sec.draw(cands[:5], 10)


def test_pinned_sec_sentences():
    from finsent.config import load_config

    d = sec.load_labeled(load_config().sec.labeled)
    assert len(d["sentences"]) == 10 and d["labels"].count("positive") == 7
    assert json.dumps(d)  # plain JSON
