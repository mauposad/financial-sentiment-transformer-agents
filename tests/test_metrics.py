import numpy as np
import pytest

from finsent import metrics


def onehot(pred, conf=1.0):
    p = np.full((len(pred), 3), (1 - conf) / 2)
    p[np.arange(len(pred)), pred] = conf
    return p


def test_classification_report():
    y = np.array([0, 1, 1, 2, 2, 2])
    pred = np.array([1, 1, 1, 2, 2, 0])
    m = metrics.classification(y, onehot(pred))
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["per_class"]["negative"]["recall"] == 0.0
    assert m["per_class"]["positive"]["support"] == 3
    assert m["confusion"] == [[0, 1, 0], [0, 2, 0], [1, 0, 2]]
    assert metrics.classification(y, pred)["macro_f1"] == m["macro_f1"]


def test_majority_baseline_macro_f1_matches_the_notebook():
    y = np.array([0] * 121 + [1] * 575 + [2] * 272)
    m = metrics.classification(y, np.ones_like(y))
    assert m["accuracy"] == pytest.approx(0.594008, abs=1e-6)
    assert m["macro_f1"] == pytest.approx(0.248434, abs=1e-6)


def test_confidence_table_uses_the_notebook_bins():
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.1, 0.1, 0.8], [0.0, 0.0, 1.0]])
    y = np.array([0, 0, 2, 2])
    t = metrics.confidence_table(probs, y)
    assert [r["group"] for r in t] == ["below 0.6", "0.6 to 0.8", "0.8 and up"]
    assert [r["n"] for r in t] == [1, 1, 2]  # 0.6 and 0.8 fall in the upper group
    assert [r["accuracy"] for r in t] == [1.0, 0.0, 1.0]


def test_ece_and_reliability():
    y = np.array([0, 1, 2, 0])
    assert metrics.ece(onehot(y), y) == pytest.approx(0.0)
    wrong = onehot(np.array([1, 2, 0, 1]))
    assert metrics.ece(wrong, y) == pytest.approx(1.0)
    rel = metrics.reliability(onehot(y), y)
    assert sum(b["n"] for b in rel) == 4 and rel[-1]["accuracy"] == 1.0


def test_by_group():
    out = metrics.by_group([0, 1, 1, 2], [0, 1, 0, 2], [100, 100, 50, 50])
    assert out["100"]["accuracy"] == 1.0 and out["50"]["accuracy"] == 0.5


def test_summarize():
    s = metrics.summarize([0.7, 0.8, None])
    assert s["mean"] == pytest.approx(0.75) and s["std"] == pytest.approx(0.0707, abs=1e-4)
    assert metrics.summarize([])["mean"] is None


def test_paired_bootstrap():
    y = np.array([0, 1, 2] * 20)
    better = y.copy()
    worse = np.where(np.arange(60) % 4 == 0, (y + 1) % 3, y)
    out = metrics.paired_bootstrap(y, better, worse, n_boot=300)
    assert out["diff"] > 0 and out["lo"] > 0 and out["p_a_better"] > 0.95
    same = metrics.paired_bootstrap(y, y, y, n_boot=50)
    assert same["diff"] == 0 and same["lo"] == 0 == same["hi"]


def test_wilson():
    lo, hi = metrics.wilson(3, 3)
    assert 0.4 < lo < 0.5 and hi == 1.0
    assert metrics.wilson(0, 0) == (None, None)
