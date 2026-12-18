import numpy as np

from finsent import experiments, text
from finsent.experiments import Cache


def test_cache_round_trip(tmp_path):
    c = Cache(tmp_path)
    k = Cache.key(a=1, b=[2, 3])
    assert c.get(k) is None
    c.put(k, {"x": 1}, {"p": np.eye(3)})
    meta, arrays = c.get(k)
    assert meta == {"x": 1} and np.array_equal(arrays["p"], np.eye(3))
    assert Cache(None).get(k) is None


def test_fingerprint_sees_content():
    a = np.arange(6)
    assert experiments.fingerprint(a) == experiments.fingerprint(a.copy())
    assert experiments.fingerprint(a) != experiments.fingerprint(a[::-1])
    assert experiments.fingerprint(["x", "y"]) != experiments.fingerprint(["y", "x"])


def test_cached_runs_once(tmp_path):
    calls = []

    def fn():
        calls.append(1)
        return {"v": 1}, {"p": np.ones(2)}

    c = Cache(tmp_path)
    a = experiments.cached(c, "thing", fn, name="x")
    b = experiments.cached(c, "thing", fn, name="x")
    assert len(calls) == 1 and not a.cached and b.cached
    assert b.meta["v"] == 1 and "seconds" in b.meta


def test_balanced_weights():
    w = experiments.balanced_weights(np.array([0, 1, 1, 1, 2, 2]))
    assert w[0] == 2.0 and w[1] == 6 / 9 and w[2] == 1.0


def test_fit_model_a_is_cached(tmp_path, tokenizer, phrasebank_df):
    df = phrasebank_df.head(60)
    x = text.encode(tokenizer, df["sentence"], maxlen=16)
    y = df["sentiment"].map(["negative", "neutral", "positive"].index).to_numpy()
    kw = dict(vocab_size=tokenizer.vocab_size, maxlen=16, epochs=1, batch_size=16,
              learning_rate=1e-3, seed=3, cache=Cache(tmp_path), tag="t")  # fmt: skip
    a = experiments.fit_model_a(x, y, {"test": x[:10]}, validation=(x, y), **kw,
                                save_weights=True)  # fmt: skip
    b = experiments.fit_model_a(x, y, {"test": x[:10]}, validation=(x, y), **kw,
                                save_weights=True)  # fmt: skip
    assert not a.cached and b.cached
    assert a.preds["test"].shape == (10, 3)
    np.testing.assert_allclose(a.preds["test"], b.preds["test"])
    assert set(a.meta["history"]) >= {"loss", "val_loss", "accuracy", "val_accuracy"}
    w = Cache(tmp_path).weights_path(a.key)
    m = experiments.load_model_a(w, tokenizer.vocab_size, 16)
    np.testing.assert_allclose(m.predict(x[:10], verbose=0), a.preds["test"], rtol=1e-4)
