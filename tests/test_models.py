import numpy as np
import pytest

from finsent import baselines, models, text
from finsent.finbert import FinBERT, label_order

FINBERT_VOCAB = 30873  # yiyanghkust/finbert-tone's tokenizer


def test_model_a_matches_the_notebook_parameter_count():
    m = models.build_transformer(FINBERT_VOCAB)
    assert m.count_params() == 2_030_147
    assert m.output_shape == (None, 3)


def test_model_a_trains_one_step(tokenizer, phrasebank_df):
    df = phrasebank_df.head(64)
    x = text.encode(tokenizer, df["sentence"])
    y = df["sentiment"].map(["negative", "neutral", "positive"].index).to_numpy()
    models.set_seed(1)
    m = models.build_transformer(tokenizer.vocab_size)
    hist = m.fit(x, y, epochs=1, batch_size=32, verbose=0)
    assert np.isfinite(hist.history["loss"][0])
    p = m.predict(x[:5], verbose=0)
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=1e-5)


def test_set_seed_makes_builds_reproducible():
    models.set_seed(7)
    a = models.build_transformer(50, maxlen=8).get_weights()
    models.set_seed(7)
    b = models.build_transformer(50, maxlen=8).get_weights()
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_label_order_matches_the_notebook_reorder():
    # finbert-tone's head: 0 = Neutral, 1 = Positive, 2 = Negative
    assert label_order({0: "Neutral", 1: "Positive", 2: "Negative"}) == [2, 0, 1]
    with pytest.raises(ValueError):
        label_order({0: "bullish", 1: "bearish", 2: "neutral"})


def test_finbert_architecture_parameter_count():
    """BERT-base with FinBERT's vocabulary and a 3-way head = the notebook's 109,754,115."""
    from transformers import BertConfig, BertForSequenceClassification

    cfg = BertConfig(vocab_size=FINBERT_VOCAB, num_labels=3)
    assert sum(p.numel() for p in BertForSequenceClassification(cfg).parameters()) == 109_754_115


def test_finbert_wrapper_reorders_probabilities(tokenizer):
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    cfg = BertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=3,
        id2label={0: "Neutral", 1: "Positive", 2: "Negative"},
        label2id={"Neutral": 0, "Positive": 1, "Negative": 2},
    )
    torch.manual_seed(0)
    model = BertForSequenceClassification(cfg)
    fb = FinBERT(model, tokenizer, device=torch.device("cpu"), batch_size=2)
    texts = ["the company rose .", "net loss fell", "shares said"]
    p = fb.probs(texts)
    assert p.shape == (3, 3)
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=1e-5)
    raw = torch.softmax(model(**tokenizer(texts, padding=True, return_tensors="pt")).logits, -1)
    np.testing.assert_allclose(p, raw.detach().numpy()[:, [2, 0, 1]], rtol=1e-4, atol=1e-6)
    assert fb.probs([]).shape == (0, 3)


def test_baselines():
    y = np.array([1, 1, 2, 0, 1])
    p = baselines.majority_probs(y, 4)
    assert p.shape == (4, 3) and (p.argmax(1) == 1).all()
    texts = ["profit rose strongly", "loss widened sharply", "meeting held today"] * 10
    labels = np.array([2, 0, 1] * 10)
    clf = baselines.tfidf_logreg().fit(texts, labels)
    assert (clf.predict(texts) == labels).mean() == 1.0
