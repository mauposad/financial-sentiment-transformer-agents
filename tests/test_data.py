import numpy as np
import pandas as pd
import pytest

from finsent import CLASS_NAMES, data, text


def test_read_and_clean(phrasebank_dir):
    raw = data.read_phrasebank(phrasebank_dir / "all-data.csv")
    assert list(raw.columns) == ["sentiment", "sentence"]
    df = data.clean(raw)
    assert len(df) == len(raw) - 4  # the four duplicated sentences
    assert df["sentence"].is_unique
    assert set(df["label"]) == {0, 1, 2}
    assert (df["sentiment"].map(CLASS_NAMES.index) == df["label"]).all()


def test_validate_rejects_unknown_labels():
    df = pd.DataFrame({"sentiment": ["neutral", "bullish"], "sentence": ["a", "b"]})
    with pytest.raises(ValueError, match="bullish"):
        data.validate(df)


def test_split_is_stratified_disjoint_and_reproducible(phrasebank_dir):
    df = data.clean(data.read_phrasebank(phrasebank_dir / "all-data.csv"))
    train, test = data.split(df, 0.2, seed=2027)
    again, _ = data.split(df, 0.2, seed=2027)
    assert len(train) + len(test) == len(df)
    assert not set(train["sentence"]) & set(test["sentence"])
    assert train.index.equals(pd.RangeIndex(len(train)))
    pd.testing.assert_frame_equal(train, again)
    share = df["label"].value_counts(normalize=True)
    test_share = test["label"].value_counts(normalize=True)
    assert (share - test_share).abs().max() < 0.06


def test_agreement_levels(phrasebank_dir):
    level = data.read_agreement(phrasebank_dir)
    # fixture: stricter files keep every 2nd/3rd/4th line, and the strictest wins
    # (rows 10-19 are not among the duplicated sentences)
    for i in range(10, 20):
        want = 100 if i % 4 == 0 else 75 if i % 3 == 0 else 66 if i % 2 == 0 else 50
        assert level[i] == want, i
    raw = data.attach_agreement(data.read_phrasebank(phrasebank_dir / "all-data.csv"), level)
    assert set(raw["agreement"]) <= {50, 66, 75, 100}


def test_attach_agreement_checks_alignment(phrasebank_dir):
    raw = data.read_phrasebank(phrasebank_dir / "all-data.csv")
    level = data.read_agreement(phrasebank_dir)
    with pytest.raises(ValueError, match="row counts"):
        data.attach_agreement(raw.iloc[1:], level)
    shuffled = raw.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="not aligned"):
        data.attach_agreement(shuffled, level)


def test_load_splits_shapes(phrasebank_dir):
    s = data.load_splits(phrasebank_dir, 0.2, 0.2, seed=2027)
    assert len(s["train"]) + len(s["test"]) == len(s["all"])
    assert len(s["tr"]) + len(s["val"]) == len(s["train"])
    assert "agreement" in s["test"]


def test_download_is_a_noop_when_present(phrasebank_dir, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "kagglehub", None)  # importing it would fail
    assert data.download(phrasebank_dir) == phrasebank_dir / "all-data.csv"


def test_subsample_and_majority(phrasebank_dir):
    df = data.clean(data.read_phrasebank(phrasebank_dir / "all-data.csv"))
    sub = data.subsample(df, 60, seed=1)
    assert len(sub) == 60 and set(sub["label"]) == {0, 1, 2}
    assert data.subsample(df, None, seed=1) is df
    assert data.majority_class(np.array([1, 1, 2, 0, 1])) == 1


def test_encode_pads_and_truncates(tokenizer):
    ids = text.encode(tokenizer, ["the company rose .", "net " * 100], maxlen=16)
    assert ids.shape == (2, 16) and ids.dtype == np.int32
    assert ids[0, 0] == tokenizer.cls_token_id and ids[0, -1] == tokenizer.pad_token_id
    assert ids[1, -1] == tokenizer.sep_token_id  # truncated, still closed by [SEP]
    assert ids.max() < tokenizer.vocab_size


def test_token_lengths_are_untruncated(tokenizer):
    n = text.token_lengths(tokenizer, ["net " * 100])
    assert n[0] == 102


def test_polar_words_rank_class_markers(phrasebank_df):
    from finsent.pipeline.eda import polar_words

    df = data.clean(phrasebank_df)
    out = polar_words(df, k=5, min_count=2)
    neg = {w["word"] for w in out["negative"]}
    pos = {w["word"] for w in out["positive"]}
    assert neg & {"fell", "loss", "dropped", "weak", "cut"}
    assert pos & {"rose", "profit", "growth", "strong", "record"}
