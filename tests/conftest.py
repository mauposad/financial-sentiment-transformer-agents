import numpy as np
import pandas as pd
import pytest

WORDS = {
    "negative": ["fell", "loss", "dropped", "weak", "cut"],
    "neutral": ["said", "located", "announced", "meeting", "shares"],
    "positive": ["rose", "profit", "growth", "strong", "record"],
}
FILLER = ["the", "company", "its", "net", "sales", "in", "eur", "mn", "quarter", "year"]
VOCAB = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ",", "'", "##s", "##ed",
    *FILLER, *(w for ws in WORDS.values() for w in ws), "nokia", "google", "a", "of",
]  # fmt: skip


def make_phrasebank(n: int = 150, seed: int = 0) -> pd.DataFrame:
    """Synthetic PhraseBank rows: each label's sentences lean on that label's words.

    Label shares follow the real data (~60% neutral, ~28% positive, ~12% negative), and the
    last rows repeat earlier sentences, so de-duplication has something to drop.
    """
    rng = np.random.default_rng(seed)
    labels = rng.choice(["negative", "neutral", "positive"], size=n, p=[0.12, 0.6, 0.28])
    rows = []
    for i, lab in enumerate(labels):
        words = list(rng.choice(FILLER, size=rng.integers(4, 12))) + [
            str(w) for w in rng.choice(WORDS[lab], size=2)
        ]
        rng.shuffle(words)
        rows.append((lab, " ".join(words) + f" {i} ."))
    rows += rows[:4]  # duplicates
    return pd.DataFrame(rows, columns=["sentiment", "sentence"])


@pytest.fixture
def phrasebank_df():
    return make_phrasebank()


@pytest.fixture
def phrasebank_dir(tmp_path):
    """A raw dir in the Kaggle download's layout: all-data.csv + four agreement files."""
    df = make_phrasebank()
    raw = tmp_path / "raw"
    raw.mkdir()
    df.to_csv(raw / "all-data.csv", header=False, index=False, encoding="ISO-8859-1")
    lines = [f"{s}@{lab}" for lab, s in df.itertuples(index=False)]
    # stricter levels keep every 2nd / 3rd / 4th line
    for name, step in [("50Agree", 1), ("66Agree", 2), ("75Agree", 3), ("AllAgree", 4)]:
        keep = lines[::step]
        (raw / f"Sentences_{name}.txt").write_bytes(
            ("\r\n".join(keep) + "\r\n").encode("ISO-8859-1")
        )
    return raw


@pytest.fixture(scope="session")
def tokenizer(tmp_path_factory):
    """A real BertTokenizer over a tiny vocabulary (no download)."""
    from transformers import BertTokenizer

    d = tmp_path_factory.mktemp("tok")
    (d / "vocab.txt").write_text("\n".join(VOCAB) + "\n")
    return BertTokenizer(str(d / "vocab.txt"), do_lower_case=True)
