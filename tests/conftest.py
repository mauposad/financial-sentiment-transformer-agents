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


TINY_CONFIG = """
seed = 2027
[paths]
raw_dir = "data/raw"
cache_dir = "models/cache"
reports_dir = "reports"
site_dir = "docs"
[data]
test_size = 0.2
val_size = 0.2
tokenizer = "{tok}"
maxlen = 16
[model_a]
epochs = 2
batch_size = 16
learning_rate = 1e-3
[finbert]
name = "{finbert}"
batch_size = 8
[llm]
pause = 0
[agent]
pause = 0
[sec]
ticker = "MSFT"
labeled = "data/sec/labeled.json"
[extended]
seeds = 2
class_weighted = true
long_epochs = 3
long_seeds = 1
tfidf = true
[quick]
epochs = 1
seeds = 2
long_epochs = 2
"""


@pytest.fixture
def project(tmp_path, phrasebank_dir, tokenizer, monkeypatch):
    """A complete project root (config, synthetic data, tiny tokenizer and FinBERT) with
    ``load_config`` pointed at it, so ``cli.main`` runs offline."""
    from transformers import BertConfig, BertForSequenceClassification

    import finsent.cli
    import finsent.config

    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    phrasebank_dir.rename(root / "data" / "raw")
    tok_dir = root / "tok"
    tokenizer.save_pretrained(tok_dir)
    cfg = BertConfig(
        vocab_size=tokenizer.vocab_size, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, num_labels=3,
        id2label={0: "Neutral", 1: "Positive", 2: "Negative"},
        label2id={"Neutral": 0, "Positive": 1, "Negative": 2},
    )  # fmt: skip
    BertForSequenceClassification(cfg).save_pretrained(root / "finbert")
    (root / "configs").mkdir()
    path = root / "configs" / "pipeline.toml"
    path.write_text(TINY_CONFIG.format(tok=tok_dir, finbert=root / "finbert"))
    orig = finsent.config.load_config

    def load(p=path, root_dir=root):
        return orig(path, root=root)

    monkeypatch.setattr(finsent.cli, "load_config", load)
    return root


def keyword_label(sentence: str) -> str:
    s = sentence.lower()
    if any(w in s for w in WORDS["negative"] + ["drop", "decreased", "lowered", "not"]):
        return "negative"
    if any(w in s for w in WORDS["positive"] + ["rise", "increased", "raised", "grew"]):
        return "positive"
    return "neutral"


@pytest.fixture
def fake_labeler():
    """A labeler that reads the numbered prompt and labels each sentence by keywords."""
    import re

    calls = []

    def label(prompt: str):
        calls.append(prompt)
        lines = re.findall(r"^\d+\. (.*)$", prompt, flags=re.M)
        return [keyword_label(x) for x in lines], 40 * len(lines)

    label.calls = calls
    return label
