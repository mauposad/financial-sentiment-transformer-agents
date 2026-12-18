"""Financial PhraseBank: download, load, clean, split, annotator agreement.

The study uses Kaggle's copy of the PhraseBank (``all-data.csv``: the 4,846 sentences on
which at least half of the annotators agreed). That download also ships the original
release's four agreement files (``Sentences_50Agree.txt`` ... ``Sentences_AllAgree.txt``);
they give each sentence the strongest level of annotator agreement it reached, which the
notebook never used.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import CLASS_NAMES

log = logging.getLogger("finsent")

KAGGLE_DATASET = "ankurzing/sentiment-analysis-for-financial-news"
CSV_NAME = "all-data.csv"
ENCODING = "ISO-8859-1"

#: agreement file suffix -> share of annotators who agreed (strongest first)
AGREEMENT_FILES: dict[str, int] = {"AllAgree": 100, "75Agree": 75, "66Agree": 66, "50Agree": 50}
AGREEMENT_LABELS: dict[int, str] = {100: "100%", 75: "75–99%", 66: "66–74%", 50: "50–65%"}


# ---- download ------------------------------------------------------------------------


def download(raw_dir: Path) -> Path:
    """Fetch the Kaggle dataset (no login needed) into ``raw_dir``; a no-op if present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    wanted = [CSV_NAME, *(f"Sentences_{k}.txt" for k in AGREEMENT_FILES)]
    if all((raw_dir / f).exists() for f in wanted):
        log.info("   data already in %s", raw_dir)
        return raw_dir / CSV_NAME
    import kagglehub

    src = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    shutil.copy(src / CSV_NAME, raw_dir / CSV_NAME)
    for f in wanted[1:]:
        shutil.copy(src / "FinancialPhraseBank" / f, raw_dir / f)
    for f in ("License.txt", "README.txt"):
        if (src / "FinancialPhraseBank" / f).exists():
            shutil.copy(src / "FinancialPhraseBank" / f, raw_dir / f"PhraseBank_{f}")
    log.info("   downloaded %s -> %s", KAGGLE_DATASET, raw_dir)
    return raw_dir / CSV_NAME


# ---- load and clean --------------------------------------------------------------------


def read_phrasebank(csv: Path) -> pd.DataFrame:
    """The raw CSV as the notebook read it: columns ``sentiment``, ``sentence``."""
    df = pd.read_csv(csv, header=None, names=["sentiment", "sentence"], encoding=ENCODING)
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    if list(df.columns[:2]) != ["sentiment", "sentence"]:
        raise ValueError(f"expected columns sentiment, sentence; got {list(df.columns)}")
    if df["sentence"].isna().any():
        raise ValueError("missing sentences")
    bad = set(df["sentiment"]) - set(CLASS_NAMES)
    if bad:
        raise ValueError(f"unknown sentiment labels: {sorted(bad)}")


def read_agreement(raw_dir: Path) -> pd.Series:
    """Agreement level (100/75/66/50) for each line of ``Sentences_50Agree.txt``, in file order.

    Each stricter file is a subset of the looser ones; a sentence's level is the strictest
    file it appears in.
    """

    def lines(name: str) -> list[tuple[str, str]]:
        text = (raw_dir / f"Sentences_{name}.txt").read_text(encoding=ENCODING)
        return [tuple(ln.rsplit("@", 1)) for ln in text.splitlines() if ln.strip()]

    base = lines("50Agree")
    level = pd.Series(50, index=range(len(base)), dtype=int)
    sentences = pd.Series([s for s, _ in base])
    for name, pct in sorted(AGREEMENT_FILES.items(), key=lambda kv: kv[1]):
        if pct == 50:
            continue
        found = {s for s, _ in lines(name)}
        level[sentences.isin(found)] = pct
    level.attrs["sentiment"] = [lab for _, lab in base]
    return level


def attach_agreement(raw: pd.DataFrame, level: pd.Series) -> pd.DataFrame:
    """Add an ``agreement`` column to the raw CSV rows.

    The CSV and ``Sentences_50Agree.txt`` hold the same rows in the same order, but ~2% of
    the sentences are spelled with different mojibake, so the join is by position, checked
    row by row on the label.
    """
    if len(raw) != len(level):
        raise ValueError(f"row counts differ: csv {len(raw)} vs agreement file {len(level)}")
    labels = level.attrs.get("sentiment")
    if labels is not None and list(raw["sentiment"]) != list(labels):
        raise ValueError("CSV and agreement file disagree on labels: rows are not aligned")
    out = raw.copy()
    out["agreement"] = level.to_numpy()
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """The notebook's cleaning: drop duplicate sentences, add the 0/1/2 ``label``."""
    out = df.drop_duplicates(subset=["sentence"]).copy()
    out["label"] = out["sentiment"].map(CLASS_NAMES.index).astype(int)
    return out


def split(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split exactly as the notebook drew it (both halves re-indexed from 0)."""
    a, b = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    return a.reset_index(drop=True), b.reset_index(drop=True)


def load_splits(raw_dir: Path, test_size: float, val_size: float, seed: int) -> dict:
    """``train`` / ``test`` (the notebook's Step 2) and ``tr`` / ``val`` (its Step 3)."""
    raw = read_phrasebank(raw_dir / CSV_NAME)
    if (raw_dir / "Sentences_50Agree.txt").exists():
        raw = attach_agreement(raw, read_agreement(raw_dir))
    df = clean(raw)
    train, test = split(df, test_size, seed)
    tr, val = split(train, val_size, seed)
    return {"all": df, "train": train, "test": test, "tr": tr, "val": val}


def subsample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """A stratified subsample of ``n`` rows (quick runs); everything when ``n`` is None."""
    if n is None or n >= len(df):
        return df
    keep, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return keep.sort_index().reset_index(drop=True)


def majority_class(y: np.ndarray) -> int:
    return int(np.bincount(np.asarray(y), minlength=len(CLASS_NAMES)).argmax())
