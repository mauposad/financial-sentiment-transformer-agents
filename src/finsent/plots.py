"""Matplotlib figures for the EDA and results stages (static PNGs, light theme).

Colors follow the entity, never its rank, and are the same in every figure: FinBERT blue,
Model A orange, the LLM aqua, non-neural baselines grey. Sentiment classes use the
diverging pair (negative red, neutral grey, positive blue) and appear only in figures with
no models in them. Text stays in neutral inks; series are direct-labelled.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#9c9c9c"
RED = "#ec4647"
BAND = "#f2f2f2"

#: one hue per model, used in every figure
COLORS = {
    "finbert": BLUE,
    "model_a": ORANGE,
    "model_a_weighted": ORANGE,
    "llm": AQUA,
    "tfidf": NEUTRAL,
    "tfidf_weighted": NEUTRAL,
    "baseline": NEUTRAL,
}
LABELS = {
    "finbert": "FinBERT",
    "model_a": "Model A",
    "model_a_weighted": "Model A, class-weighted (ext.)",
    "llm": "LLM",
    "tfidf": "TF-IDF + LR (ext.)",
    "tfidf_weighted": "TF-IDF + LR, weighted (ext.)",
    "baseline": "Majority class",
}
#: sentiment classes on the diverging pair
CLASS_COLORS = {"negative": RED, "neutral": NEUTRAL, "positive": BLUE}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "font.size": 10,
        "legend.frameon": False,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def color(key: str) -> str:
    return COLORS.get(key, NEUTRAL)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---- EDA ------------------------------------------------------------------------------------


def class_by_agreement(table: dict[str, dict[str, int]], path: Path) -> Path:
    """Horizontal stacked bars: sentences per class, split by annotator agreement."""
    classes = list(table)
    levels = ["100", "75", "66", "50"]
    names = {"100": "all agree", "75": "75–99%", "66": "66–74%", "50": "50–65%"}
    shades = {"100": "#3d3d3d", "75": "#6e6e6e", "66": "#a3a3a3", "50": "#d1d1d1"}
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    for i, c in enumerate(classes):
        left = 0
        total = sum(table[c].values())
        for lv in levels:
            n = table[c].get(lv, 0)
            ax.barh(i, n, left=left, color=shades[lv], edgecolor=SURFACE, linewidth=2,
                    height=0.62, label=names[lv] if i == 0 else None)  # fmt: skip
            left += n
        ax.text(left + 25, i, f"{total:,}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(classes)), classes)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("sentences (after removing duplicates)")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.28), fontsize=8,
              title="share of annotators who agreed on the label", title_fontsize=8,
              alignment="left")  # fmt: skip
    ax.set_title("Sentences per class, by annotator agreement")
    return _save(fig, path)


def token_lengths(lengths: np.ndarray, maxlen: int, path: Path) -> Path:
    """Histogram of sentence length in WordPiece tokens with the cut both models see."""
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.hist(lengths, bins=np.arange(0, lengths.max() + 4, 3), color=BLUE, edgecolor=SURFACE,
            linewidth=0.6)  # fmt: skip
    ax.axvline(maxlen, color=TEXT, lw=1.2, ls="--")
    share = (lengths > maxlen).mean()
    ax.text(maxlen, ax.get_ylim()[1] * 0.95, f"  cut at {maxlen} tokens: {share:.1%} of"
            " sentences lose their end", va="top", fontsize=8, color=TEXT)  # fmt: skip
    ax.set_xlabel("WordPiece tokens per sentence, [CLS] and [SEP] included")
    ax.set_ylabel("sentences")
    ax.set_title("Sentence length in FinBERT tokens")
    return _save(fig, path)


def polar_words(words: dict[str, list[dict]], path: Path, k: int = 10) -> Path:
    """The words that most separate each polar class from neutral (smoothed log-odds)."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharex=False)
    for ax, cls in zip(axes, ("negative", "positive"), strict=True):
        top = words[cls][:k][::-1]
        ax.barh([w["word"] for w in top], [w["log_odds"] for w in top],
                color=CLASS_COLORS[cls], height=0.62)  # fmt: skip
        ax.set_title(f"{cls} vs neutral", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("log-odds ratio")
    fig.suptitle("Words that mark polar sentences (training set)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)  # fmt: skip
    fig.tight_layout()
    return _save(fig, path)
