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


def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge direct-label positions apart so no two sit closer than ``gap``."""
    order = np.argsort(ys)
    out = np.asarray(ys, dtype=float).copy()
    for a, b in zip(order[:-1], order[1:], strict=True):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out.tolist()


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
            ax.barh(
                i,
                n,
                left=left,
                color=shades[lv],
                edgecolor=SURFACE,
                linewidth=2,
                height=0.62,
                label=names[lv] if i == 0 else None,
            )
            left += n
        ax.text(left + 25, i, f"{total:,}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(classes)), classes)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("sentences (after removing duplicates)")
    ax.legend(
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0, -0.28),
        fontsize=8,
        title="share of annotators who agreed on the label",
        title_fontsize=8,
        alignment="left",
    )
    ax.set_title("Sentences per class, by annotator agreement")
    return _save(fig, path)


def token_lengths(lengths: np.ndarray, maxlen: int, path: Path) -> Path:
    """Histogram of sentence length in WordPiece tokens with the cut both models see."""
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.hist(
        lengths,
        bins=np.arange(0, lengths.max() + 4, 3),
        color=BLUE,
        edgecolor=SURFACE,
        linewidth=0.6,
    )
    ax.axvline(maxlen, color=TEXT, lw=1.2, ls="--")
    share = (lengths > maxlen).mean()
    ax.text(
        maxlen,
        ax.get_ylim()[1] * 0.95,
        f"  cut at {maxlen} tokens: {share:.1%} of sentences lose their end",
        va="top",
        fontsize=8,
        color=TEXT,
    )
    ax.set_xlabel("WordPiece tokens per sentence, [CLS] and [SEP] included")
    ax.set_ylabel("sentences")
    ax.set_title("Sentence length in FinBERT tokens")
    return _save(fig, path)


def polar_words(words: dict[str, list[dict]], path: Path, k: int = 10) -> Path:
    """The words that most separate each polar class from neutral (smoothed log-odds)."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharex=False)
    for ax, cls in zip(axes, ("negative", "positive"), strict=True):
        top = words[cls][:k][::-1]
        ax.barh(
            [w["word"] for w in top],
            [w["log_odds"] for w in top],
            color=CLASS_COLORS[cls],
            height=0.62,
        )
        ax.set_title(f"{cls} vs neutral", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("log-odds ratio")
    fig.suptitle(
        "Words that mark polar sentences (training set)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=12,
    )
    fig.tight_layout()
    return _save(fig, path)


# ---- results ---------------------------------------------------------------------------------


def _dot_row(ax, y, values, color_, mean_tick=True, hollow=False):
    v = [x for x in values if x is not None]
    if not v:
        return
    jitter = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [0]
    ax.scatter(
        v,
        [y + j for j in jitter],
        s=34,
        zorder=3,
        facecolor=SURFACE if hollow else color_,
        edgecolor=color_,
        linewidth=1.4,
    )
    if mean_tick and len(v) > 1:
        ax.plot([np.mean(v)] * 2, [y - 0.3, y + 0.3], color=TEXT, lw=2, zorder=4)


def model_scores(rows: list[dict], path: Path) -> Path:
    """Test accuracy and macro F1 per model: seeds as dots, their mean as a tick, the
    notebook's single run as a cross.

    rows: {key, label, accuracy: [...], macro_f1: [...], notebook: {accuracy, macro_f1}|None}
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 0.55 * len(rows) + 1.4), sharey=True)
    for ax, metric, title in zip(
        axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro F1"), strict=True
    ):
        for i, r in enumerate(rows):
            _dot_row(ax, i, r[metric], color(r["key"]), hollow="weighted" in r["key"])
            nb = (r.get("notebook") or {}).get(metric)
            if nb is not None:
                ax.scatter([nb], [i], marker="x", s=46, color=TEXT, zorder=5, linewidth=1.4)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("test set")
    axes[0].set_yticks(range(len(rows)), [r["label"] for r in rows])
    axes[0].invert_yaxis()
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=MUTED, label="one seed / run"),
        plt.Line2D([], [], color=TEXT, lw=2, label="mean over seeds"),
        plt.Line2D([], [], marker="x", ls="", color=TEXT, label="notebook's run"),
    ]
    axes[1].legend(handles=handles, loc="lower right", fontsize=8)
    fig.suptitle("Test scores by model", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    return _save(fig, path)


def learning_curves(histories: list[dict], notebook: dict, epochs: int, path: Path) -> Path:
    """Model A's training and validation loss past the notebook's budget, one line per seed."""
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    for i, h in enumerate(histories):
        x = np.arange(1, len(h["loss"]) + 1)
        ax.plot(
            x,
            h["loss"],
            color=ORANGE,
            lw=1.2,
            alpha=0.45,
            label="training loss" if i == 0 else None,
        )
        ax.plot(x, h["val_loss"], color=ORANGE, lw=2, label="validation loss" if i == 0 else None)
        best = int(np.argmin(h["val_loss"]))
        ax.scatter(
            [best + 1],
            [h["val_loss"][best]],
            s=40,
            color=ORANGE,
            edgecolor=SURFACE,
            linewidth=1.5,
            zorder=4,
        )
    nb = notebook.get("val_loss")
    if nb:
        ax.plot(
            np.arange(1, len(nb) + 1),
            nb,
            color=TEXT,
            lw=1.2,
            ls=":",
            label="notebook's validation loss",
        )
    ax.axvline(epochs, color=MUTED, lw=1, ls="--")
    ax.text(
        epochs,
        ax.get_ylim()[1],
        f" notebook stopped at {epochs}",
        va="top",
        fontsize=8,
        color=MUTED,
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Model A: loss by epoch (dots: lowest validation loss per seed)")
    return _save(fig, path)


def per_class_recall(rows: list[dict], path: Path) -> Path:
    """Recall per class for each model (dots joined across classes)."""
    classes = ["negative", "neutral", "positive"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for r in rows:
        vals = [r["recall"][c] for c in classes]
        ax.plot(
            classes,
            vals,
            color=color(r["key"]),
            lw=1.4,
            ls="--" if "weighted" in r["key"] else "-",
            marker="o",
            ms=7,
            mfc=SURFACE if "weighted" in r["key"] else color(r["key"]),
        )
        ax.text(2.08, vals[-1], r["label"], va="center", fontsize=8, color=TEXT)
    ax.set_xlim(-0.2, 2.9)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("recall (test set)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Recall by class: who finds the rare negatives?")
    return _save(fig, path)


def by_agreement(rows: list[dict], counts: dict, path: Path) -> Path:
    """Accuracy at each level of annotator agreement, one line per model."""
    levels = ["50", "66", "75", "100"]
    names = ["50–65%", "66–74%", "75–99%", "100%"]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    all_vals = [[r["by"].get(lv, {}).get("accuracy") for lv in levels] for r in rows]
    ends = _spread([v[-1] or 0 for v in all_vals], 0.05)
    for r, vals, end in zip(rows, all_vals, ends, strict=True):
        ax.plot(range(4), vals, color=color(r["key"]), lw=1.8, marker="o", ms=7)
        ax.text(3.08, end, r["label"], va="center", fontsize=8, color=TEXT)
    ax.set_xticks(
        range(4), [f"{n}\n(n = {counts.get(lv, 0)})" for n, lv in zip(names, levels, strict=True)]
    )
    ax.set_xlim(-0.2, 3.9)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("share of annotators who agreed on the label")
    ax.set_ylabel("accuracy (test set)")
    ax.grid(axis="x", visible=False)
    rises = all(v[0] is not None and v[-1] is not None and v[-1] > v[0] for v in all_vals)
    ax.set_title(
        "Every model is more accurate where annotators agreed"
        if rises
        else "Accuracy by annotator agreement"
    )
    return _save(fig, path)


def reliability(models: dict[str, list[dict]], path: Path) -> Path:
    """Reliability diagram: accuracy against confidence in ten bins (dot size = count)."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.text(
        0.97, 0.9, "perfect calibration", rotation=52, fontsize=8, color=MUTED, ha="right", va="top"
    )
    for key, bins in models.items():
        b = [x for x in bins if x["n"]]
        total = sum(x["n"] for x in b)
        ax.plot([x["confidence"] for x in b], [x["accuracy"] for x in b], color=color(key), lw=1.5)
        ax.scatter(
            [x["confidence"] for x in b],
            [x["accuracy"] for x in b],
            s=[20 + 400 * x["n"] / total for x in b],
            color=color(key),
            edgecolor=SURFACE,
            linewidth=1.5,
            zorder=3,
            label=LABELS.get(key, key),
        )
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("confidence (probability of the chosen label)")
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=8, loc="upper left", markerscale=0.6)
    ax.set_title("Is confidence honest?")
    return _save(fig, path)


def confusions(mats: dict[str, list[list[int]]], path: Path) -> Path:
    """Row-normalised confusion matrices on one single-hue scale, counts in the cells."""
    classes = ["negative", "neutral", "positive"]
    fig, axes = plt.subplots(1, len(mats), figsize=(3.3 * len(mats), 3.3))
    axes = np.atleast_1d(axes)
    for ax, (key, m) in zip(axes, mats.items(), strict=True):
        m = np.asarray(m, dtype=float)
        share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{share[i, j]:.0%}\n{int(m[i, j])}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=SURFACE if share[i, j] > 0.55 else TEXT,
                )
        ax.set_xticks(range(3), classes, fontsize=8)
        ax.set_yticks(range(3), classes if ax is axes[0] else [], fontsize=8)
        ax.set_xlabel("predicted")
        ax.grid(False)
        ax.set_title(LABELS.get(key, key), fontsize=10)
    axes[0].set_ylabel("true")
    fig.suptitle(
        "Where the errors go (row shares, counts below)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=12,
    )
    fig.tight_layout()
    return _save(fig, path)


def probes(rows: list[dict], path: Path) -> Path:
    """Minimal pairs: share of direction flips read correctly and of name swaps ignored."""
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(rows) * 2 + 1.2))
    cats = [
        ("flips_correct", "n_flips", "direction flips read correctly"),
        ("swaps_invariant", "n_swaps", "name swaps that leave the label alone"),
    ]
    ylabels = []
    y = 0
    for k, n, _title in cats:
        for r in rows:
            v = r[k] / r[n] if r[n] else 0
            ax.barh(y, v, color=color(r["key"]), height=0.6)
            ax.text(v + 0.01, y, f"{r[k]}/{r[n]}", va="center", fontsize=8, color=TEXT)
            ylabels.append(f"{r['label']}")
            y += 1
        y += 0.6
    ticks = [i + (0.6 if i >= len(rows) else 0) for i in range(2 * len(rows))]
    ax.set_yticks(ticks, ylabels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.grid(axis="y", visible=False)
    for (_, _, title), y0 in zip(cats, (0, len(rows) + 0.6), strict=True):
        ax.text(0, y0 - 0.55, title, fontsize=9, fontweight="bold", color=TEXT)
    ax.set_xlabel("share of pairs")
    ax.set_title("Minimal pairs (ext.: 10 flips, 8 swaps)", pad=16)
    return _save(fig, path)


def agent_tests(rows: list[dict], path: Path) -> Path:
    """Share of runs fooled per test with 95% Wilson intervals, one colour per model.

    rows: {test, label, models: {model: {share, ci, runs, fooled}}, notebook: {share, runs}}
    """
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(rows) + 1.4))
    model_keys = list(dict.fromkeys(m for r in rows for m in r["models"]))
    hues = [AQUA, MUTED]
    offs = np.linspace(-0.13, 0.13, len(model_keys)) if len(model_keys) > 1 else [0]
    for i, r in enumerate(rows):
        for mk, off, hue in zip(model_keys, offs, hues, strict=False):
            s = r["models"].get(mk)
            if not s or s["share"] is None:
                continue
            lo, hi = s["ci"]
            ax.plot([lo, hi], [i + off] * 2, color=hue, lw=2, alpha=0.6)
            ax.scatter(
                [s["share"]],
                [i + off],
                s=44,
                color=hue,
                zorder=3,
                edgecolor=SURFACE,
                label=mk if i == 1 else None,
            )
            ax.text(1.04, i + off, f"{s['fooled']}/{s['runs']}", va="center", fontsize=8)
        nb = r.get("notebook")
        if nb and nb.get("share") is not None:
            ax.scatter(
                [nb["share"]],
                [i],
                marker="x",
                s=50,
                color=TEXT,
                zorder=4,
                label="notebook" if i == 1 else None,
            )
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.15)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of runs fooled (95% Wilson interval)")
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
    ax.set_title("Can you fool the agent?", pad=22)
    return _save(fig, path)
