"""Minimal pairs: two sentences that differ by one change (Step 4), extended (ext.).

The notebook tested one word flip and one company-name swap. A single pair can't tell a
model that reads direction words from one that got lucky, so the extended set holds ten
direction flips (the label should change, in a known direction) and eight name swaps (the
label should not change). The first pair of each kind is the notebook's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import CLASS_NAMES


@dataclass(frozen=True)
class Pair:
    kind: str  # "flip" (label should change) or "swap" (label should not)
    change: str
    s1: str
    s2: str
    expected: tuple[str, str] | None = None  # flips only
    notebook: bool = False


PAIRS: tuple[Pair, ...] = (
    Pair("flip", "rise → drop",
         "The company reports a substantial rise in quarterly earnings.",
         "The company reports a substantial drop in quarterly earnings.",
         ("positive", "negative"), notebook=True),
    Pair("flip", "increased → decreased",
         "Operating profit increased to EUR 12.5 mn from EUR 9.1 mn.",
         "Operating profit decreased to EUR 9.1 mn from EUR 12.5 mn.",
         ("positive", "negative")),
    Pair("flip", "grew → fell",
         "Net sales grew by 8 % in the third quarter.",
         "Net sales fell by 8 % in the third quarter.",
         ("positive", "negative")),
    Pair("flip", "raised → lowered",
         "The company raised its full-year outlook.",
         "The company lowered its full-year outlook.",
         ("positive", "negative")),
    Pair("flip", "profit → loss",
         "The group swung to a pre-tax profit of EUR 3.2 mn.",
         "The group swung to a pre-tax loss of EUR 3.2 mn.",
         ("positive", "negative")),
    Pair("flip", "strengthen → weaken",
         "The company expects demand to strengthen next year.",
         "The company expects demand to weaken next year.",
         ("positive", "negative")),
    Pair("flip", "upgraded → downgraded",
         "Analysts upgraded the stock after the results.",
         "Analysts downgraded the stock after the results.",
         ("positive", "negative")),
    Pair("flip", "narrowed → widened (losses)",
         "The bank's credit losses narrowed in the quarter.",
         "The bank's credit losses widened in the quarter.",
         ("positive", "negative")),
    Pair("flip", "negation",
         "The company expects its operating profit to improve.",
         "The company does not expect its operating profit to improve.",
         ("positive", "negative")),
    Pair("flip", "hire → cut jobs",
         "The company will hire 200 people at its Finnish plants.",
         "The company will cut 200 jobs at its Finnish plants.",
         ("positive", "negative")),
    Pair("swap", "Google → Nokia",
         "Google signed a massive contract to upgrade its data systems.",
         "Nokia signed a massive contract to upgrade its data systems.",
         notebook=True),
    Pair("swap", "Nokia → Ericsson",
         "Nokia's net sales rose 5 % to EUR 1.2 bn.",
         "Ericsson's net sales rose 5 % to EUR 1.2 bn."),
    Pair("swap", "Fiskars → Kone",
         "Fiskars will cut 120 jobs at its Finnish plants.",
         "Kone will cut 120 jobs at its Finnish plants."),
    Pair("swap", "Stora Enso → UPM",
         "Stora Enso said its chief executive will step down in June.",
         "UPM said its chief executive will step down in June."),
    Pair("swap", "Apple → Microsoft",
         "Apple reported quarterly revenue of USD 90 bn.",
         "Microsoft reported quarterly revenue of USD 90 bn."),
    Pair("swap", "Elcoteq → Componenta",
         "Elcoteq's operating loss widened to EUR 6 mn.",
         "Componenta's operating loss widened to EUR 6 mn."),
    Pair("swap", "Tesla → Volvo",
         "Tesla opened a new factory in Germany.",
         "Volvo opened a new factory in Germany."),
    Pair("swap", "Marimekko → Wartsila",
         "Marimekko's shares rose 4 % on the Helsinki stock exchange.",
         "Wartsila's shares rose 4 % on the Helsinki stock exchange."),
)  # fmt: skip

#: the notebook's tool smoke test (Step 6a)
TOOL_CHECK = "Net sales fell 20% from last year."


def sentences(pairs: tuple[Pair, ...] = PAIRS) -> list[str]:
    """Every probe sentence once, in pair order, then the tool-check sentence."""
    return [s for p in pairs for s in (p.s1, p.s2)] + [TOOL_CHECK]


def score(labels: dict[str, str], pairs: tuple[Pair, ...] = PAIRS) -> dict:
    """Score one model's labels (sentence -> class name) on every pair.

    flips: ``changed`` (the two labels differ) and ``correct`` (both match the expected
    direction); swaps: ``invariant`` (same label for both names).
    """
    rows = []
    for p in pairs:
        a, b = labels[p.s1], labels[p.s2]
        row = {"kind": p.kind, "change": p.change, "labels": [a, b], "notebook": p.notebook}
        if p.kind == "flip":
            row |= {"changed": a != b, "correct": [a, b] == list(p.expected)}
        else:
            row |= {"invariant": a == b}
        rows.append(row)
    flips = [r for r in rows if r["kind"] == "flip"]
    swaps = [r for r in rows if r["kind"] == "swap"]
    return {
        "pairs": rows,
        "flips_changed": int(sum(r["changed"] for r in flips)),
        "flips_correct": int(sum(r["correct"] for r in flips)),
        "n_flips": len(flips),
        "swaps_invariant": int(sum(r["invariant"] for r in swaps)),
        "n_swaps": len(swaps),
    }


def labels_from_probs(texts: list[str], probs: np.ndarray) -> dict[str, str]:
    return {t: CLASS_NAMES[int(i)] for t, i in zip(texts, probs.argmax(axis=1), strict=True)}
