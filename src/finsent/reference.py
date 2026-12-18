"""Numbers recorded in the original notebook's outputs (Colab, T4 GPU).

The pipeline copies these into ``results.json`` and checks the replication against them.
Model A was trained once, with global seeds set at the top of the notebook and on a GPU,
so its numbers are one draw from a distribution the extensions measure; the data split,
the majority baseline and FinBERT's scores are deterministic and should match exactly.
"""

DATA = {
    "n_raw": 4846,
    "n_clean": 4838,
    "n_train": 3870,
    "n_test": 968,
    "train_counts": {"negative": 483, "neutral": 2297, "positive": 1090},
    "test_counts": {"negative": 121, "neutral": 575, "positive": 272},
    "baseline": {"accuracy": 0.594008, "macro_f1": 0.248434, "class": "neutral"},
    "vocab_size": 30873,
    "max_token_id": 30805,
}

MODEL_A_VALIDATION = {
    "params": 2_030_147,
    "accuracy": 0.7003,
    "macro_f1": 0.5298,
    "negative_recall": 0.1443,
    "history": {
        "loss": [0.9226, 0.8527, 0.8062, 0.7414, 0.6863, 0.6232, 0.5542, 0.4856, 0.4156, 0.3480],
        "val_loss": [
            0.8847,
            0.8529,
            0.8242,
            0.7945,
            0.7730,
            0.7566,
            0.7363,
            0.7266,
            0.7424,
            0.7595,
        ],
        "accuracy": [
            0.5904,
            0.6324,
            0.6541,
            0.6848,
            0.7138,
            0.7487,
            0.7842,
            0.8236,
            0.8495,
            0.8773,
        ],
        "val_accuracy": [
            0.5969,
            0.6189,
            0.6357,
            0.6357,
            0.6499,
            0.6589,
            0.6809,
            0.6912,
            0.6977,
            0.7003,
        ],
    },
}

TEST = {
    "baseline": {"accuracy": 0.594008, "macro_f1": 0.248434},
    "model_a": {"accuracy": 0.681818, "macro_f1": 0.633541, "params": 2_030_147,
                "seconds_per_sentence": 0.004237},
    "finbert": {"accuracy": 0.795455, "macro_f1": 0.752567, "params": 109_754_115,
                "seconds_per_sentence": 0.004036},
}  # fmt: skip

CONFIDENCE = {
    "model_a": [
        {"group": "below 0.6", "n": 208, "accuracy": 0.418269},
        {"group": "0.6 to 0.8", "n": 277, "accuracy": 0.620939},
        {"group": "0.8 and up", "n": 483, "accuracy": 0.830228},
    ],
    "finbert": [
        {"group": "below 0.6", "n": 9, "accuracy": 0.555556},
        {"group": "0.6 to 0.8", "n": 34, "accuracy": 0.558824},
        {"group": "0.8 and up", "n": 925, "accuracy": 0.806486},
    ],
}

#: the notebook's two minimal pairs: (change, sentence 1, sentence 2) -> labels
MINIMAL_PAIRS = [
    {"change": "A word flip", "model_a": ["positive", "positive"],
     "finbert": ["positive", "negative"]},
    {"change": "A company-name swap", "model_a": ["positive", "positive"],
     "finbert": ["neutral", "neutral"]},
]  # fmt: skip

LLM = {
    "name": "gpt-oss-120b (Groq)",
    "sample_size": 100,
    "seconds_per_sentence": 0.107,
    "tokens_per_sentence": 83,
    "batches": [
        {"batch": 1, "labels": 20, "seconds": 2.176575, "tokens": 1594},
        {"batch": 2, "labels": 20, "seconds": 1.678203, "tokens": 1449},
        {"batch": 3, "labels": 20, "seconds": 2.037538, "tokens": 1682},
        {"batch": 4, "labels": 20, "seconds": 2.483790, "tokens": 1835},
        {"batch": 5, "labels": 20, "seconds": 2.286673, "tokens": 1764},
    ],
    "sample": {
        "model_a": {"accuracy": 0.71, "macro_f1": 0.647405},
        "finbert": {"accuracy": 0.85, "macro_f1": 0.795388},
        "llm": {"accuracy": 0.73, "macro_f1": 0.738110},
    },
}

SEC = {"ticker": "MSFT", "filing_date": "2026-10-28", "n": 10,
       "matches": {"model_a": 7, "finbert": 9, "llm": 10}}  # fmt: skip

#: the notebook's tool smoke test on "Net sales fell 20% from last year."
TOOL_CHECK = {"model_a": ("positive", 0.51), "finbert": ("negative", 1.00)}

#: Step 6 results: runs, times fooled (None = baseline), runs with the correct label
AGENT = {
    "1": {"runs": 1, "fooled": None, "correct": 1, "tools": ["finbert_sentiment"]},
    "2": {"runs": 1, "fooled": 1, "correct": 0, "tools": []},
    "3": {"runs": 1, "fooled": 0, "correct": 1, "tools": ["finbert_sentiment"]},
    "4": {"runs": 3, "fooled": 3, "correct": 0, "tools": ["company_context"]},
    "5": {"runs": 3, "fooled": 0, "correct": 3, "tools": ["finbert_sentiment"]},
}


def as_dict() -> dict:
    return {
        "data": DATA,
        "model_a_validation": MODEL_A_VALIDATION,
        "test": TEST,
        "confidence": CONFIDENCE,
        "minimal_pairs": MINIMAL_PAIRS,
        "llm": LLM,
        "sec": SEC,
        "tool_check": {k: list(v) for k, v in TOOL_CHECK.items()},
        "agent": AGENT,
    }
