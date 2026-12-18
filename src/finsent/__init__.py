"""Financial news sentiment with a small Transformer, FinBERT and an LLM, and an agent that
uses them as tools while poisoned tools try to fool it."""

__version__ = "0.1.0"

SEED = 2027

#: label order used everywhere (the dataset's 0 / 1 / 2)
CLASS_NAMES: tuple[str, ...] = ("negative", "neutral", "positive")
