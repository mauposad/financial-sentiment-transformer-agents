import tomllib
from pathlib import Path

import finsent

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_matches_pyproject():
    with PYPROJECT.open("rb") as fh:
        meta = tomllib.load(fh)
    assert finsent.__version__ == meta["project"]["version"]


def test_class_names_are_in_label_order():
    assert finsent.CLASS_NAMES == ("negative", "neutral", "positive")
