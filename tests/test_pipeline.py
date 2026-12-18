import json

from finsent import cli
from finsent.pipeline import STAGES


def test_cli_rejects_unknown_stage(capsys):
    import pytest

    with pytest.raises(SystemExit):
        cli.main(["nope"])
    assert "unknown stage" in capsys.readouterr().err


def test_full_pipeline_offline_and_cached(project):
    cli.main(["all"])
    results = json.loads((project / "reports" / "results.json").read_text())
    assert set(STAGES) >= {"ingest", "eda", "train"}
    eda = json.loads((project / "reports" / "eda.json").read_text())
    assert eda["n_clean"] == eda["splits"]["train"] + eda["splits"]["test"]
    assert eda["tokenizer"]["fits_vocabulary"]
    for f in ("class_agreement", "token_lengths", "polar_words"):
        assert (project / "reports" / "figures" / "eda" / f"{f}.png").stat().st_size > 1000
    assert results["meta"]["quick"] is False
    assert {"baseline", "model_a", "finbert"} <= set(results["test"])
    assert results["test"]["model_a"]["params"] > 0
    assert len(results["validation"]["model_a"]["history"]["val_loss"]) == 2
    ext = results["extended"]
    assert {"model_a_seeds", "model_a_weighted", "long_curves", "tfidf", "agreement",
            "calibration", "errors", "paired"} <= set(ext)  # fmt: skip
    assert len(ext["long_curves"]["histories"][0]["val_loss"]) == 3
    assert {r["check"] for r in results["replication"]} >= {"n train", "FinBERT accuracy"}
    assert results["probes"]["finbert"]["n_flips"] == 10

    # second run: every fit comes from the cache, so the numbers are identical
    cli.main(["train"])
    again = json.loads((project / "reports" / "results.json").read_text())
    assert again["test"] == results["test"]
    assert again["extended"]["model_a_seeds"] == ext["model_a_seeds"]


def test_quick_run_uses_its_own_cache(project):
    cli.main(["train", "--quick"])
    results = json.loads((project / "reports" / "results.json").read_text())
    assert results["meta"]["quick"] is True
    assert (project / "models" / "cache" / "quick").is_dir()
    assert not (project / "models" / "cache" / "full").exists()
