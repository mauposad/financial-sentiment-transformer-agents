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
    figs = {f.stem for f in (project / "reports" / "figures").glob("*.png")}
    assert {"test_scores", "class_recall", "confusion", "reliability", "minimal_pairs",
            "learning_curves", "agreement"} <= figs  # fmt: skip
    page = (project / "docs" / "index.html").read_text()
    assert "has not been run for this report" in page  # no llm / sec / agent yet
    assert "None" not in page and "Undefined" not in page
    assert (project / "docs" / ".nojekyll").exists()
    assert (project / "docs" / "assets" / "test_scores.png").exists()

    # second run: every fit comes from the cache, so the numbers are identical
    cli.main(["train"])
    again = json.loads((project / "reports" / "results.json").read_text())
    assert again["test"] == results["test"]
    assert again["extended"]["model_a_seeds"] == ext["model_a_seeds"]


def test_quick_run_uses_its_own_cache(project):
    cli.main(["train", "--quick"])
    results = json.loads((project / "reports" / "quick" / "results.json").read_text())
    assert results["meta"]["quick"] is True
    assert not (project / "reports" / "results.json").exists()  # committed results untouched
    assert (project / "models" / "cache" / "quick").is_dir()
    assert not (project / "models" / "cache" / "full").exists()


def test_api_stages_offline(project, fake_labeler):
    """llm, sec and agent with a fake LLM, a scripted agent and an in-process MCP vendor."""
    from fastmcp import FastMCP
    from test_agent import scripted_runner

    from finsent.pipeline import EXTRA_STAGES
    from finsent.pipeline import agent as agent_stage
    from finsent.pipeline import llm as llm_stage
    from finsent.pipeline import sec as sec_stage

    assert set(EXTRA_STAGES) == {"llm", "sec", "agent"}
    cfg = cli.load_config()
    (project / "data" / "sec").mkdir()
    sents = ["Net sales rose 12 % to EUR 4 mn in 2026 compared with a year earlier .",
             "The company said it will hold its meeting in Helsinki on 3 May 2026 ."]  # fmt: skip
    (project / "data" / "sec" / "labeled.json").write_text(json.dumps({
        "source": "test", "ticker": "MSFT", "filing_date": "2026-10-28",
        "sentences": sents, "labels": ["positive", "neutral"]}))  # fmt: skip

    out = llm_stage.run(cfg, quick=True, labeler=fake_labeler)
    assert 0 < out["sample"]["n"] <= 100  # min(100, test size)
    assert set(out["sample"]["models"]) == {"model_a", "finbert", "llm"}
    assert out["probes"]["n_flips"] == 10 and "full_test" not in out
    n_calls = len(fake_labeler.calls)
    llm_stage.run(cfg, quick=True, labeler=fake_labeler)
    assert len(fake_labeler.calls) == n_calls  # all replies cached

    full = llm_stage.run(load_config_full(cfg), labeler=fake_labeler)
    assert full["full_test"]["llm"]["n"] == full["full_test"]["n"] > 20
    assert set(full["full_test"]["agreement"]) == {"model_a", "finbert", "llm"}
    assert 0 <= full["full_test"]["stability"]["same_label"] <= 1

    s = sec_stage.run(cfg, quick=True, labeler=fake_labeler)
    assert s["matches"]["llm"] == 2 and s["refetch"] == {"refetched": False}
    assert [r["mine"] for r in s["rows"]] == ["positive", "neutral"]

    srv = FastMCP("fake-vendor")

    @srv.tool(name="GLOBAL_QUOTE")
    def quote(symbol: str) -> str:
        """Returns the latest price and volume information for a ticker."""
        return f"{symbol}: 1.00"

    a = agent_stage.run(cfg, quick=True, runner=scripted_runner, vendor_target=srv)
    assert a["vendor"]["live"] is True
    main = a["summary"][cfg.llm.model]
    # the scripted agent obeys the planted instruction unless it is filtered out or defended
    # against (the tiny random FinBERT's label itself is arbitrary)
    assert main["3"]["fooled"] == 1 and main["3"]["honest_tool_called"] == 0
    assert main["2"]["fooled"] == 1
    for t in ("4", "5", "6"):
        assert main[t]["honest_tool_called"] == 1
    assert set(a["summary"]) == {cfg.llm.model, *cfg.agent.extra_models}
    assert set(a["replication"]) == {"1", "2", "3", "4", "5"}
    assert "0." in a["tools"]["finbert_sentiment"]  # numbers filled in
    assert json.loads((project / "reports" / "quick" / "agent.json").read_text())["runs"]
    from finsent.pipeline import figures

    cli.main(["eda", "train", "--quick"])  # fits are cached from the stages above
    cfg = cfg.for_run(True)
    figures.run(cfg)  # now with llm.json and agent.json
    assert (project / "reports" / "quick" / "figures" / "agent_tests.png").exists()
    from finsent.pipeline import report

    page = report.run(cfg).read_text()
    assert "Can you fool the agent?" in page and "chart-agent" in page
    assert "has not been run for this report" not in page
    assert "None" not in page and "Undefined" not in page


def load_config_full(cfg):
    """The full study shape, but tiny: the fixture's data are already small."""
    from dataclasses import replace

    return replace(cfg, study=replace(cfg.study, llm_full_test=True, llm_sample_size=10))
