import pytest

from finsent.config import DEFAULT_CONFIG, ROOT, load_config


def test_default_config_is_the_notebook_protocol():
    cfg = load_config()
    s = cfg.study
    assert cfg.seed == 2027
    assert (s.test_size, s.val_size, s.maxlen) == (0.2, 0.2, 64)
    assert (s.epochs, s.batch_size, s.learning_rate) == (10, 32, 1e-4)
    assert s.llm_sample_size == 100 and cfg.llm.batch_size == 20
    assert cfg.paths.cache_dir == ROOT / "models" / "cache"
    assert cfg.sec.labeled == ROOT / "data" / "sec" / "MSFT-2026-10-28.json"
    assert cfg.agent.extra_models == ("openai/gpt-oss-20b",)


def test_quick_overrides_only_sizes():
    cfg = load_config()
    q = cfg.for_run(quick=True)
    assert q.quick and q.study.epochs == 1 and q.study.n_train == 600
    assert q.study.learning_rate == cfg.study.learning_rate
    assert q.run_cache.name == "quick" and cfg.run_cache.name == "full"
    assert q.paths.reports_dir == cfg.paths.reports_dir / "quick"
    assert q.for_run(True) is q  # idempotent


def test_cache_dir_override(tmp_path):
    cfg = load_config().with_cache_dir(tmp_path)
    assert cfg.run_cache == tmp_path / "full"


def test_unknown_quick_key_is_rejected(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text(DEFAULT_CONFIG.read_text() + "\nnot_a_setting = 1\n")
    with pytest.raises(ValueError, match="not_a_setting"):
        load_config(bad)
