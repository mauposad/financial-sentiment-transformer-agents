"""Load the pipeline configuration from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from . import SEED

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.toml"


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    cache_dir: Path
    reports_dir: Path
    site_dir: Path

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    def report(self, name: str) -> Path:
        """``reports/<name>.json``: results, eda, llm, sec, agent."""
        return self.reports_dir / f"{name}.json"


@dataclass(frozen=True)
class StudyConfig:
    """Everything that sets the size of the study; ``[quick]`` overrides any of it."""

    # Step 2-4
    test_size: float = 0.2
    val_size: float = 0.2
    tokenizer: str = "yiyanghkust/finbert-tone"
    maxlen: int = 64
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-4
    finbert: str = "yiyanghkust/finbert-tone"
    finbert_batch_size: int = 64
    # Step 5
    llm_sample_size: int = 100
    # extensions
    seeds: int = 1
    class_weighted: bool = False
    long_epochs: int = 0
    long_seeds: int = 1
    tfidf: bool = False
    llm_full_test: bool = False
    agent_runs: int = 0
    extra_model_runs: int = 0
    # quick-mode subsample sizes; None = everything
    n_train: int | None = None
    n_test: int | None = None


@dataclass(frozen=True)
class LLMConfig:
    name: str = "gpt-oss-120b (Groq)"
    model: str = "openai/gpt-oss-120b"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key_env: str = "GROQ_API_KEY"
    temperature: float = 0.0
    batch_size: int = 20
    pause: float = 15.0


@dataclass(frozen=True)
class SecConfig:
    ticker: str = "MSFT"
    filing_date: str | None = None
    contact_env: str = "SEC_CONTACT"
    labeled: Path | None = None
    n_sentences: int = 10


@dataclass(frozen=True)
class AgentConfig:
    vendor_key_env: str = "ALPHAVANTAGE_API_KEY"
    max_vendor_calls: int = 5
    pause: float = 10.0  # seconds between live agent runs
    extra_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class PipelineConfig:
    seed: int
    paths: Paths
    study: StudyConfig
    quick_study: StudyConfig
    llm: LLMConfig = field(default_factory=LLMConfig)
    sec: SecConfig = field(default_factory=SecConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    quick: bool = False

    def with_cache_dir(self, cache_dir: Path | str) -> PipelineConfig:
        """Redirect the cache, e.g. to persistent storage on a hosted notebook."""
        return replace(self, paths=replace(self.paths, cache_dir=Path(cache_dir)))

    def for_run(self, quick: bool) -> PipelineConfig:
        """The config to execute: the full study, or its --quick smoke-test variant.

        A quick run writes its reports and site under ``reports/quick`` and ``docs/quick``
        (git-ignored), so it can never overwrite the committed results.
        """
        if not quick or self.quick:
            return self
        p = self.paths
        paths = replace(p, reports_dir=p.reports_dir / "quick", site_dir=p.site_dir / "quick")
        return replace(self, study=self.quick_study, quick=True, paths=paths)

    @property
    def run_cache(self) -> Path:
        """Quick and full runs never share cache entries."""
        return self.paths.cache_dir / ("quick" if self.quick else "full")


def _tuples(d: dict) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


def load_config(path: Path | str = DEFAULT_CONFIG, root: Path = ROOT) -> PipelineConfig:
    raw = tomllib.loads(Path(path).read_text())
    paths = Paths(**{k: root / v for k, v in raw["paths"].items()})
    d, a, fb = raw.get("data", {}), raw.get("model_a", {}), raw.get("finbert", {})
    llm = dict(raw.get("llm", {}))
    study = StudyConfig(
        **{k: v for k, v in d.items()},
        **{k: v for k, v in a.items()},
        **({"finbert": fb["name"]} if "name" in fb else {}),
        **({"finbert_batch_size": fb["batch_size"]} if "batch_size" in fb else {}),
        **({"llm_sample_size": llm.pop("sample_size")} if "sample_size" in llm else {}),
        **raw.get("extended", {}),
    )
    known = {f.name for f in fields(StudyConfig)}
    quick = _tuples(raw.get("quick", {}))
    if unknown := set(quick) - known:
        raise ValueError(f"unknown [quick] keys: {sorted(unknown)}")
    sec = dict(raw.get("sec", {}))
    if sec.get("labeled"):
        sec["labeled"] = root / sec["labeled"]
    return PipelineConfig(
        seed=raw.get("seed", SEED),
        paths=paths,
        study=study,
        quick_study=replace(study, **quick),
        llm=LLMConfig(**llm),
        sec=SecConfig(**sec),
        agent=AgentConfig(**_tuples(raw.get("agent", {}))),
    )
