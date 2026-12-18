.PHONY: install install-llm pipeline ingest eda train figures report llm sec agent quick test lint format clean

# CPU wheels keep a local install small; set TORCH_INDEX= to use PyPI's default (CUDA) build.
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu

install:          ## create .venv and install the package with dev extras
	uv venv --python 3.12
	uv pip install torch $(if $(TORCH_INDEX),--index-url $(TORCH_INDEX))
	uv pip install -e ".[dev]"

install-llm:      ## add the LLM / SEC / agent stages' dependencies (LangChain, MCP)
	uv pip install -e ".[dev,llm]"

pipeline:         ## run every core stage (GPU: ~15 min; fits are cached and resumable)
	uv run --no-sync finsent all

ingest eda train figures report:
	uv run --no-sync finsent $@

llm sec agent:    ## API stages (need install-llm and GROQ_API_KEY; see README)
	uv run --no-sync finsent $@

quick:            ## smoke run of the core stages (writes to reports/quick, docs/quick)
	uv run --no-sync finsent all --quick

test:             ## run the test suite
	uv run --no-sync pytest -q

lint:             ## ruff lint + format check
	uv run --no-sync ruff check src tests
	uv run --no-sync ruff format --check src tests

format:           ## auto-format and fix lint issues
	uv run --no-sync ruff format src tests
	uv run --no-sync ruff check --fix src tests

clean:            ## remove downloaded data, models and caches (keeps committed reports and docs)
	rm -rf data/raw models .pytest_cache .ruff_cache
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
