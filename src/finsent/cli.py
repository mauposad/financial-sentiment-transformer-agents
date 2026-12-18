"""Command-line entry point.

finsent                    # run every core stage
finsent ingest train       # run selected stages
finsent all --quick        # smoke run: subsampled data, one epoch
finsent train --cache-dir /content/drive/MyDrive/finsent/cache   # resumable on Colab
finsent llm sec agent      # optional API stages (need the [llm] extra and GROQ_API_KEY)
"""

from __future__ import annotations

import argparse
import logging
import os
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# let TensorFlow share the GPU with PyTorch (the notebook's set_memory_growth)
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

from .config import DEFAULT_CONFIG, load_config  # noqa: E402
from .pipeline import EXTRA_STAGES, STAGES, run  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="finsent", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "stages",
        nargs="*",
        metavar="STAGE",
        help=f"stages to run, in order: all, {', '.join(STAGES)} (default: all)"
        + (f"; optional: {', '.join(EXTRA_STAGES)}" if EXTRA_STAGES else ""),
    )
    p.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--quick", action="store_true", help="smoke run: small data, one epoch")
    p.add_argument(
        "--cache-dir",
        type=Path,
        help="where finished fits and LLM replies are cached (e.g. Google Drive on Colab)",
    )
    args = p.parse_args(argv)
    unknown = set(args.stages) - {"all", *STAGES, *EXTRA_STAGES}
    if unknown:
        p.error(f"unknown stage(s): {', '.join(sorted(unknown))}")

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("finsent").setLevel(logging.INFO)
    for noisy in ("tensorflow", "transformers", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=FutureWarning)
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
    except ImportError:  # pragma: no cover
        pass
    if not args.stages or "all" in args.stages:
        stages = [*STAGES, *(s for s in args.stages if s in EXTRA_STAGES)]
    else:
        stages = args.stages
    cfg = load_config(args.config)
    if args.cache_dir:
        cfg = cfg.with_cache_dir(args.cache_dir)
    run(cfg, stages, quick=args.quick)


if __name__ == "__main__":
    main()
