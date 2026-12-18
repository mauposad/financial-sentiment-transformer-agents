"""Stage ``ingest``: download the Financial PhraseBank (Kaggle copy + agreement files)."""

from __future__ import annotations

import logging

from .. import data
from ..config import PipelineConfig

log = logging.getLogger("finsent")


def run(cfg: PipelineConfig) -> None:
    csv = data.download(cfg.paths.raw_dir)
    raw = data.read_phrasebank(csv)
    log.info("   %d sentences, %d after de-duplication", len(raw), len(data.clean(raw)))
