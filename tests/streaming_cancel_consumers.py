"""Consumer stand-ins of a cancelled streaming run (TASK-GUI-BDRABCZUK-C71526AB462E, test_streaming_cancel).

Each replaces run_consumer in the runner module's namespace of a champollion-pipeline child process and runs in the
consumer's spawn pool process, so it lives in an importable module. Kept apart from streaming_fixtures because the
consumer module imports the embedding engine (torch): only the consumer process pays that import, never the
producer pool processes. The plan and the signals folder are those of streaming_fixtures.

- waiting_consumer: records its process, waits until producers_done is set, then reports every scan OK.
- consumer_with_held_engine: the real run_consumer, its EmbeddingEngine replaced by HeldEngine, whose first
  embed_crops call blocks at the step ``embed``: the scan is being embedded when the test sends its signal.
"""

from __future__ import annotations

import logging
import time

import pandas as pd

from champollion_pipeline.config import DatasetConfig
from champollion_pipeline.file_indexer import ScanId
from champollion_pipeline.streaming import consumer
from champollion_pipeline.streaming.consumer import ConsumerResult, ConsumerStatus
from champollion_pipeline.streaming.settings import StreamingSettings
from tests.streaming_fixtures import HOLD_SECONDS, enter_stand_in, hold, read_plan, signals_dir


def waiting_consumer(  # noqa: V103 - set in the runner by the test_streaming_cancel driver
    _settings: StreamingSettings, _dataset: DatasetConfig, scans: list[ScanId], producers_done, _models_path: str
) -> list[ConsumerResult]:
    """Stand-in of run_consumer: wait for producers_done (at most HOLD_SECONDS), then every scan OK."""
    enter_stand_in(bool(read_plan().get("trap")))
    (signals_dir() / "entered_consumer").touch()
    deadline = time.monotonic() + HOLD_SECONDS
    while not producers_done.is_set() and time.monotonic() < deadline:
        time.sleep(0.05)
    return [ConsumerResult(scan, ConsumerStatus.OK) for scan in sorted(set(scans))]


class HeldEngine:
    """Stand-in of EmbeddingEngine: one model per planned region; embed_crops blocks at the step ``embed``."""

    def __init__(self, _models_path: str, _device: object, *, epoch: int = 0, epochs: object = None) -> None:
        self._regions = sorted(read_plan().get("crops", {}))

    @property
    def regions(self) -> list[str]:
        return list(self._regions)

    @property
    def models(self) -> list[tuple[str, str]]:
        return [(region, "") for region in self._regions]

    def embed_crops(self, _region: str, _crops_2mm: str, model_id: str | None = None) -> pd.DataFrame:
        hold("embed")
        return pd.DataFrame([[0.5, 0.5]], columns=["dim1", "dim2"])


def consumer_with_held_engine(  # noqa: V103 - set in the runner by the test_streaming_cancel driver
    settings: StreamingSettings, dataset: DatasetConfig, scans: list[ScanId], producers_done, models_path: str
) -> list[ConsumerResult]:
    """The real run_consumer with HeldEngine and no process setup."""
    enter_stand_in(bool(read_plan().get("trap")))
    consumer.EmbeddingEngine = HeldEngine
    consumer.init_pipeline_process = logging.getLogger
    return consumer.run_consumer(settings, dataset, scans, producers_done, models_path)
