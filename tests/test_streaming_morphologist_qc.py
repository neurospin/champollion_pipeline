"""Tests for the Morphologist QC file qc/qc.tsv in a streaming run (stage 2 per scan).

Task TASK-ARGDISC-BDRABCZUK-FF8024571CB5: a streaming per-scan stage 2 runs RunCorticalTiles on a temporary
single-scan input folder. The dataset's <subjects_dir>/qc/qc.tsv must be visible there, so the stage 2 input QC
(TASK-ARGDISC-BDRABCZUK-06695FC08E7A, utils/morphologist_qc.py) leaves out a scan the file marks as failed, as in
batch mode; the worker then reports that scan SKIPPED instead of FAILED, with one WARNING record.

RunCorticalTiles never runs: it is replaced, in the stages module, by a stand-in that records what its input
folder holds and writes the scan's input_qc.tsv as RunCorticalTiles does. Every file is synthetic.

Requirements:
- REQ-ARGDISC-BDRABCZUK-A4A1D257E5E2 the per-scan input folder carries the dataset's qc/qc.tsv
- REQ-ARGDISC-BDRABCZUK-90C0675D5E4D a scan failed by the Morphologist QC is SKIPPED
- REQ-ARGDISC-BDRABCZUK-967DE7D206F1 one WARNING record for that scan
- REQ-ARGDISC-BDRABCZUK-BEF6FC8D9ECC a streaming run that skipped such a scan returns 3 (partial), like batch mode
  (user answer 2026-12-02 17:15); a FAILED scan still makes it return 1

The run_parallel_pipeline tests run the real run_scan_worker in a thread pool standing for the spawn process pool;
the models fetch, the dataset config, the consumer and combine are recording fakes in the runner module.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from champollion_pipeline.config import DatasetConfig
from champollion_pipeline.file_indexer import ScanId
from champollion_pipeline.streaming import runner, stages, worker
from champollion_pipeline.streaming.consumer import ConsumerResult, ConsumerStatus
from champollion_pipeline.streaming.settings import StreamingSettings
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import write_qc_tsv
from tests.morphologist_layout_fixtures import CLI_QC_COLUMNS
from tests.streaming_fixtures import make_dataset, make_scan_settings

STREAMING_LOGGERS = ("champollion_pipeline.streaming.stages", "champollion_pipeline.streaming.worker")
MASKS_VERSION = "synthetic_masks"
REASON = "morphologist_failed"

CLASSIC_SCAN = ScanId("subj01", "default_acquisition")
BIDS_SCAN = ScanId("sub-01", "ses-1_run-1", bids=True)
SCANS = pytest.mark.parametrize("scan", [CLASSIC_SCAN, BIDS_SCAN], ids=["classic", "bids"])
# Reason cells of the scan's one qc 0 record that hold morphologist_failed, alone or after another reason.
FAILED_REASONS = pytest.mark.parametrize(
    "reason",
    [REASON, f"missing_graph_L;{REASON}", f"excluded_by_sk_qc;{REASON}"],
    ids=["alone", "after_missing_graph", "after_sk_qc"],
)


class _TilesStandIn:
    """Stands for RunCorticalTiles: records <input>/qc/qc.tsv at run time, writes input_qc.tsv, returns a code."""

    def __init__(self, return_code: int = 0, input_qc_reason: str | None = None) -> None:
        self.return_code = return_code
        self.input_qc_reason = input_qc_reason
        self.argv: list[str] = []
        self.qc_text: str | None = None

    def script_class(self) -> type:
        stand_in = self

        class _Script:
            def parse_args(self, args: list[str] | None = None) -> None:
                stand_in.argv = list(args or [])

            def run(self) -> int:
                qc_path = os.path.join(stand_in.argv[0], "qc", "qc.tsv")
                if os.path.isfile(qc_path):
                    with open(qc_path, encoding="utf-8") as handle:
                        stand_in.qc_text = handle.read()
                if stand_in.input_qc_reason is not None:
                    rows = [{"participant_id": "synthetic", "qc": 0, "reason": stand_in.input_qc_reason}]
                    write_qc_tsv(os.path.join(stand_in.argv[1], DERIVATIVES_FOLDER, "input_qc.tsv"), rows)
                return stand_in.return_code

        return _Script


def _settings(tmp_path: Path) -> StreamingSettings:
    return make_scan_settings(tmp_path, (CLASSIC_SCAN, BIDS_SCAN))


def _dataset(tmp_path: Path) -> DatasetConfig:
    return make_dataset(tmp_path, masks_version=MASKS_VERSION)


def _write_dataset_qc(settings: StreamingSettings) -> str:
    """Write a synthetic <subjects_dir>/qc/qc.tsv marking both scans Bad; return its text."""
    rows = [
        CLI_QC_COLUMNS,
        (CLASSIC_SCAN.subject, CLASSIC_SCAN.acquisition, "Bad"),
        (BIDS_SCAN.subject, f"{BIDS_SCAN.subject}_{BIDS_SCAN.acquisition}", "Bad"),
    ]
    text = "".join("\t".join(row) + "\n" for row in rows)
    path = Path(settings.subjects_dir) / "qc" / "qc.tsv"
    path.parent.mkdir()
    path.write_text(text, encoding="utf-8")
    return text


@pytest.fixture
def streaming_records() -> list[logging.LogRecord]:
    """Records of the streaming stages and worker loggers, captured on each logger itself."""
    records: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _ListHandler(level=1)
    saved = []
    for name in STREAMING_LOGGERS:
        module_logger = logging.getLogger(name)
        saved.append((module_logger, module_logger.level))
        module_logger.addHandler(handler)
        module_logger.setLevel(1)
    yield records
    for module_logger, level in saved:
        module_logger.removeHandler(handler)
        module_logger.setLevel(level)


def _run_worker_on_failed_scan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scan: ScanId, reason: str
) -> worker.WorkerResult:
    """Run run_scan_worker on a scan whose stage 2 run fails its input QC with ``reason`` and returns 1."""
    settings, dataset = _settings(tmp_path), _dataset(tmp_path)
    _write_dataset_qc(settings)
    stand_in = _TilesStandIn(return_code=1, input_qc_reason=reason)
    monkeypatch.setattr(stages, "RunCorticalTiles", stand_in.script_class())
    monkeypatch.setattr(worker, "init_pipeline_process", lambda *args, **kwargs: logging.getLogger())
    return worker.run_scan_worker(scan, settings, dataset)


# --- REQ-ARGDISC-BDRABCZUK-A4A1D257E5E2 -------------------------------------------------------------


@SCANS
def test_tiles_input_holds_dataset_morphologist_qc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scan: ScanId
) -> None:
    settings, dataset = _settings(tmp_path), _dataset(tmp_path)
    expected = _write_dataset_qc(settings)
    stand_in = _TilesStandIn()
    monkeypatch.setattr(stages, "RunCorticalTiles", stand_in.script_class())
    stages.run_cortical_tiles_for_scan(scan, settings, dataset)
    assert stand_in.qc_text == expected


# --- REQ-ARGDISC-BDRABCZUK-90C0675D5E4D -------------------------------------------------------------


@SCANS
@FAILED_REASONS
def test_worker_skips_morphologist_failed_scan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scan: ScanId, reason: str
) -> None:
    result = _run_worker_on_failed_scan(monkeypatch, tmp_path, scan, reason)
    assert result.scan == scan
    assert result.status == worker.WorkerStatus.SKIPPED


# --- REQ-ARGDISC-BDRABCZUK-967DE7D206F1 -------------------------------------------------------------


@SCANS
@FAILED_REASONS
def test_worker_warns_morphologist_failed_scan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    streaming_records: list[logging.LogRecord],
    scan: ScanId,
    reason: str,
) -> None:
    result = _run_worker_on_failed_scan(monkeypatch, tmp_path, scan, reason)
    assert result.status == worker.WorkerStatus.SKIPPED  # precondition: this test is about the skip's record
    warnings = [r.getMessage() for r in streaming_records if r.levelno == logging.WARNING]
    naming = [text for text in warnings if scan.path_prefix in text and REASON in text]
    assert len(naming) == 1, warnings


# --- REQ-ARGDISC-BDRABCZUK-BEF6FC8D9ECC -------------------------------------------------------------

RUN_SCAN_OK = ScanId("subj01", "default_acquisition")
RUN_SCAN_OTHER = ScanId("subj02", "default_acquisition")
MODELS_SOURCE = "/synthetic/models_source"
WAIT = 10.0  # seconds the fake consumer waits for producers_done (never reached when the runner behaves)


class _PerScanTilesStandIn:
    """Stands for RunCorticalTiles in a whole streaming run; what it does depends on the scan's tiles directory.

    ``ok``: leaves the scan's 2mm crops directory and returns 0. ``morphologist_failed``: writes an input_qc.tsv whose
    one qc 0 record holds morphologist_failed and returns 1. ``failed``: writes nothing and returns 1.
    """

    def __init__(self, dataset: DatasetConfig, outcomes: dict[ScanId, str]) -> None:
        tiles_output = dataset.cortical_tiles_output
        self.outcomes = {stages.compute_scan_tiles_dir(tiles_output, s): o for s, o in outcomes.items()}

    def script_class(self) -> type:
        outcomes = self.outcomes

        class _Script:
            def parse_args(self, args: list[str] | None = None) -> None:
                self.argv = list(args or [])

            def run(self) -> int:
                tiles_dir = self.argv[1]
                outcome = outcomes[tiles_dir]
                if outcome == "ok":
                    os.makedirs(os.path.join(tiles_dir, DERIVATIVES_FOLDER, "crops", MASKS_VERSION, "2mm"))
                    return 0
                if outcome == REASON:
                    rows = [{"participant_id": "synthetic", "qc": 0, "reason": REASON}]
                    write_qc_tsv(os.path.join(tiles_dir, DERIVATIVES_FOLDER, "input_qc.tsv"), rows)
                return 1

        return _Script


class _ThreadPool(ThreadPoolExecutor):
    """Stands for the runner's spawn ProcessPoolExecutor: threads, so the stand-ins patched here apply."""

    def __init__(self, max_workers=None, mp_context=None, **kwargs) -> None:
        super().__init__(max_workers=max_workers)


def _fake_consumer(settings, dataset, scans, producers_done, models_path):
    """Stands for run_consumer: waits for producers_done, then OK for each scan with crops, else SKIPPED."""
    deadline = time.monotonic() + WAIT
    while not producers_done.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    results = []
    for scan in scans:
        tiles_dir = stages.compute_scan_tiles_dir(dataset.cortical_tiles_output, scan)
        has_crops = stages.find_scan_crops_root(tiles_dir, MASKS_VERSION) is not None
        results.append(ConsumerResult(scan, ConsumerStatus.OK if has_crops else ConsumerStatus.SKIPPED))
    return results


def _run_streaming(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcomes: dict[ScanId, str]) -> int:
    """Run run_parallel_pipeline on two classic scans whose stage 2 runs end as ``outcomes`` says."""
    subjects = tmp_path / "subjects"
    for scan in outcomes:
        (subjects / scan.path_prefix).mkdir(parents=True)
    settings = StreamingSettings(
        subjects_dir=str(subjects),
        output_dir=str(tmp_path / "out"),
        log_dir=str(tmp_path / "logs"),
        n_workers=1,
        poll_interval=0.01,
        worker_timeout=WAIT,
        consumer_stall_timeout=WAIT,
    )
    dataset = DatasetConfig(
        name="synthetic",
        datasets_root=str(tmp_path / "synthetic_ds"),
        cortical_tiles_output=str(tmp_path / "synthetic_ds" / "derivatives" / "cortical_tiles"),
        masks_version=MASKS_VERSION,
        embeddings_path="",
    )
    stand_in = _PerScanTilesStandIn(dataset, outcomes)
    monkeypatch.setattr(stages, "RunCorticalTiles", stand_in.script_class())
    monkeypatch.setattr(worker, "init_pipeline_process", lambda *args, **kwargs: logging.getLogger())
    monkeypatch.setattr(runner, "ProcessPoolExecutor", _ThreadPool)
    monkeypatch.setattr(runner, "run_consumer", _fake_consumer)
    monkeypatch.setattr(runner, "fetch_model_set", lambda *args, **kwargs: ("/synthetic/fetched", {}))
    monkeypatch.setattr(runner, "ensure_models_cache_dir", lambda path: path)
    monkeypatch.setattr(runner, "ensure_dataset_config", lambda settings, dataset: "/synthetic/configs")
    monkeypatch.setattr(runner, "run_combine", lambda settings, dataset: "/synthetic/combined")
    return runner.run_parallel_pipeline(settings, dataset, MODELS_SOURCE)


def test_streaming_run_with_morphologist_failed_scan_returns_3(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    code = _run_streaming(monkeypatch, tmp_path, {RUN_SCAN_OK: "ok", RUN_SCAN_OTHER: REASON})
    assert code == 3


def test_streaming_run_with_failed_scan_still_returns_1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    outcomes = {RUN_SCAN_OK: "ok", RUN_SCAN_OTHER: REASON, ScanId("subj03", "default_acquisition"): "failed"}
    assert _run_streaming(monkeypatch, tmp_path, outcomes) == 1
