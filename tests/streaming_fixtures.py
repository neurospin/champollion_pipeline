"""Builders for the synthetic StreamingSettings and DatasetConfig shared by the streaming tests, and the synthetic
stand-ins of a streaming run that a cancel test drives.

The builders are names only: nothing they return runs a stage. Used by test_streaming_worker, test_streaming_stages
and test_streaming_morphologist_qc (TASK-ARGDISC-BDRABCZUK-FF8024571CB5).

The stand-ins (TASK-GUI-BDRABCZUK-C71526AB462E, test_streaming_cancel) replace, in the runner module's namespace of a
champollion-pipeline child process, the model fetch (fetch_model_set), the dataset config (ensure_dataset_config),
the combine (run_combine) and the producer worker (run_scan_worker). scan_worker runs in a spawn pool process, so it
lives here, importable by that process, and reads its plan from the environment:

- PLAN_ENV: a JSON object: ``scans`` maps a subject to its outcome (``ok``, ``failed``, ``qc_skip`` or ``hold``),
  ``hold`` names the run step that blocks (``fetch``, ``config``, ``combine``, or none), ``tree`` starts a sleeping
  child and grandchild from the blocking step, ``trap`` makes every stand-in process catch every terminating signal
  but SIGKILL, ``crops`` maps each model region to its crop folder, ``masks`` is the run's masks version,
  ``marker`` makes a ``hold`` scan write its completion marker before it blocks (a producer worker stopped after the
  marker write, before its end).
- SIGNALS_ENV: the folder where a stand-in drops ``entered_<step>`` when it blocks, waits for ``release_<step>``,
  records its process as ``procs/<pid>`` (its start time inside), and drops ``caught_<pid>_<signal number>`` when it
  catches a signal.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from champollion_pipeline.config import DatasetConfig
from champollion_pipeline.file_indexer import ScanId
from champollion_pipeline.streaming.settings import StreamingSettings
from champollion_pipeline.streaming.stages import compute_scan_tiles_dir
from champollion_pipeline.streaming.worker import TILES_COMPLETE_MARKER, WorkerResult, WorkerStatus
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.morphologist_qc import REASON_MORPHOLOGIST_FAILED

PLAN_ENV = "STREAMING_CANCEL_PLAN"
SIGNALS_ENV = "STREAMING_CANCEL_SIGNALS"
PARTIAL_TILES_FILE = "partial_tiles.txt"
# Seconds a blocking stand-in waits for its release, and a tree process sleeps, when nothing ends it.
HOLD_SECONDS = 300
TREE_SECONDS = 600
TRAPPED = (
    signal.SIGTERM,
    signal.SIGINT,
    signal.SIGHUP,
    signal.SIGQUIT,
    signal.SIGUSR1,
    signal.SIGUSR2,
    signal.SIGALRM,
    signal.SIGABRT,
)
# Run by start_tree: a child that starts a grandchild in a new session; both record themselves, then sleep.
_TREE = "import sys; from tests.streaming_fixtures import run_tree_process; run_tree_process(sys.argv[1], sys.argv[2])"


def make_settings(tmp_path: Path, subjects_dir: Path) -> StreamingSettings:
    """Return a two-worker StreamingSettings reading <subjects_dir>, writing below tmp_path."""
    return StreamingSettings(
        subjects_dir=str(subjects_dir),
        output_dir=str(tmp_path / "out"),
        log_dir=str(tmp_path / "logs"),
        n_workers=2,
    )


def make_scan_settings(tmp_path: Path, scans: Iterable[ScanId]) -> StreamingSettings:
    """Create <tmp_path>/subjects/<path_prefix> for each scan; return the settings reading that folder."""
    subjects = tmp_path / "subjects"
    for scan in scans:
        (subjects / scan.path_prefix).mkdir(parents=True)
    return make_settings(tmp_path, subjects)


def make_dataset(tmp_path: Path, **extra: str) -> DatasetConfig:
    """Return a synthetic DatasetConfig with an empty morphologist folder; extra fields pass through."""
    morphologist = tmp_path / "morphologist"
    morphologist.mkdir()
    return DatasetConfig(
        name="synthetic",
        morphologist_graphs=str(morphologist),
        cortical_tiles_output=str(tmp_path / "derivatives"),
        **extra,
    )


# ====================== Stand-ins of a cancelled streaming run ======================


def read_plan() -> dict:
    """The plan of this run, from PLAN_ENV."""
    return json.loads(os.environ[PLAN_ENV])


def signals_dir() -> Path:
    """The signals folder of this run, from SIGNALS_ENV."""
    return Path(os.environ[SIGNALS_ENV])


def read_starttime(pid: int) -> str | None:
    """The start time (field 22 of /proc/<pid>/stat) of the process pid, or None when it is gone."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def record_process() -> None:
    """Write <signals>/procs/<pid> holding the start time of this process."""
    folder = signals_dir() / "procs"
    folder.mkdir(exist_ok=True)
    tmp = folder / f".{os.getpid()}.tmp"
    tmp.write_text(read_starttime(os.getpid()) or "")
    os.replace(tmp, folder / str(os.getpid()))


def _caught(signum: int, _frame) -> None:
    (signals_dir() / f"caught_{os.getpid()}_{signum}").touch()


def enter_stand_in(trap: bool) -> None:
    """Record this process and, with trap, catch every terminating signal but SIGKILL."""
    record_process()
    if trap:
        for signum in TRAPPED:
            signal.signal(signum, _caught)


def hold(step: str) -> None:
    """Drop entered_<step>, then wait for release_<step> (at most HOLD_SECONDS)."""
    signals = signals_dir()
    (signals / f"entered_{step}").touch()
    release = signals / f"release_{step}"
    deadline = time.monotonic() + HOLD_SECONDS
    while not release.exists() and time.monotonic() < deadline:
        time.sleep(0.02)


def run_tree_process(role: str, trap: str) -> None:  # noqa: V103 - run by a tree process (_TREE)
    """Body of a tree process: record, trap, start the grandchild (role child), mark ready, sleep."""
    enter_stand_in(trap == "trap")
    if role == "child":
        grandchild = subprocess.Popen(
            [sys.executable, "-c", _TREE, "grandchild", trap],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        procs = signals_dir() / "procs" / str(grandchild.pid)
        deadline = time.monotonic() + 60
        while not procs.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        (signals_dir() / f"tree_ready_{os.getpid()}").touch()
    time.sleep(TREE_SECONDS)


def start_tree(trap: bool) -> None:
    """Start a sleeping child that starts a sleeping grandchild in a new session; return once both recorded."""
    child = subprocess.Popen(
        [sys.executable, "-c", _TREE, "child", "trap" if trap else "plain"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ready = signals_dir() / f"tree_ready_{child.pid}"
    deadline = time.monotonic() + 60
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(0.02)


def _hold_step(step: str) -> None:
    """In the champollion-pipeline process: block at step when the plan says so, with a tree when asked."""
    plan = read_plan()
    if plan.get("hold") != step:
        return
    if plan.get("tree"):
        start_tree(bool(plan.get("trap")))
    hold(step)


def held_fetch_model_set(source: str, extract_to: str, *_rest, **_kwargs) -> tuple[str, dict]:  # noqa: V103 - set in the runner by the test_streaming_cancel driver
    """Stand-in of fetch_model_set: blocks when the plan holds ``fetch``; returns (source, {}).

    Accepts the real signature's keywords (``auto``) and ignores them."""
    _hold_step("fetch")
    return source, {}


def held_dataset_config(settings: StreamingSettings, _dataset: DatasetConfig) -> str:  # noqa: V103 - set in the runner by the test_streaming_cancel driver
    """Stand-in of ensure_dataset_config: blocks when the plan holds ``config``; returns a configs folder."""
    _hold_step("config")
    return settings.output_dir


def held_combine(settings: StreamingSettings, _dataset: DatasetConfig) -> str:  # noqa: V103 - set in the runner by the test_streaming_cancel driver
    """Stand-in of run_combine: blocks when the plan holds ``combine``; returns the combined folder."""
    _hold_step("combine")
    return settings.output_dir


def write_scan_inputs(dataset: DatasetConfig, scan: ScanId, plan: dict) -> None:
    """Write the scan's crops (one skeleton and subject list per planned region) and completion marker, as a
    producer worker does."""
    tiles = Path(compute_scan_tiles_dir(dataset.cortical_tiles_output, scan))
    crops = tiles / DERIVATIVES_FOLDER / "crops" / dataset.masks_version / "2mm"
    for region, crop in plan.get("crops", {}).items():
        side = "L" if region.endswith("_left") else "R"
        mask = crops / crop / "mask"
        mask.mkdir(parents=True, exist_ok=True)
        np.save(mask / f"{side}skeleton.npy", np.zeros((1, 4, 4, 4, 1)))
        (mask / f"{side}skeleton_subject.csv").write_text(f"Subject\n{scan.subject}\n")
    crops.mkdir(parents=True, exist_ok=True)
    (tiles / TILES_COMPLETE_MARKER).write_text(json.dumps({"masks_version": dataset.masks_version}))


def scan_worker(scan: ScanId, _settings: StreamingSettings, dataset: DatasetConfig) -> WorkerResult:  # noqa: V103 - set in the runner by the test_streaming_cancel driver
    """Stand-in of run_scan_worker, run in a producer pool process: the planned outcome of the scan."""
    plan = read_plan()
    enter_stand_in(bool(plan.get("trap")))
    outcome = plan["scans"][scan.subject]
    if outcome == "failed":
        return WorkerResult(scan, WorkerStatus.FAILED)
    if outcome == "qc_skip":
        return WorkerResult(scan, WorkerStatus.SKIPPED, REASON_MORPHOLOGIST_FAILED)
    if outcome == "hold":
        tiles = Path(compute_scan_tiles_dir(dataset.cortical_tiles_output, scan))
        crops = tiles / DERIVATIVES_FOLDER / "crops" / dataset.masks_version / "2mm"
        crops.mkdir(parents=True, exist_ok=True)
        (crops / PARTIAL_TILES_FILE).write_text("partial tiles of a scan stopped mid-run\n")
        if plan.get("marker"):
            (tiles / TILES_COMPLETE_MARKER).write_text(json.dumps({"masks_version": dataset.masks_version}))
        if plan.get("tree"):
            start_tree(bool(plan.get("trap")))
        hold(f"worker_{scan.subject}")
    write_scan_inputs(dataset, scan, plan)
    return WorkerResult(scan, WorkerStatus.OK)
