"""champollion-pipeline --plan in streaming mode: the scan listing of the former --dry-run.

TASK-PLANFLAG-BDRABCZUK-9236BA70A773.

USER DECISIONS 2026-12-16 (DEF-PLANFLAG-BDRABCZUK-7EF76A1BBD82): --plan is the one preview option. In sequential mode
it prints the JSON plan as before; in streaming mode it runs the streaming dry run (list the scans that would run,
process none, write no dataset config). --plan never asks the acquisition choice: it lists the undecided subject
folders, and with --auto shows the picks --auto makes.

- REQ-PLANFLAG-BDRABCZUK-DEE99538A81F: --plan in streaming mode calls run_parallel_pipeline once.
- REQ-PLANFLAG-BDRABCZUK-BF6285E5D3F8: --plan in streaming mode changes no file below the run's folders.
- REQ-PLANFLAG-BDRABCZUK-28E714183F93: without --auto, one OUTPUT record per undecided subject folder naming it and
  its acquisition folders.
- REQ-PLANFLAG-BDRABCZUK-1F255E46AC9B: with --auto, one OUTPUT record per undecided subject folder naming it and the
  first acquisition folder in natural order.
- REQ-PLANFLAG-BDRABCZUK-AD537DCD57AC: with --auto, no OUTPUT record names an undecided subject folder with an
  acquisition folder --auto leaves out.
- REQ-PLANFLAG-BDRABCZUK-F2C1101FD8B8: --plan in streaming mode reads nothing from standard input.

Harness: tests/main_input_autodetect_harness.py (fake standard streams, temporary working directory). The streaming
runner runs for real, its process pools replaced by thread pools and its per-scan worker, consumer, dataset config and
combine calls by fakes that refuse any call outside a dry run; so the listing may live in cli.py or in the runner.
The subject folders hold classic scans (``<subject>/t1mri/<acquisition>``), names only.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import champollion_pipeline.streaming.runner as streaming_runner
from champollion_pipeline.streaming.consumer import ConsumerResult, ConsumerStatus
from champollion_pipeline.streaming.worker import WorkerResult, WorkerStatus
from tests.acquisition_choice_fixtures import classic_tree
from tests.log_assertions import OUTPUT
from tests.main_input_autodetect_harness import (
    MORPHOLOGIST_6,
    _batch,
    _config,
    _exit_status,
    _main_module_under_test,
    _terminal,
)

pytestmark = pytest.mark.unit  # noqa: V107

PLAN_OPTION = "--plan"
AUTO_OPTION = "--auto"
STREAMING_MODE = "streaming"
UNDECIDED = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0",)}
ANSWERS = ("1", "1", "1")
CONFIGS_ROOT = "/synthetic/configs_root"
COMBINED_DIR = "/synthetic/combined"


class _ThreadPool(ThreadPoolExecutor):
    """Stand-in for the runner's ProcessPoolExecutor: threads in this process, the spawn context ignored."""

    def __init__(self, max_workers=None, mp_context=None, **kwargs) -> None:
        del mp_context
        super().__init__(max_workers=max(4, max_workers or 1), **kwargs)


def _fake_worker(scan, settings, dataset, *_args, **_kwargs) -> WorkerResult:
    assert settings.dry_run, f"scan {scan.path_prefix} processed under --plan (StreamingSettings.dry_run false)"
    del dataset
    return WorkerResult(scan, WorkerStatus.SKIPPED)


def _fake_consumer(settings, dataset, scans, producers_done, models_path) -> list[ConsumerResult]:
    assert settings.dry_run, "the consumer embedded scans under --plan (StreamingSettings.dry_run false)"
    del dataset, producers_done, models_path
    return [ConsumerResult(scan, ConsumerStatus.SKIPPED) for scan in sorted(set(scans))]


def _fake_dataset_config(settings, dataset) -> str:
    assert settings.dry_run, "the dataset config was generated under --plan (StreamingSettings.dry_run false)"
    del dataset
    return CONFIGS_ROOT


def _fake_combine(settings, dataset) -> str:
    assert settings.dry_run, "the embeddings were combined under --plan (StreamingSettings.dry_run false)"
    del dataset
    return COMBINED_DIR


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    module = _main_module_under_test(monkeypatch, tmp_path)

    def _refuse(*_args, **_kwargs):
        raise AssertionError("the sequential pipeline ran in streaming mode")

    monkeypatch.setattr(module.PipelineOrchestrator, "run", _refuse)
    return module


@pytest.fixture  # noqa: V103 - used by pytest.mark.usefixtures
def dry_runner(monkeypatch):
    """The real streaming runner with in-process fakes for its pools and its per-scan and per-run work."""
    monkeypatch.setattr(streaming_runner, "ProcessPoolExecutor", _ThreadPool)
    monkeypatch.setattr(streaming_runner, "run_scan_worker", _fake_worker)
    monkeypatch.setattr(streaming_runner, "run_consumer", _fake_consumer)
    monkeypatch.setattr(streaming_runner, "ensure_dataset_config", _fake_dataset_config)
    monkeypatch.setattr(streaming_runner, "run_combine", _fake_combine)
    return streaming_runner


class _RunnerRecorder:
    """Replaces run_parallel_pipeline: counts the calls, returns 0."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, *args, **kwargs) -> int:
        self.calls.append((args, kwargs))
        return 0


def _streaming_config(main_module, tmp_path: Path, acquisitions: dict[str, tuple[str, ...]]):
    """Streaming, embeddings-only configuration whose input is a dataset root of classic scans ``acquisitions``."""
    root = tmp_path / "morpho"
    classic_tree(root.joinpath(*MORPHOLOGIST_6), acquisitions)
    config = _config(main_module, tmp_path, root)
    config.mode = STREAMING_MODE  # noqa: V101
    config.dataset.embeddings_only = True  # noqa: V101
    return config


def _output_messages(pipeline_caplog) -> list[str]:
    return [record.getMessage() for record in pipeline_caplog.records if record.levelno == OUTPUT]


def _naming(messages: list[str], *texts: str) -> list[str]:
    return [message for message in messages if all(text in message for text in texts)]


def _tree_state(root: Path) -> dict[str, tuple[bool, int, int]]:
    """Every entry below ``root``: relative path -> (is a folder, size, modification time in ns)."""
    state = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        state[str(path.relative_to(root))] = (path.is_dir(), info.st_size, info.st_mtime_ns)
    return state


@pytest.mark.parametrize("acquisitions", [{"aa01": ("3TV0",)}, UNDECIDED], ids=["decided", "undecided"])
def test_plan_in_streaming_mode_calls_the_streaming_run_once(main_module, monkeypatch, tmp_path, acquisitions):
    """REQ-PLANFLAG-BDRABCZUK-DEE99538A81F: the streaming dry run starts once, an undecided subject folder included."""
    recorder = _RunnerRecorder()
    monkeypatch.setattr(streaming_runner, "run_parallel_pipeline", recorder)
    _batch(monkeypatch)
    status = _exit_status(main_module, monkeypatch, _streaming_config(main_module, tmp_path, acquisitions), PLAN_OPTION)
    assert len(recorder.calls) == 1, f"run_parallel_pipeline called {len(recorder.calls)} times (exit status {status})"


@pytest.mark.usefixtures("dry_runner")
def test_plan_in_streaming_mode_leaves_the_file_tree_unchanged(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """REQ-PLANFLAG-BDRABCZUK-BF6285E5D3F8: nothing created, changed or removed below the working directory, input,
    datasets root, outputs, logs (every one of them below tmp_path; the logs folder asked for with log_to_file).

    The scan listing must have run (one OUTPUT record naming the scan), else the check would hold vacuously.
    """
    config = _streaming_config(main_module, tmp_path, {"aa01": ("3TV0",)})
    config.log_to_file = True  # noqa: V101
    before = _tree_state(tmp_path)
    _batch(monkeypatch)
    status = _exit_status(main_module, monkeypatch, config, PLAN_OPTION)
    after = _tree_state(tmp_path)
    listed = _naming(_output_messages(pipeline_caplog), "aa01")
    assert listed, f"no scan listed under --plan in streaming mode (exit status {status})"
    assert after == before, {
        "created": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "changed": sorted(path for path in set(after) & set(before) if after[path] != before[path]),
    }


@pytest.mark.usefixtures("dry_runner")
def test_plan_in_streaming_mode_lists_undecided_subject_folders(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """REQ-PLANFLAG-BDRABCZUK-28E714183F93: aa01 keeps 3TV0 and 3TV1 with no choice: one OUTPUT record names aa01, 3TV0
    and 3TV1."""
    _batch(monkeypatch)
    _exit_status(main_module, monkeypatch, _streaming_config(main_module, tmp_path, UNDECIDED), PLAN_OPTION)
    messages = _output_messages(pipeline_caplog)
    hits = _naming(messages, "aa01", "3TV0", "3TV1")
    assert len(hits) == 1, f"{len(hits)} OUTPUT records name aa01, 3TV0 and 3TV1; OUTPUT records: {messages}"


@pytest.mark.usefixtures("dry_runner")
def test_plan_auto_in_streaming_mode_shows_the_acquisition_picks(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """REQ-PLANFLAG-BDRABCZUK-1F255E46AC9B: with --auto, an OUTPUT record names aa01 and its pick 3TV0."""
    _batch(monkeypatch)
    config = _streaming_config(main_module, tmp_path, UNDECIDED)
    _exit_status(main_module, monkeypatch, config, PLAN_OPTION, AUTO_OPTION)
    messages = _output_messages(pipeline_caplog)
    assert _naming(messages, "aa01", "3TV0"), f"no OUTPUT record names aa01 and 3TV0; OUTPUT records: {messages}"


@pytest.mark.usefixtures("dry_runner")
def test_plan_auto_in_streaming_mode_lists_no_acquisition_left_out(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """REQ-PLANFLAG-BDRABCZUK-AD537DCD57AC: with --auto, no OUTPUT record names aa01 with 3TV1, the folder --auto
    leaves out; the listing itself ran (a record names aa01)."""
    _batch(monkeypatch)
    config = _streaming_config(main_module, tmp_path, UNDECIDED)
    status = _exit_status(main_module, monkeypatch, config, PLAN_OPTION, AUTO_OPTION)
    messages = _output_messages(pipeline_caplog)
    assert _naming(messages, "aa01"), f"nothing listed for aa01 (exit status {status}); OUTPUT records: {messages}"
    left_out = _naming(messages, "aa01", "3TV1")
    assert not left_out, f"OUTPUT records name aa01 with 3TV1, which --auto leaves out: {left_out}"


def test_plan_in_streaming_mode_reads_nothing_from_standard_input(main_module, monkeypatch, tmp_path):
    """REQ-PLANFLAG-BDRABCZUK-F2C1101FD8B8: on a terminal with answers waiting, an undecided subject folder: no answer
    read, and the streaming dry run started (else the check would hold vacuously)."""
    recorder = _RunnerRecorder()
    monkeypatch.setattr(streaming_runner, "run_parallel_pipeline", recorder)
    terminal = _terminal(monkeypatch, *ANSWERS)
    status = _exit_status(main_module, monkeypatch, _streaming_config(main_module, tmp_path, UNDECIDED), PLAN_OPTION)
    assert len(recorder.calls) == 1, f"run_parallel_pipeline called {len(recorder.calls)} times (exit status {status})"
    assert terminal.stdin.reads == 0, f"--plan read {terminal.stdin.reads} answers from standard input"
