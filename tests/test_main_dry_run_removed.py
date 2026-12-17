"""champollion-pipeline --dry-run is removed: refused with exit status 2, naming --plan.

TASK-PLANFLAG-BDRABCZUK-9236BA70A773.

USER DECISIONS 2026-12-16 (DEF-PLANFLAG-BDRABCZUK-7EF76A1BBD82: colleagues passed --dry-run in sequential mode, where
it was silently ignored, and the pipeline ran): passing --dry-run exits with status 2 and an ERROR saying --plan
replaced it; nothing runs. The purge_subject and prune_failed_subjects commands keep their own --dry-run.

- REQ-PLANFLAG-BDRABCZUK-8D966727E0C8 (stakeholder): a preview option processes no scan, in either mode.
- REQ-PLANFLAG-BDRABCZUK-5133EB57199C: --dry-run: exit status 2, no pipeline stage run.
- REQ-PLANFLAG-BDRABCZUK-4730B2D03532: --dry-run: one ERROR record naming --dry-run and --plan.
- REQ-PLANFLAG-BDRABCZUK-13F34245E412: --dry-run: nothing created, changed or removed below the run's folders.

Harness: tests/main_input_autodetect_harness.py (fake standard streams, temporary working directory). The sequential
run is PipelineOrchestrator.run and the streaming run is run_parallel_pipeline, both replaced by recorders returning 0.
"""

import logging
from pathlib import Path

import pytest

import champollion_pipeline.streaming.runner as streaming_runner
from tests.acquisition_choice_fixtures import classic_tree
from tests.main_input_autodetect_harness import MORPHOLOGIST_6, _batch, _config, _exit_status, _main_module_under_test

pytestmark = pytest.mark.unit  # noqa: V107

DRY_RUN_OPTION = "--dry-run"
PLAN_OPTION = "--plan"
MODES = ("sequential", "streaming")


@pytest.fixture
def runs(monkeypatch, tmp_path):
    """main.py whose sequential and streaming runs are recorders: returns (module, list of the runs started)."""
    module = _main_module_under_test(monkeypatch, tmp_path)
    started: list[str] = []

    def _sequential(_self) -> int:
        started.append("sequential")
        return 0

    def _streaming(*_args, **_kwargs) -> int:
        started.append("streaming")
        return 0

    monkeypatch.setattr(module.PipelineOrchestrator, "run", _sequential)
    monkeypatch.setattr(streaming_runner, "run_parallel_pipeline", _streaming)
    return module, started


def _mode_config(main_module, tmp_path: Path, mode: str):
    """Configuration of ``mode`` whose input is a dataset root holding one classic scan."""
    root = tmp_path / "morpho"
    classic_tree(root.joinpath(*MORPHOLOGIST_6), {"aa01": ("3TV0",)})
    config = _config(main_module, tmp_path, root)
    config.mode = mode  # noqa: V101
    config.dataset.embeddings_only = mode == "streaming"  # noqa: V101
    return config


def _tree_state(root: Path) -> dict[str, tuple[bool, int, int]]:
    """Every entry below ``root``: relative path -> (is a folder, size, modification time in ns)."""
    state = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        state[str(path.relative_to(root))] = (path.is_dir(), info.st_size, info.st_mtime_ns)
    return state


@pytest.mark.parametrize("mode", MODES)
def test_dry_run_exits_2_without_running_a_stage(runs, monkeypatch, tmp_path, mode):
    """REQ-PLANFLAG-BDRABCZUK-5133EB57199C: exit status 2, neither the sequential nor the streaming run started."""
    module, started = runs
    _batch(monkeypatch)
    status = _exit_status(module, monkeypatch, _mode_config(module, tmp_path, mode), DRY_RUN_OPTION)
    assert started == [], f"--dry-run in {mode} mode started the {started} run (exit status {status})"
    assert status == 2, f"--dry-run in {mode} mode: exit status {status}, expected 2"


@pytest.mark.parametrize("mode", MODES)
def test_dry_run_error_names_plan(runs, monkeypatch, tmp_path, pipeline_caplog, mode):
    """REQ-PLANFLAG-BDRABCZUK-4730B2D03532: one ERROR record naming --dry-run and --plan."""
    module, _started = runs
    _batch(monkeypatch)
    _exit_status(module, monkeypatch, _mode_config(module, tmp_path, mode), DRY_RUN_OPTION)
    errors = [record.getMessage() for record in pipeline_caplog.records if record.levelno >= logging.ERROR]
    naming = [message for message in errors if DRY_RUN_OPTION in message and PLAN_OPTION in message]
    assert len(naming) == 1, f"{len(naming)} ERROR records name --dry-run and --plan; ERROR records: {errors}"


@pytest.mark.parametrize("mode", MODES)
def test_dry_run_leaves_the_file_tree_unchanged(runs, monkeypatch, tmp_path, mode):
    """REQ-PLANFLAG-BDRABCZUK-13F34245E412: nothing created, changed or removed below the working directory, input,
    datasets root, outputs, logs (every one of them below tmp_path; the logs folder asked for with log_to_file)."""
    module, _started = runs
    config = _mode_config(module, tmp_path, mode)
    config.log_to_file = True  # noqa: V101
    before = _tree_state(tmp_path)
    _batch(monkeypatch)
    _exit_status(module, monkeypatch, config, DRY_RUN_OPTION)
    after = _tree_state(tmp_path)
    assert after == before, {
        "created": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "changed": sorted(path for path in set(after) & set(before) if after[path] != before[path]),
    }
