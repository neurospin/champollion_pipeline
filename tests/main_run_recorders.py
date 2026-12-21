"""Shared helpers of the tests that pass a refused option to main.py and check that no run starts.

Used by tests/test_main_dry_run_removed.py (--dry-run, TASK-PLANFLAG-BDRABCZUK-9236BA70A773) and
tests/test_sulcal_recognition_option.py (--enable-sulcal-recognition, TASK-SULCALREC-BDRABCZUK-9971B14A684C).
The sequential run is PipelineOrchestrator.run and the streaming run is run_parallel_pipeline, both replaced by
recorders returning 0 (harness: tests/main_input_autodetect_harness.py).
"""

import champollion_pipeline.streaming.runner as streaming_runner
from tests.main_input_autodetect_harness import _batch, _exit_status, _main_module_under_test

MODES = ("sequential", "streaming")


def recorded_runs(monkeypatch, tmp_path):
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


def in_mode(config, mode: str):
    """``config`` set to run in ``mode``: a streaming run is an embeddings-only run."""
    config.mode = mode  # noqa: V101
    config.dataset.embeddings_only = mode == "streaming"  # noqa: V101
    return config


def batch_exit_status(module, monkeypatch, config, option: str) -> int:
    """Exit status of a batch (no terminal) main.py run of ``config`` with ``option`` on its command line."""
    _batch(monkeypatch)
    return _exit_status(module, monkeypatch, config, option)
