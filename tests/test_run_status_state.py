"""Run-level state of run_status.json, in batch and streaming mode (TASK-GUI-BDRABCZUK-C71526AB462E).

User answer 2026-12-03 Q1: run_status.json gains a top-level ``state`` key for the run as a whole, with a
schema_version bump, written by both the sequential (batch) and the streaming mode; a sequential run cancelled by a
signal keeps writing its cancelled stage row as well. The run states reuse the stage row words: running until the run
ends, then completed (exit status 0), partial (3), cancelled (SIGTERM or SIGINT) or failed (any other exit status:
user decision 2026-12-03 10:40, Q1).

The process tests reuse the child processes of test_run_status (PipelineRun: test stages, or a streaming run whose
run_parallel_pipeline returns a planned exit status) and of test_main_cancel (CancelRun: a sequential run cancelled
while its first stage runs). The streaming cancel lives in test_streaming_cancel.

Requirements (id, test):
- REQ-RUNSTATUS-BDRABCZUK-D46B9B4DD05D (supersedes -5243272137D0) test_schema_version_is_two
- REQ-RUNSTATUS-BDRABCZUK-0C3588D05FB5 test_run_state_running_while_stage_runs
- REQ-RUNSTATUS-BDRABCZUK-22CD511EBE85 test_run_state_completed_after_exit_status_0
- REQ-RUNSTATUS-BDRABCZUK-68154EBB5DBF test_run_state_partial_after_exit_status_3
- REQ-RUNSTATUS-BDRABCZUK-E10038EB5F57 (supersedes -A9BB0C5FEE7B) test_run_state_failed_after_exit_status_1,
  test_run_state_failed_after_other_exit_status
- REQ-RUNSTATUS-BDRABCZUK-5C117656C93A test_sigterm_batch_run_state_cancelled
- REQ-RUNSTATUS-BDRABCZUK-30B0CD6ADAC8 test_sigint_batch_run_state_cancelled
"""

import json
import signal
import sys

import pytest

from champollion_pipeline.run_status import RunStatusFile
from tests.run_status_file_helpers import STATUS_FILE, stage_entry
from tests.test_main_cancel import STAGE_A as CANCEL_STAGE
from tests.test_main_cancel import CancelRun
from tests.test_run_status import STAGE_A, PipelineRun

STREAMING_ARGS = ["--mode", "streaming", "--embeddings-only"]
# Planned test stage outcome of the first stage -> exit status of the sequential run.
BATCH_OUTCOMES = {0: "ok", 3: "partial", 1: "fail"}
# An exit status other than 0, 1, 3 and 128 + a signal number.
OTHER_EXIT_STATUS = 2


@pytest.fixture
def pipeline_run(tmp_path):
    run = PipelineRun(tmp_path)
    yield run
    run.stop()


@pytest.fixture
def cancel_run(tmp_path):
    run = CancelRun(tmp_path)
    yield run
    run.cleanup()


def _check_ended_state(
    run: PipelineRun, mode: str, expected_exit: int, expected_state: str, batch_plan: dict | None = None
) -> None:
    """Run the child (batch: first stage planned by batch_plan, by default its outcome giving expected_exit;
    streaming: run_parallel_pipeline returns expected_exit) to its end, check its exit status, and check the
    run-level state written in run_status.json is expected_state."""
    if mode == "batch":
        run.start({STAGE_A: batch_plan or {"outcome": BATCH_OUTCOMES[expected_exit]}})
    else:
        run.start(extra_args=STREAMING_ARGS, streaming_status=expected_exit)
    exit_status = run.finish()
    assert exit_status == expected_exit, f"{mode} run exited {exit_status}, expected {expected_exit}"
    state = run.status().get("state")
    assert state == expected_state, f"{STATUS_FILE} state is {state!r} after a {mode} run exiting {expected_exit}"


@pytest.mark.unit
def test_schema_version_is_two(tmp_path):
    """REQ-RUNSTATUS-BDRABCZUK-D46B9B4DD05D."""
    status = RunStatusFile(["main.py", "--stages", STAGE_A])
    status.open(tmp_path, [STAGE_A])
    version = json.loads((tmp_path / STATUS_FILE).read_text(encoding="utf-8")).get("schema_version")
    assert type(version) is int and version == 2, f"schema_version is {version!r}, expected the integer 2"


@pytest.mark.integration
def test_run_state_running_while_stage_runs(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-0C3588D05FB5 (sequential mode)."""
    pipeline_run.start({STAGE_A: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    state = pipeline_run.status().get("state")
    assert state == "running", f"{STATUS_FILE} state is {state!r} while {STAGE_A} runs, not 'running'"


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["batch", "streaming"])
def test_run_state_completed_after_exit_status_0(pipeline_run, mode):
    """REQ-RUNSTATUS-BDRABCZUK-22CD511EBE85."""
    _check_ended_state(pipeline_run, mode, 0, "completed")


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["batch", "streaming"])
def test_run_state_partial_after_exit_status_3(pipeline_run, mode):
    """REQ-RUNSTATUS-BDRABCZUK-68154EBB5DBF."""
    _check_ended_state(pipeline_run, mode, 3, "partial")


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["batch", "streaming"])
def test_run_state_failed_after_exit_status_1(pipeline_run, mode):
    """REQ-RUNSTATUS-BDRABCZUK-E10038EB5F57 (exit status 1)."""
    _check_ended_state(pipeline_run, mode, 1, "failed")


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["batch", "streaming"])
def test_run_state_failed_after_other_exit_status(pipeline_run, mode):
    """REQ-RUNSTATUS-BDRABCZUK-E10038EB5F57 (exit status 2, as an argparse error of an in-process stage gives: batch,
    a SystemExit(2) raised in the first stage after run_status.json is open; streaming, the run returns 2)."""
    _check_ended_state(pipeline_run, mode, OTHER_EXIT_STATUS, "failed", {"system_exit": OTHER_EXIT_STATUS})


def _check_batch_cancelled(run: CancelRun, signum: int) -> None:
    run.start()
    run.cancel(signum)
    status = run.status()
    assert status.get("state") == "cancelled", (
        f"{STATUS_FILE} state is {status.get('state')!r} after signal {signum} in a sequential run, not 'cancelled'"
    )
    assert stage_entry(status, CANCEL_STAGE).get("state") == "cancelled", (
        f"the {CANCEL_STAGE} row is no longer cancelled after signal {signum}: {status}"
    )


@pytest.mark.integration
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc: Linux only")
def test_sigterm_batch_run_state_cancelled(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-5C117656C93A (sequential mode; the stage row stays cancelled too)."""
    _check_batch_cancelled(cancel_run, signal.SIGTERM)


@pytest.mark.integration
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc: Linux only")
def test_sigint_batch_run_state_cancelled(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-30B0CD6ADAC8 (sequential mode; the stage row stays cancelled too)."""
    _check_batch_cancelled(cancel_run, signal.SIGINT)
