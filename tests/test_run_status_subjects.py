"""Per-subject progress in run_status.json: the optional subjects object of a stage row.

Task TASK-GUI-BDRABCZUK-0AE8F2785444.

A stage row may hold a subjects object (total, done, failed, skipped, updated_at) built from the subject counts
champollion-pipeline receives for that stage; a row without it means stage-level progress only. How the counts reach
champollion-pipeline from a stage is decided by design, so these tests hand the counts to the run's RunStatusFile and
read the run_status.json file it writes. schema_version is 2 (REQ-RUNSTATUS-BDRABCZUK-D46B9B4DD05D): the object is
an optional key of that schema.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

from champollion_pipeline.run_status import RunStatusFile

STATUS_FILE = "run_status.json"
STAGE_A = "run_cortical_tiles"
STAGE_B = "generate_champollion_config"
STAGE_C = "put_together_embeddings"
STAGES = (STAGE_A, STAGE_B, STAGE_C)
START = datetime(2026, 12, 1, 9, 0, 0, 123000).astimezone()


class SettableClock:
    """A clock returning the time last set, so a test knows the time of each write."""

    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


def _open_run(outputs: Path, clock: SettableClock) -> RunStatusFile:
    status = RunStatusFile(["champollion-pipeline", "--outputs-path", str(outputs)], clock=clock)
    status.open(outputs, STAGES)
    status.stage_started(STAGE_A)
    return status


def _row(outputs: Path, name: str) -> dict:
    document = json.loads((outputs / STATUS_FILE).read_text(encoding="utf-8"))
    return next(row for row in document["stages"] if row["name"] == name)


def test_received_counts_written_in_stage_row(tmp_path):
    clock = SettableClock()
    status = _open_run(tmp_path, clock)

    status.stage_subjects(STAGE_A, total=10, done=3, failed=1, skipped=2)

    subjects = _row(tmp_path, STAGE_A)["subjects"]
    counts = {key: subjects[key] for key in ("total", "done", "failed", "skipped")}
    assert counts == {"total": 10, "done": 3, "failed": 1, "skipped": 2}
    assert all(type(value) is int for value in counts.values())


def test_counts_rewritten_while_stage_runs(tmp_path):
    clock = SettableClock()
    status = _open_run(tmp_path, clock)
    status.stage_subjects(STAGE_A, total=10, done=3, failed=1, skipped=2)
    clock.advance(5)

    status.stage_subjects(STAGE_A, total=10, done=6, failed=1, skipped=2)

    row = _row(tmp_path, STAGE_A)
    assert row["state"] == "running"
    assert row["subjects"]["done"] == 6


def test_updated_at_is_time_counts_received(tmp_path):
    clock = SettableClock()
    status = _open_run(tmp_path, clock)
    received = clock.advance(7)

    status.stage_subjects(STAGE_A, total=4, done=1, failed=0, skipped=0)

    assert _row(tmp_path, STAGE_A)["subjects"]["updated_at"] == received.isoformat(timespec="milliseconds")


def test_stage_without_counts_has_no_subjects_key(tmp_path):
    clock = SettableClock()
    status = _open_run(tmp_path, clock)
    status.stage_subjects(STAGE_A, total=4, done=4, failed=0, skipped=0)
    status.stage_ended(STAGE_A, "completed", 0)
    status.stage_started(STAGE_B)
    status.stage_ended(STAGE_B, "completed", 0)

    status.finish(0)

    assert "subjects" not in _row(tmp_path, STAGE_B)
    assert "subjects" not in _row(tmp_path, STAGE_C)


def test_ended_stage_keeps_last_counts(tmp_path):
    clock = SettableClock()
    status = _open_run(tmp_path, clock)
    status.stage_subjects(STAGE_A, total=5, done=2, failed=0, skipped=0)
    last = clock.advance(3)
    status.stage_subjects(STAGE_A, total=5, done=4, failed=1, skipped=0)
    clock.advance(2)

    status.stage_ended(STAGE_A, "partial", 3)

    subjects = _row(tmp_path, STAGE_A)["subjects"]
    assert subjects == {
        "total": 5,
        "done": 4,
        "failed": 1,
        "skipped": 0,
        "updated_at": last.isoformat(timespec="milliseconds"),
    }


def test_schema_version_is_two_with_subjects(tmp_path):
    """REQ-RUNSTATUS-BDRABCZUK-D46B9B4DD05D (supersedes REQ-RUNSTATUS-BDRABCZUK-5243272137D0)."""
    clock = SettableClock()
    status = _open_run(tmp_path, clock)

    status.stage_subjects(STAGE_A, total=2, done=1, failed=0, skipped=0)

    document = json.loads((tmp_path / STATUS_FILE).read_text(encoding="utf-8"))
    assert "subjects" in _row(tmp_path, STAGE_A)
    assert document["schema_version"] == 2
