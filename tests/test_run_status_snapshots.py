"""The run_status.json row of snapshots stage 6 holds snapshot file counts (TASK-GUI-BDRABCZUK-862560C4AE24).

User answers 2026-12-03: stage 6 counts snapshot files, not subjects; its run_status.json row carries a snapshots
object with the keys of the subjects object (total, done, failed, skipped, updated_at) and no subjects object, like
stage 4's folds object. The counts travel through the stage progress file (progress.json in the stage output folder,
stage_progress.py).

No Anatomist and no fitted UMAP: the sulcal and tiles renders are stand-ins writing their files, the UMAP model load
returns a stand-in model. The tests run the real orchestrator loop (PipelineOrchestrator.run with a RunStatusFile)
over one generate_snapshots stage whose execute() runs the real GenerateSnapshots script. The progress.json tests
live in tests/test_generate_snapshots_file_progress.py.
"""

import json
from pathlib import Path
from unittest.mock import patch

from champollion_pipeline._stage_base import StageResult
from champollion_pipeline.cli import PipelineOrchestrator
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.generate_snapshots import GenerateSnapshots
from champollion_pipeline.run_status import RunStatusFile
from champollion_pipeline.stage_progress import read_progress
from tests.test_generate_snapshots import (
    _LOAD_UMAP_MODEL,
    _RENDER_SULCAL,
    _RENDER_TILES,
    _all_steps_args,
    _RecordingUmapModel,
)
from tests.test_run_status_folds import TickingClock, _NullIndexer, _OrchestratorStage

STAGE = "generate_snapshots"
COUNT_KEYS = ("total", "done", "failed", "skipped")
LOST = "sulcal_graph_left.png"


def _counts(total: int, done: int, failed: int, skipped: int) -> dict[str, int]:
    return {"total": total, "done": done, "failed": failed, "skipped": skipped}


def _write_render(path: str) -> str:
    """Write a non-empty snapshot file, except the LOST one."""
    if Path(path).name != LOST:
        Path(path).write_bytes(b"\x89PNG")
    return path


def _sulcal(graph_path, out, *args, **kwargs):
    return _write_render(out)


def _tiles(crops_dir, out, size, **kwargs):
    return [_write_render(out[: -len(".png")] + "_left.png")]


class _SnapshotsStage(_OrchestratorStage):
    """The generate_snapshots stage as the orchestrator sees it, running the real GenerateSnapshots script."""

    def __init__(self, args: list[str], output: Path) -> None:
        super().__init__(STAGE, output)
        self.args = args

    def execute(self) -> StageResult:
        script = GenerateSnapshots()
        script.parse_args(self.args)
        code = script.run()
        return StageResult(self.name, code == 0, "snapshot progress test stage", return_code=code)


def _run_snapshots_stage(tmp_path: Path) -> tuple[dict, Path, TickingClock]:
    """Run the orchestrator over the generate_snapshots stage (4 expected files, LOST lost); return its
    run_status.json row, its output folder and the clock."""
    args = _all_steps_args(str(tmp_path))
    out = tmp_path / "out"
    out.mkdir()
    outputs = tmp_path / "outputs"
    config = PipelineConfig(log_to_file=False, outputs_path=str(outputs), stages={STAGE: True})
    orchestrator = PipelineOrchestrator(config, indexer=_NullIndexer())
    orchestrator.stages = {STAGE: _SnapshotsStage(args, out)}
    clock = TickingClock()
    orchestrator.run_status = RunStatusFile(["champollion-pipeline", "--outputs-path", str(outputs)], clock=clock)
    with (
        patch(_RENDER_SULCAL, side_effect=_sulcal),
        patch(_RENDER_TILES, side_effect=_tiles),
        patch(_LOAD_UMAP_MODEL, return_value=_RecordingUmapModel()),
    ):
        orchestrator.run()
    document = json.loads((outputs / "run_status.json").read_text(encoding="utf-8"))
    row = next(row for row in document["stages"] if row["name"] == STAGE)
    return row, out, clock


def test_snapshots_row_holds_file_counts(tmp_path):
    """REQ-RUNSTATUS-BDRABCZUK-757E74A486D0."""
    row, _, _ = _run_snapshots_stage(tmp_path)

    assert "snapshots" in row, f"no snapshots object in the {STAGE} row: {sorted(row)}"
    counts = {key: row["snapshots"][key] for key in COUNT_KEYS}
    assert counts == _counts(4, 3, 1, 0)
    assert all(type(value) is int for value in counts.values())


def test_snapshot_counts_updated_at_is_time_received(tmp_path):
    """REQ-RUNSTATUS-BDRABCZUK-B71510ADE16E."""
    row, _, clock = _run_snapshots_stage(tmp_path)

    assert "snapshots" in row, f"no snapshots object in the {STAGE} row: {sorted(row)}"
    updated_at = row["snapshots"]["updated_at"]
    assert updated_at in {moment.isoformat(timespec="milliseconds") for moment in clock.moments}
    assert row["started_at"] < updated_at <= row["ended_at"]


def test_snapshots_row_holds_no_subjects_key(tmp_path):
    """REQ-RUNSTATUS-BDRABCZUK-19CEE476E47D."""
    row, out, _ = _run_snapshots_stage(tmp_path)

    assert read_progress(out) is not None, "stage 6 reported no snapshot counts in its progress.json"
    assert "subjects" not in row
