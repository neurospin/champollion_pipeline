"""The run_status.json row of embeddings stage 4 holds fold counts (TASK-GUI-BDRABCZUK-3420834C67DB).

User decision 2026-12-01 (GUI design): stage 4's run_status.json row carries a folds object with the keys of the
subjects object (total, done, failed, skipped, updated_at) and no subjects object. The counts travel through the stage
progress file (progress.json in the stage output folder, stage_progress.py).

No model, no data and no evaluate.py run: execute_command is replaced by a fake returning a scripted exit code per
model. The tests run the real orchestrator loop (PipelineOrchestrator.run with a RunStatusFile) over one
generate_embeddings stage whose execute() runs the real per-model loop of GenerateEmbeddings.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

from champollion_pipeline._stage_base import StageResult
from champollion_pipeline.cli import PipelineOrchestrator
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.generate_embeddings import GenerateEmbeddings
from champollion_pipeline.run_status import RunStatusFile
from champollion_pipeline.stage_progress import read_progress
from tests.test_generate_embeddings_any_failure import FakeEvaluate, make_models, make_script

STAGE = "generate_embeddings"
COUNT_KEYS = ("total", "done", "failed", "skipped")
# Evaluated in this (sorted) order.
REGIONS = ["Aaa_left", "Bbb_left", "Ccc_right", "Ddd_right"]
START = datetime(2026, 12, 3, 9, 0, 0, 250000).astimezone()


def _counts(total: int, done: int, failed: int, skipped: int) -> dict[str, int]:
    return {"total": total, "done": done, "failed": failed, "skipped": skipped}


# --- run_status.json row of stage 4 (system level) ---


class TickingClock:
    """Each call returns one second later than the previous one; every returned moment is kept."""

    def __init__(self) -> None:
        self.moments: list[datetime] = []

    def __call__(self) -> datetime:
        moment = START + timedelta(seconds=len(self.moments))
        self.moments.append(moment)
        return moment


class _NullIndexer:
    """StageIndexer that indexes nothing."""

    def index_pre(self, stage_name: str, input_dirs: list[str], required_patterns: list[str]) -> None:
        """Nothing."""

    def index_post(self, stage_name: str, output_dir: str) -> None:
        """Nothing."""


class _OrchestratorStage:
    """A stage as the orchestrator sees it, with no input checks, no indexed folders and one output folder.

    Shared by the run status tests of stage 4 (here) and stage 6 (test_run_status_snapshots.py); each subclass
    defines execute().
    """

    def __init__(self, name: str, output: Path) -> None:
        self.name = name
        self.output = output

    def validate(self) -> bool:
        return True

    def subject_input_dir(self) -> None:
        return None

    def index_input_dirs(self) -> list[str]:
        return []

    def required_file_patterns(self) -> list[str]:
        return []

    def output_dir(self) -> str:
        return str(self.output)


class _EmbeddingsStage(_OrchestratorStage):
    """The generate_embeddings stage as the orchestrator sees it, running the real per-model loop over fake models."""

    def __init__(self, script: GenerateEmbeddings, crops: Path, output: Path) -> None:
        super().__init__(STAGE, output)
        self.script = script
        self.crops = crops

    def execute(self) -> StageResult:
        code = self.script._run_per_region("evaluate.py", str(self.crops), str(self.output))
        return StageResult(self.name, code == 0, "fold progress test stage", return_code=code)


def _run_embeddings_stage(tmp_path: Path, codes: dict[str, int]) -> tuple[dict, Path, TickingClock]:
    """Run the orchestrator over the generate_embeddings stage; return its run_status.json row, output, clock."""
    models = make_models(tmp_path, REGIONS)
    out = tmp_path / "out"
    out.mkdir()
    script = make_script([str(models), "/d"])
    script.execute_command = FakeEvaluate(codes)
    outputs = tmp_path / "outputs"
    config = PipelineConfig(log_to_file=False, outputs_path=str(outputs), stages={STAGE: True})
    orchestrator = PipelineOrchestrator(config, indexer=_NullIndexer())
    orchestrator.stages = {STAGE: _EmbeddingsStage(script, tmp_path, out)}
    clock = TickingClock()
    orchestrator.run_status = RunStatusFile(["champollion-pipeline", "--outputs-path", str(outputs)], clock=clock)
    orchestrator.run()
    document = _read_status(outputs)
    row = next(row for row in document["stages"] if row["name"] == STAGE)
    return row, out, clock


def _read_status(outputs: Path) -> dict:
    """The run_status.json document the run wrote in outputs."""
    return json.loads((outputs / "run_status.json").read_text(encoding="utf-8"))


def test_embeddings_row_holds_fold_counts(tmp_path):
    row, _, _ = _run_embeddings_stage(tmp_path, {"Bbb_left": 1})

    folds = row["folds"]
    counts = {key: folds[key] for key in COUNT_KEYS}
    assert counts == _counts(4, 3, 1, 0)
    assert all(type(value) is int for value in counts.values())


def test_fold_counts_updated_at_is_time_received(tmp_path):
    row, _, clock = _run_embeddings_stage(tmp_path, {})

    updated_at = row["folds"]["updated_at"]
    assert updated_at in {moment.isoformat(timespec="milliseconds") for moment in clock.moments}
    assert row["started_at"] < updated_at <= row["ended_at"]


def test_embeddings_row_holds_no_subjects_key(tmp_path):
    row, out, _ = _run_embeddings_stage(tmp_path, {})

    assert read_progress(out) is not None, "stage 4 reported no fold counts in its progress.json"
    assert "subjects" not in row
