"""Embeddings stage 4 reports its progress by model fold (TASK-GUI-BDRABCZUK-3420834C67DB).

User decision 2026-12-01 (GUI design): stage 4 runs one champollion_V1 evaluate.py call per model (one fold: a region
and a hemisphere) over all subjects, so its cheap progress unit is the fold, not the subject. Its run_status.json row
carries a folds object with the keys of the subjects object (total, done, failed, skipped, updated_at) and no subjects
object. The counts travel through the stage progress file (progress.json in the stage output folder, stage_progress.py).

No model, no data and no evaluate.py run: execute_command is replaced by a fake returning a scripted exit code per
model, which also takes a snapshot of progress.json each time an evaluation starts. The run_status.json row tests
live in tests/test_run_status_folds.py.
"""

import shutil
from pathlib import Path

from champollion_pipeline.stage_progress import read_progress
from tests.test_generate_embeddings_any_failure import FakeEvaluate, make_models, make_script, region_of

# Evaluated in this (sorted) order.
REGIONS = ["Aaa_left", "Bbb_left", "Ccc_right", "Ddd_right"]


def _counts(total: int, done: int, failed: int, skipped: int) -> dict[str, int]:
    return {"total": total, "done": done, "failed": failed, "skipped": skipped}


def _as_dict(counts) -> dict[str, int] | None:
    return None if counts is None else counts.as_dict()


class SnapshotEvaluate(FakeEvaluate):
    """FakeEvaluate that records, per model, the progress.json counts found when that model's evaluation starts."""

    def __init__(self, codes: dict[str, int], output: Path):
        super().__init__(codes)
        self.output = output
        self.seen: dict[str, dict[str, int] | None] = {}

    def __call__(self, cmd, **kwargs):
        self.seen[region_of(cmd)] = _as_dict(read_progress(self.output))
        return super().__call__(cmd, **kwargs)


def _run_models(
    tmp_path: Path, codes: dict[str, int], *, existing: tuple[str, ...] = (), extra_args: tuple[str, ...] = ()
) -> tuple[SnapshotEvaluate, Path]:
    """Run GenerateEmbeddings._run_per_region over REGIONS; existing regions already hold their embeddings file."""
    models = make_models(tmp_path, REGIONS)
    out = tmp_path / "out"
    out.mkdir()  # the input QC step writes input_qc.tsv there before the per-model loop
    for region in existing:
        kept = out / region / "full_embeddings.csv"
        kept.parent.mkdir(parents=True)
        kept.write_text("kept\n")
    script = make_script([str(models), "/d", *extra_args])
    regions_dir = script._make_regions_tmpdir(str(models)) if script.args.regions else None
    if regions_dir is not None:
        script.args.models_path = regions_dir
    fake = SnapshotEvaluate(codes, out)
    script.execute_command = fake
    try:
        script._run_per_region("evaluate.py", str(tmp_path), str(out))
    finally:
        if regions_dir is not None:
            shutil.rmtree(regions_dir)
    return fake, out


# --- progress.json written by stage 4 (component level) ---


def test_progress_total_is_model_count_before_first_evaluation(tmp_path):
    fake, _ = _run_models(tmp_path, {})

    assert fake.seen[REGIONS[0]] == _counts(len(REGIONS), 0, 0, 0)


def test_progress_total_counts_only_models_of_regions_option(tmp_path):
    fake, out = _run_models(tmp_path, {}, extra_args=("--regions", "Aaa_left", "Ccc_right"))

    assert fake.calls == ["Aaa_left", "Ccc_right"]
    assert fake.seen["Aaa_left"] == _counts(2, 0, 0, 0)
    assert _as_dict(read_progress(out)) == _counts(2, 2, 0, 0)


def test_done_raised_after_successful_evaluation(tmp_path):
    fake, out = _run_models(tmp_path, {})

    seen = [fake.seen[region] for region in REGIONS]
    assert seen == [_counts(4, 0, 0, 0), _counts(4, 1, 0, 0), _counts(4, 2, 0, 0), _counts(4, 3, 0, 0)]
    assert _as_dict(read_progress(out)) == _counts(4, 4, 0, 0)


def test_failed_raised_after_failed_evaluation(tmp_path):
    fake, out = _run_models(tmp_path, {"Aaa_left": 1, "Ccc_right": 2})

    seen = [fake.seen[region] for region in REGIONS]
    assert seen == [_counts(4, 0, 0, 0), _counts(4, 0, 1, 0), _counts(4, 1, 1, 0), _counts(4, 1, 2, 0)]
    assert _as_dict(read_progress(out)) == _counts(4, 2, 2, 0)


def test_skipped_raised_after_existing_output_skip(tmp_path):
    fake, out = _run_models(tmp_path, {}, existing=("Bbb_left",))

    assert "Bbb_left" not in fake.calls
    assert fake.seen["Ccc_right"] == _counts(4, 1, 0, 1)
    assert _as_dict(read_progress(out)) == _counts(4, 3, 0, 1)
