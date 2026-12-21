"""A dataset folder records the input path that filled it (TASK-OUTDEFAULT-BDRABCZUK-353DCB6F2AC9).

User decision 2026-12-17 (2): under the config-less default root <data_path>/<dataset name> (no --config, OUTPUT,
--output-path or --datasets-root), the run records its input path in that folder. The same input resumes there; a
different input with the same dataset name exits 2, runs no stage and logs one ERROR record naming both input paths
and --dataset-name. --plan and --mode streaming take the same check; --plan writes no record. A folder with no record
is adopted. An explicit root is the user's choice and is not checked.

Requirements (wording in the ledger; ids in the red report):
    test_other_input_exits_2_without_stage, test_same_input_resumes, test_explicit_root_not_checked: a config-less
        run on an input path whose real path differs from the recorded one exits 2 without running a stage.
    test_collision_error_names_both_inputs_and_option: that run logs one ERROR record naming the recorded input path,
        the given input path and --dataset-name.
    test_record_present_at_first_stage, test_stopped_run_keeps_record, test_folder_without_record_is_adopted,
    test_plan_writes_no_record: a config-less run without --plan records the real input path in
        <data_path>/<dataset name> before the first stage starts.

The record file's name is design's choice: the tests observe it through later runs, and look for a file below
<data_path>/<dataset name> whose text, stripped, is the real input path (the one-line record of the user decision).

main() runs in a temporary working directory with the update check, the process setup and profiling stubbed. In batch
mode the real PipelineOrchestrator runs with its _run_stage replaced by a recorder; in streaming mode
run_parallel_pipeline is replaced by a recorder. Every run passes --data-path below tmp_path.
"""

import dataclasses
import logging
import os
from pathlib import Path

import pytest

import champollion_pipeline.streaming.runner as streaming_runner
from tests.main_stage_helpers import (
    enter_work_dir,
    load_main_module,
    make_morphologist_input,
    make_t1_input,
    stub_main_setup,
)

MAIN = load_main_module("_champollion_main_dataset_input_record_under_test")

T1 = "t1"
MORPHOLOGIST = "morphologist"
BATCH = "batch"
STREAMING = "streaming"
PLAN = "plan"
STREAMING_PLAN = "streaming_plan"
STREAMING_ARGS = ("--mode", "streaming", "--embeddings-only")
DATASET = "shared_name"
USAGE_ERROR = 2


@dataclasses.dataclass
class Runs:
    """What the main() runs of one test did: stage calls (batch stages and streaming runs) and the files seen."""

    stage_calls: list = dataclasses.field(default_factory=list)
    files_at_first_stage: dict = dataclasses.field(default_factory=dict)
    fail_stages: bool = False


def _data_path(tmp_path: Path) -> Path:
    return tmp_path / "data"


def _dataset_folder(tmp_path: Path) -> Path:
    return _data_path(tmp_path) / DATASET


def _texts_below(folder: Path) -> dict[str, str]:
    """Text of every file below folder, by relative path; unreadable files are left out."""
    texts = {}
    if not folder.is_dir():
        return texts
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            try:
                texts[str(path.relative_to(folder))] = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
    return texts


@pytest.fixture
def runs():
    return Runs()


@pytest.fixture
def run_main(monkeypatch, tmp_path, runs):
    """Run main() with the given arguments and --data-path <tmp_path>/data; return its exit status."""
    enter_work_dir(monkeypatch, tmp_path)
    stub_main_setup(MAIN, monkeypatch)
    monkeypatch.setattr(MAIN, "start_profiling", lambda *a, **k: None)
    monkeypatch.setattr("champollion_utils.script_builder.start_profiling", lambda *a, **k: None)
    orchestrator = MAIN.PipelineOrchestrator

    def _stage(self, stage_name, *_args):
        if not runs.stage_calls:
            runs.files_at_first_stage = _texts_below(Path(self.config.dataset.datasets_root))
        runs.stage_calls.append(stage_name)
        return not runs.fail_stages

    def _streaming(settings, dataset, *_args, **_kwargs):
        if not runs.stage_calls:
            runs.files_at_first_stage = _texts_below(Path(dataset.datasets_root))
        runs.stage_calls.append(STREAMING)
        return 1 if runs.fail_stages else 0

    monkeypatch.setattr(orchestrator, "_setup_logger", lambda self: logging.getLogger("test_dataset_input_record"))
    monkeypatch.setattr(orchestrator, "_run_stage", _stage)
    monkeypatch.setattr(streaming_runner, "run_parallel_pipeline", _streaming)

    def _run(*cli_args: str) -> int:
        argv = [*cli_args, "--data-path", str(_data_path(tmp_path))]
        monkeypatch.setattr("sys.argv", ["main.py", *argv])
        try:
            return MAIN.main()
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1

    return _run


def _input_of(kind: str, tmp_path: Path, name: str) -> Path:
    if kind == T1:
        return make_t1_input(tmp_path, name)
    return make_morphologist_input(tmp_path, name)


def _args(input_path: Path | str, mode: str, *extra: str) -> list[str]:
    args = [str(input_path), "--dataset-name", DATASET, *extra]
    if mode in (STREAMING, STREAMING_PLAN):
        args += STREAMING_ARGS
    if mode in (PLAN, STREAMING_PLAN):
        args.append("--plan")
    return args


def _fill(run_main, runs, input_path: Path, mode: str) -> None:
    """A first real run on input_path under DATASET, exit 0 required; the stage calls are then forgotten."""
    status = run_main(*_args(input_path, mode))
    assert status == 0, f"the first run on {input_path} returned {status}"
    runs.stage_calls.clear()
    runs.files_at_first_stage = {}


def _error_messages(pipeline_caplog) -> list[str]:
    return [record.getMessage() for record in pipeline_caplog.records if record.levelno >= logging.ERROR]


# (input kind, mode of the run that fills the folder, mode of the run on the other input)
COLLISION_CASES = pytest.mark.parametrize(
    "case",
    [
        (T1, BATCH, BATCH),
        (T1, BATCH, PLAN),
        (MORPHOLOGIST, BATCH, STREAMING),
        (MORPHOLOGIST, STREAMING, STREAMING),
        (MORPHOLOGIST, STREAMING, STREAMING_PLAN),
        (MORPHOLOGIST, STREAMING, BATCH),
    ],
    ids=["batch_batch", "batch_plan", "batch_streaming", "streaming_streaming", "streaming_plan", "streaming_batch"],
)


@COLLISION_CASES
def test_other_input_exits_2_without_stage(run_main, runs, tmp_path, case):
    kind, first_mode, second_mode = case
    _fill(run_main, runs, _input_of(kind, tmp_path, "first_input"), first_mode)
    other = _input_of(kind, tmp_path, "other_input")

    status = run_main(*_args(other, second_mode))

    assert status == USAGE_ERROR, f"a run on {other} under a folder filled from another input returned {status}"
    assert runs.stage_calls == [], f"stages ran before the refusal: {runs.stage_calls}"


@pytest.mark.parametrize("form", ["as_given", "trailing_slash", "relative", "symlink", "masks_version"])
def test_same_input_resumes(run_main, runs, tmp_path, form):
    """The same input, however written, and with another Mask version, is not refused (boundary of the exit 2)."""
    first = _input_of(T1, tmp_path, "first_input")
    _fill(run_main, runs, first, BATCH)
    extra: tuple[str, ...] = ()
    given: str = str(first)
    if form == "trailing_slash":
        given = f"{first}{os.sep}"
    elif form == "relative":
        given = os.path.relpath(first)
    elif form == "symlink":
        link = tmp_path / "link_to_first"
        link.symlink_to(first, target_is_directory=True)
        given = str(link)
    elif form == "masks_version":
        extra = ("--masks-version", "canonical_25")

    status = run_main(*_args(given, BATCH, *extra))

    assert status == 0, f"a run on the recorded input written {given!r} returned {status}"
    assert runs.stage_calls, "no stage ran on the recorded input"


def test_explicit_root_not_checked(run_main, runs, tmp_path):
    """--datasets-root naming the filled folder is the user's choice: no exit 2 (boundary of the exit 2)."""
    _fill(run_main, runs, _input_of(T1, tmp_path, "first_input"), BATCH)
    other = _input_of(T1, tmp_path, "other_input")

    status = run_main(*_args(other, BATCH, "--datasets-root", str(_dataset_folder(tmp_path))))

    assert status == 0, f"an explicit --datasets-root run on {other} returned {status}"


@pytest.mark.parametrize("case", [(T1, BATCH), (MORPHOLOGIST, STREAMING)], ids=["batch", "streaming"])
def test_collision_error_names_both_inputs_and_option(run_main, runs, tmp_path, pipeline_caplog, case):
    kind, mode = case
    first = _input_of(kind, tmp_path, "first_input")
    _fill(run_main, runs, first, mode)
    other = _input_of(kind, tmp_path, "other_input")
    before = len(_error_messages(pipeline_caplog))

    run_main(*_args(other, mode))

    errors = _error_messages(pipeline_caplog)[before:]
    assert len(errors) == 1, f"expected one ERROR record, got {errors}"
    message = errors[0]
    assert os.path.realpath(first) in message, f"the ERROR does not name the recorded input path: {message}"
    assert str(other) in message, f"the ERROR does not name the given input path: {message}"
    assert "--dataset-name" in message, f"the ERROR does not name --dataset-name: {message}"


@pytest.mark.parametrize(("kind", "mode"), [(T1, BATCH), (MORPHOLOGIST, STREAMING)], ids=["batch", "streaming"])
def test_record_present_at_first_stage(run_main, runs, tmp_path, kind, mode):
    first = _input_of(kind, tmp_path, "first_input")

    status = run_main(*_args(first, mode))

    assert status == 0
    real = os.path.realpath(first)
    holding = [name for name, text in runs.files_at_first_stage.items() if text.strip() == real]
    assert holding, f"no file below {_dataset_folder(tmp_path)} holds only {real} when the first stage starts"


@pytest.mark.parametrize(("kind", "mode"), [(T1, BATCH), (MORPHOLOGIST, STREAMING)], ids=["batch", "streaming"])
def test_stopped_run_keeps_record(run_main, runs, tmp_path, kind, mode):
    """A run whose first stage fails has already recorded its input: another input is then refused."""
    runs.fail_stages = True
    status = run_main(*_args(_input_of(kind, tmp_path, "first_input"), mode))
    assert status != 0, "the failing first stage did not fail the run"
    runs.fail_stages = False
    runs.stage_calls.clear()

    status = run_main(*_args(_input_of(kind, tmp_path, "other_input"), mode))

    assert status == USAGE_ERROR, f"a run on another input after a stopped run returned {status}"


def test_folder_without_record_is_adopted(run_main, runs, tmp_path):
    """A dataset folder with no record (a config run, a run before 1.0.1) is taken, then recorded."""
    derivatives = _dataset_folder(tmp_path) / "derivatives"
    derivatives.mkdir(parents=True)
    (derivatives / "left_by_an_older_run.txt").write_text("older run\n", encoding="utf-8")
    adopting = _input_of(T1, tmp_path, "adopting_input")

    status = run_main(*_args(adopting, BATCH))
    assert status == 0, f"a run adopting a folder with no record returned {status}"
    runs.stage_calls.clear()

    status = run_main(*_args(_input_of(T1, tmp_path, "other_input"), BATCH))

    assert status == USAGE_ERROR, f"the adopted folder did not record {adopting}: another input returned {status}"


@pytest.mark.parametrize("mode", [PLAN, STREAMING_PLAN])
def test_plan_writes_no_record(run_main, runs, tmp_path, mode):
    """--plan records nothing: a later real run on another input under the same name is not refused."""
    kind = T1 if mode == PLAN else MORPHOLOGIST
    status = run_main(*_args(_input_of(kind, tmp_path, "planned_input"), mode))
    assert status == 0, f"the --plan run returned {status}"
    real_mode = BATCH if mode == PLAN else STREAMING

    status = run_main(*_args(_input_of(kind, tmp_path, "other_input"), real_mode))

    assert status == 0, f"a real run after a --plan run on another input returned {status}"
