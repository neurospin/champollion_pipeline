"""Config-less run output default: <data_path>/<dataset name>, never the input (TASK-OUTDEFAULT-BDRABCZUK-604EAA13C69F).

User decisions 2026-12-17: with no OUTPUT, --output-path or --datasets-root, a config-less run writes below
<data_path>/<dataset name>, the root of a run with a config; the input is only read (a Morphologist input included);
without --dataset-name, the dataset is named after the input path given on the command line.

Requirements (wording in the ledger):
    test_derivative_folders_below_data_dataset_folder (REQ-OUTDEFAULT-BDRABCZUK-02232C818979): the derivative folders
        of a config-less run sit below <data_path>/<dataset name>.
    test_no_file_written_below_input (REQ-OUTDEFAULT-BDRABCZUK-A35B3AC03924): a config-less run writes no file below
        its input path.
    test_datasets_root_is_data_path_dataset_name, test_streaming_datasets_root_is_data_path_dataset_name
        (REQ-OUTDEFAULT-BDRABCZUK-C0786A4E9D4E): the dataset root is <data_path>/<dataset.name>.
    test_dataset_name_is_input_folder_name (REQ-OUTDEFAULT-BDRABCZUK-CFDBF395C70E): the dataset name is the final
        path component of the absolute input path.

main() runs in a temporary working directory with the update check, the process setup and profiling stubbed. In batch
mode the real PipelineOrchestrator runs with its _run_stage replaced by a recorder (no stage executes, run_status.json
is written); in streaming mode run_parallel_pipeline is replaced by a recorder. Every run passes --data-path below
tmp_path, so nothing is written in the repository.
"""

import dataclasses
import logging
import os
from pathlib import Path

import pytest

import champollion_pipeline.streaming.runner as streaming_runner
from champollion_pipeline.derivatives_layout import compute_region_embeddings_dir
from champollion_pipeline.run_status import RUN_STATUS_FILE
from tests.main_stage_helpers import (
    enter_work_dir,
    load_main_module,
    make_morphologist_input,
    make_t1_input,
    stub_main_setup,
)

MAIN = load_main_module("_champollion_main_configless_output_default_under_test")

T1 = "t1"
MORPHOLOGIST = "morphologist"
BATCH = "batch"
STREAMING = "streaming"
STREAMING_ARGS = ("--mode", "streaming", "--embeddings-only")
# Folders the stages write into, on the dataset config; stage 1 writes morphologist_graphs for a T1 input only.
WRITTEN_DATASET_FIELDS = ("cortical_tiles_output", "crops_path", "embeddings_path", "snapshots_path")
# (input kind, run mode): streaming takes Morphologist outputs.
RUN_CASES = pytest.mark.parametrize(
    ("kind", "mode"),
    [(T1, BATCH), (MORPHOLOGIST, BATCH), (MORPHOLOGIST, STREAMING)],
    ids=["t1_batch", "morphologist_batch", "morphologist_streaming"],
)


@dataclasses.dataclass
class RunRecord:
    """What one main() run handed on: the dataset config and outputs_path of the run, whatever the mode."""

    dataset: object = None
    outputs_path: str = ""
    data_path: str = ""


def _data_path(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    """Run main() with the given arguments and --data-path <tmp_path>/data; return its RunRecord, 0 required."""
    enter_work_dir(monkeypatch, tmp_path)
    stub_main_setup(MAIN, monkeypatch)
    monkeypatch.setattr(MAIN, "start_profiling", lambda *a, **k: None)
    monkeypatch.setattr("champollion_utils.script_builder.start_profiling", lambda *a, **k: None)
    records: list[RunRecord] = []
    orchestrator = MAIN.PipelineOrchestrator
    original_init = orchestrator.__init__

    def _init(self, config):
        records.append(RunRecord(config.dataset, config.outputs_path, config.data_path))
        original_init(self, config)

    def _streaming(settings, dataset, *_args):
        records.append(RunRecord(dataset, settings.output_dir, ""))
        return 0

    monkeypatch.setattr(orchestrator, "__init__", _init)
    monkeypatch.setattr(orchestrator, "_setup_logger", lambda self: logging.getLogger("test_configless_output"))
    monkeypatch.setattr(orchestrator, "_run_stage", lambda self, *_args: True)
    monkeypatch.setattr(streaming_runner, "run_parallel_pipeline", _streaming)

    def _run(*cli_args: str) -> RunRecord:
        argv = [*cli_args, "--data-path", str(_data_path(tmp_path))]
        monkeypatch.setattr("sys.argv", ["main.py", *argv])
        try:
            exit_code = MAIN.main()
        except SystemExit as exc:
            pytest.fail(f"main.py refused the command line {argv} with exit status {exc.code}")
        assert exit_code == 0, f"main() returned {exit_code} for {argv}"
        assert len(records) == 1, f"main() ran {len(records)} configurations, expected 1"
        return records[0]

    return _run


def _input_of(kind: str, tmp_path: Path) -> Path:
    if kind == T1:
        return make_t1_input(tmp_path, "t1set")
    return make_morphologist_input(tmp_path, "morphset")


def _args(input_path: Path | str, mode: str) -> list[str]:
    return [str(input_path), *(STREAMING_ARGS if mode == STREAMING else ())]


def _written_folders(record: RunRecord, kind: str, mode: str) -> dict[str, str]:
    """The folders the stages of the run write into, by field name.

    A streaming run keeps dataset.embeddings_path empty (streaming/runner.py refuses a non-empty one,
    REQ-STREAMING-BDRABCZUK-A763AEC9BF9E) and writes the region embeddings into the versioned folder
    compute_region_embeddings_dir(datasets_root, masks_version) (streaming/combine.py), checked in its place.
    """
    folders = {name: getattr(record.dataset, name) for name in WRITTEN_DATASET_FIELDS}
    if mode == STREAMING:
        assert record.dataset.embeddings_path == "", (
            f"a streaming run must keep embeddings_path empty, got {record.dataset.embeddings_path!r}"
        )
        folders["embeddings_path"] = compute_region_embeddings_dir(
            record.dataset.datasets_root, record.dataset.masks_version
        )
    folders["outputs_path"] = record.outputs_path
    if kind == T1:
        folders["morphologist_graphs"] = record.dataset.morphologist_graphs
    return folders


def _is_below(path: str | Path, folder: Path) -> bool:
    return Path(os.path.abspath(path)).is_relative_to(Path(os.path.abspath(folder)))


def _files_below(folder: Path) -> list[str]:
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*"))


@RUN_CASES
def test_derivative_folders_below_data_dataset_folder(run_main, tmp_path, kind, mode):
    input_path = _input_of(kind, tmp_path)
    dataset_folder = _data_path(tmp_path) / input_path.name

    record = run_main(*_args(input_path, mode))

    folders = _written_folders(record, kind, mode)
    outside = {name: folder for name, folder in folders.items() if not _is_below(folder, dataset_folder)}
    assert outside == {}, f"derivative folders outside {dataset_folder}: {outside}"
    assert (Path(record.outputs_path) / RUN_STATUS_FILE).is_file(), "no run_status.json in outputs_path"


@RUN_CASES
def test_no_file_written_below_input(run_main, tmp_path, kind, mode):
    input_path = _input_of(kind, tmp_path)
    before = _files_below(input_path)

    record = run_main(*_args(input_path, mode))

    assert _files_below(input_path) == before, "the run wrote below its input path"
    inside = {
        name: folder for name, folder in _written_folders(record, kind, mode).items() if _is_below(folder, input_path)
    }
    assert inside == {}, f"the stages would write below the input path {input_path}: {inside}"


@pytest.mark.parametrize("dataset_name", [None, "other_name"], ids=["input_name", "dataset_name_given"])
@pytest.mark.parametrize("kind", [T1, MORPHOLOGIST])
def test_datasets_root_is_data_path_dataset_name(run_main, tmp_path, kind, dataset_name):
    args = _args(_input_of(kind, tmp_path), BATCH)
    if dataset_name is not None:
        args += ["--dataset-name", dataset_name]

    record = run_main(*args)

    assert Path(record.data_path) == _data_path(tmp_path)
    assert Path(record.dataset.datasets_root) == Path(record.data_path) / record.dataset.name


def test_streaming_datasets_root_is_data_path_dataset_name(run_main, tmp_path):
    record = run_main(*_args(_input_of(MORPHOLOGIST, tmp_path), STREAMING))

    assert Path(record.dataset.datasets_root) == _data_path(tmp_path) / record.dataset.name


# (input kind, how the input path is written on the command line)
NAME_CASES = [
    pytest.param(T1, "as_given", id="t1"),
    pytest.param(T1, "trailing_slash", id="t1_trailing_slash"),
    pytest.param(T1, "relative", id="t1_relative"),
    pytest.param(MORPHOLOGIST, "as_given", id="morphologist_dataset_root"),
    pytest.param(MORPHOLOGIST, "subjects_folder", id="morphologist_subjects_folder"),
]


def _given_input(kind: str, form: str, tmp_path: Path) -> str:
    """The input path as written on the command line; the working directory is tmp_path/cwd."""
    input_path = _input_of(kind, tmp_path)
    if form == "trailing_slash":
        return f"{input_path}{os.sep}"
    if form == "relative":
        return os.path.relpath(input_path)
    if form == "subjects_folder":
        return str(input_path / "derivatives" / "morphologist-6.0")
    return str(input_path)


@pytest.mark.parametrize(("kind", "form"), NAME_CASES)
def test_dataset_name_is_input_folder_name(run_main, tmp_path, kind, form):
    given = _given_input(kind, form, tmp_path)

    record = run_main(given)

    assert record.dataset.name == Path(os.path.abspath(given)).name
