"""champollion-pipeline --plan: what a sequential run would do, as one JSON object, before it starts.

TASK-GUI-BDRABCZUK-126B74E46CA4 (GUI Dataset screen, epic TASK-GUI-BDRABCZUK-14FA5EBB683F). The plan resolves the
input kind, the run's path fields, the stages, the input QC rows of the first stage and the subjects passing them,
prints them and writes nothing. User decision 2026-11-17 Q1: the plan runs the stage input checks read-only.

- REQ-GUI-BDRABCZUK-DBBFEB9A78FC (stakeholder): a GUI user sees what a run would do before starting it, through a
  command writing no file.
- schema_version 1, one JSON object on standard output; nothing else on standard output (real process).
- exit status 0; no stage executed; no update check; no file or folder created, changed or removed.
- input_kind (and null without an input path); paths (the path fields the run uses); stages (execution order).
- input_qc: the stage 1 or stage 2 input QC rows; null (with subjects) when the first stage comes after stage 2.
- subjects: the distinct participant_id values of the qc 1 rows.

Oracles: the stage lists and the stage 1 rows are written here by hand; the paths come from the configuration the same
command without --plan hands to the orchestrator; the stage 2 rows from the input_qc.tsv the real run_cortical_tiles
writes on the argv the same command without --plan builds (crop subprocess mocked).

Harness: tests/main_input_autodetect_harness.py (fake standard streams, temporary working directory).
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest

from champollion_pipeline.generate_morphologist_graphs import DUPLICATE_SUBJECT
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.utils.nifti_check import UNREADABLE_HEADER
from tests.acquisition_choice_fixtures import classic_tree
from tests.main_input_autodetect_harness import (
    MORPHOLOGIST_6,
    STAGE1,
    STAGE2,
    TILES_SCRIPT,
    _batch,
    _config,
    _effective_config,
    _exit_status,
    _main_module_under_test,
    _t1_dataset,
)
from tests.main_stage_helpers import fake_script
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.test_run_cortical_tiles_graph_discovery import _run

pytestmark = pytest.mark.unit  # noqa: V107

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAN_OPTION = "--plan"
SUBPROCESS_TIMEOUT = 300
ALL_STAGES = [
    "generate_morphologist_graphs",
    "run_cortical_tiles",
    "generate_champollion_config",
    "generate_embeddings",
    "put_together_embeddings",
    "generate_snapshots",
]
PATH_FIELDS = (
    "datasets_root",
    "morphologist_graphs",
    "path_to_graph",
    "cortical_tiles_output",
    "crops_path",
    "embeddings_path",
    "snapshots_path",
    "path_sk_with_hull",
)
OUTPUTS_FIELD = "outputs_path"
ONE_SCAN_EACH = {"aa01": ("3TV0",), "aa02": ("3TV0",)}
INPUT_KINDS = ("t1", "morphologist")
ACQUISITION_DEFAULT_OPTION = "--acquisition-default"
# aa01 holds 3TV0, aa02 holds 3TV2, aa03 holds neither (3TV10 after 3TV1 in natural order).
ACQUISITION_DEFAULT_TREE = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV1", "3TV2"), "aa03": ("3TV10", "3TV1")}


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


@pytest.fixture  # noqa: V103 - used by pytest.mark.usefixtures
def no_stage_run(main_module, monkeypatch):
    """The orchestrator's run and the streaming run fail the test: --plan must start neither."""

    def _refuse(*_args, **_kwargs):
        raise AssertionError("a pipeline run started under --plan")

    monkeypatch.setattr(main_module.PipelineOrchestrator, "run", _refuse)
    monkeypatch.setattr(main_module, "_run_streaming_mode", _refuse)


# ====================== Datasets ======================


def _write_nifti(path: Path) -> None:
    """A small valid 3D NIfTI-1 image at ``path`` (.nii or .nii.gz)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.uint8), np.eye(4)), str(path))


def _t1_qc_dataset(tmp_path: Path) -> Path:
    """T1 input: sub-01 valid, sub-02 unreadable, sub-03 given twice (.nii and .nii.gz)."""
    raw = tmp_path / "t1qc"
    _write_nifti(raw / "sub-01.nii.gz")
    (raw / "sub-02.nii.gz").write_bytes(b"synthetic")
    _write_nifti(raw / "sub-03.nii")
    _write_nifti(raw / "sub-03.nii.gz")
    return raw


def _morphologist_root(tmp_path: Path, acquisitions: dict[str, tuple[str, ...]] = ONE_SCAN_EACH) -> Path:
    """Dataset root whose derivatives/morphologist-6.0 subjects folder holds the classic scans ``acquisitions``."""
    root = tmp_path / "morpho"
    classic_tree(root.joinpath(*MORPHOLOGIST_6), acquisitions)
    return root


def _dataset(kind: str, tmp_path: Path) -> Path:
    return _t1_dataset(tmp_path) if kind == "t1" else _morphologist_root(tmp_path)


# ====================== Running main() ======================


def _plan_run(main_module, monkeypatch, config, *args: str):
    """main() with --plan and ``args`` on fake streams without a terminal; return (exit status, standard output)."""
    terminal = _batch(monkeypatch)
    status = _exit_status(main_module, monkeypatch, config, PLAN_OPTION, *args)
    return status, terminal.stdout.getvalue()


def _plan(main_module, monkeypatch, config, *args: str) -> dict:
    """The --plan JSON object of main() on ``config`` with ``args``; fails unless the exit status is 0."""
    status, stdout = _plan_run(main_module, monkeypatch, config, *args)
    assert status == 0, f"--plan exit status {status}, expected 0; standard output: {stdout!r}"
    plan = json.loads(stdout)
    assert isinstance(plan, dict), f"--plan printed {type(plan).__name__}, not one JSON object"
    return plan


def _tree_state(root: Path) -> dict[str, tuple[bool, int, int]]:
    """Every entry below ``root``: relative path -> (is a folder, size, modification time in ns)."""
    state = {}
    for folder, names, files in os.walk(root):
        for name in [*names, *files]:
            path = Path(folder) / name
            info = path.lstat()
            state[str(path.relative_to(root))] = (path.is_dir(), info.st_size, info.st_mtime_ns)
    return state


def _stage2_written_rows(
    main_module, monkeypatch, config, tmp_path: Path, *args: str, same_output: bool = False
) -> list[dict]:
    """The input_qc.tsv rows the real run_cortical_tiles writes on the stage 2 argv of the command without --plan
    (``args`` added to its command line).

    run_cortical_tiles writes to a fresh folder below tmp_path; with ``same_output``, to the output folder of that argv
    instead, which must be an existing folder (the oracle takes the paths as valid, so it would hide an output the run
    stops on)."""
    argv: dict[str, list[str]] = {}
    _batch(monkeypatch)
    with patch(TILES_SCRIPT, fake_script(argv, STAGE2)):
        status = _exit_status(main_module, monkeypatch, config, "--stages", STAGE2, *args)
    assert status == 0, f"run without --plan: exit status {status}"
    if same_output:
        output = Path(argv[STAGE2][1])
        assert argv[STAGE2][1] and output.is_dir(), f"stage 2 output {argv[STAGE2][1]!r} is not an existing folder"
    else:
        output = tmp_path / "stage2_oracle"
        output.mkdir()
    script = RunCorticalTiles()
    script.parse_args([argv[STAGE2][0], str(output), *argv[STAGE2][2:]])
    _run(script)
    written = sorted(output.rglob("input_qc.tsv"))
    assert len(written) == 1, f"run_cortical_tiles wrote {len(written)} input_qc.tsv files below {output}"
    with written[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return [{**row, "qc": int(row["qc"])} for row in rows]


# ====================== Tests ======================


@pytest.mark.usefixtures("no_stage_run")
def test_plan_prints_one_json_object_with_schema_version_1(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-DBBFEB9A78FC, REQ-GUI-BDRABCZUK-2CB633AEEBFF: one JSON object on standard output,
    schema_version the integer 1."""
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, _t1_dataset(tmp_path)))
    assert plan.get("schema_version") == 1, plan
    assert type(plan["schema_version"]) is int, plan


def test_python_main_py_plan_stdout_is_only_the_json_object(tmp_path):
    """REQ-GUI-BDRABCZUK-FE1BD5A316E9: a real python main.py --plan process writes nothing to standard output but the
    JSON object."""
    work = tmp_path / "work"
    work.mkdir()
    env = {name: value for name, value in os.environ.items() if not name.startswith("CHAMPOLLION_")}
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py"), str(_t1_dataset(tmp_path)), PLAN_OPTION],
        capture_output=True,
        text=True,
        cwd=work,
        env=env,
        timeout=SUBPROCESS_TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert isinstance(plan, dict), result.stdout


@pytest.mark.usefixtures("no_stage_run")
def test_plan_exits_0(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-72CD04724A7A: after printing the plan, exit status 0 (an input whose files all fail the input
    QC included)."""
    raw = tmp_path / "bad"
    raw.mkdir()
    (raw / "sub-01.nii.gz").write_bytes(b"synthetic")
    status, stdout = _plan_run(main_module, monkeypatch, _config(main_module, tmp_path, raw))
    assert stdout.strip(), "--plan printed nothing"
    json.loads(stdout)
    assert status == 0, f"--plan exit status {status}"


def test_plan_runs_no_stage(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-D152F56D32C7: no registered stage is executed, whatever builds the stages."""
    executed = []
    for name, stage_class in main_module.PipelineOrchestrator.STAGE_REGISTRY.items():
        monkeypatch.setattr(stage_class, "execute", lambda _self, name=name: executed.append(name))
    monkeypatch.setattr(main_module, "_run_streaming_mode", lambda *a, **k: executed.append("streaming"))
    _plan(main_module, monkeypatch, _config(main_module, tmp_path, _t1_dataset(tmp_path)))
    assert executed == [], f"stages executed under --plan: {executed}"


@pytest.mark.usefixtures("no_stage_run")
def test_plan_makes_no_update_check(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-634C9C38EBCE: no update check, neither from cli nor from ScriptBuilder."""
    checks = []
    monkeypatch.setattr(main_module, "check_for_updates", lambda *a, **k: checks.append("cli"))
    monkeypatch.setattr(
        "champollion_utils.script_builder.check_for_updates", lambda *a, **k: checks.append("script_builder")
    )
    _plan(main_module, monkeypatch, _config(main_module, tmp_path, _t1_dataset(tmp_path)))
    assert checks == [], f"update checks under --plan: {checks}"


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("kind", INPUT_KINDS)
def test_plan_leaves_the_file_tree_unchanged(main_module, monkeypatch, tmp_path, kind):
    """REQ-GUI-BDRABCZUK-12416E6F3CF1: nothing created, changed or removed below the working directory, input, datasets
    root, outputs, logs.

    Every one of them sits below tmp_path; the logs folder is asked for (log_to_file) and a QC-worthy input given.
    """
    config = _config(main_module, tmp_path, _dataset(kind, tmp_path))
    config.log_to_file = True  # noqa: V101
    before = _tree_state(tmp_path)
    _plan(main_module, monkeypatch, config)
    after = _tree_state(tmp_path)
    assert after == before, {
        "created": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "changed": sorted(path for path in set(after) & set(before) if after[path] != before[path]),
    }


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("kind", INPUT_KINDS)
def test_plan_on_a_configless_first_run_creates_no_folder_below_data_path(main_module, monkeypatch, tmp_path, kind):
    """REQ-OUTDEFAULT-BDRABCZUK-3B4A84FFEF45 (user decision 2026-12-17), REQ-GUI-BDRABCZUK-12416E6F3CF1: a config-less
    first run (no --datasets-root, the default root <data_path>/<dataset name> not created yet): --plan treats the
    output folder the run would create as valid without creating it, so <data_path> still does not exist afterwards."""
    config = _config(main_module, tmp_path, _dataset(kind, tmp_path))
    data_path = Path(config.data_path)
    assert not data_path.exists(), f"precondition: {data_path} exists before the plan"
    _plan(main_module, monkeypatch, config)
    created = sorted(str(path.relative_to(tmp_path)) for path in data_path.rglob("*")) if data_path.exists() else []
    assert not data_path.exists(), f"--plan created {data_path} (entries below it: {created})"


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("kind", INPUT_KINDS)
def test_plan_input_kind_names_the_routed_kind(main_module, monkeypatch, tmp_path, kind):
    """REQ-GUI-BDRABCZUK-50CCA8104A1D: input_kind is the --input-kind value of the kind the input is routed as."""
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, _dataset(kind, tmp_path)))
    assert plan.get("input_kind") == kind, plan


@pytest.mark.usefixtures("no_stage_run")
def test_plan_input_kind_null_without_input_path(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-929237C30DB1: no input path, input_kind null."""
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, ""), "--stages", "generate_embeddings")
    assert "input_kind" in plan and plan["input_kind"] is None, plan


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("kind", INPUT_KINDS)
def test_plan_paths_equal_the_run_configuration(main_module, monkeypatch, tmp_path, kind):
    """REQ-GUI-BDRABCZUK-A4DF6E6FB6FE: paths holds each path field as the same command without --plan hands it to the
    stages."""
    dataset = _dataset(kind, tmp_path)
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, dataset))
    _batch(monkeypatch)
    ran = _effective_config(main_module, monkeypatch, _config(main_module, tmp_path, dataset))
    expected = {field: getattr(ran.dataset, field) for field in PATH_FIELDS}
    expected[OUTPUTS_FIELD] = ran.outputs_path
    assert plan.get("paths") == expected


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("case", [("t1", ALL_STAGES), ("morphologist", ALL_STAGES[1:])], ids=INPUT_KINDS)
def test_plan_stages_list_the_stages_in_execution_order(main_module, monkeypatch, tmp_path, case):
    """REQ-GUI-BDRABCZUK-C887E5292242: a config-less T1 run executes stages 1 to 6, a Morphologist one stages 2 to 6, in
    that order."""
    kind, expected = case
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, _dataset(kind, tmp_path)))
    assert plan.get("stages") == expected


@pytest.mark.usefixtures("no_stage_run")
def test_plan_input_qc_rows_of_stage_1(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-8ED20D77403E: stage 1 first: its input QC rows, one per participant, qc an integer, reasons as
    stage 1 names them."""
    config = _config(main_module, tmp_path, _t1_qc_dataset(tmp_path))
    plan = _plan(main_module, monkeypatch, config, "--stages", STAGE1, STAGE2)
    assert plan.get("input_qc") == [
        {"participant_id": "sub-01", "qc": 1, "reason": ""},
        {"participant_id": "sub-02", "qc": 0, "reason": UNREADABLE_HEADER},
        {"participant_id": "sub-03", "qc": 0, "reason": DUPLICATE_SUBJECT},
    ]


def test_plan_input_qc_rows_of_stage_2(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-5F4973E0425D: stage 2 first: the rows run_cortical_tiles writes to input_qc.tsv for the same
    command.

    No orchestrator guard here: the oracle run needs the real orchestrator (stage 2 script mocked); the plan runs
    first, on its own copy of the configuration.
    """
    root = _morphologist_root(tmp_path, {"aa01": ("3TV0",), "aa02": ("3TV0",), "aa03": ("3TV0",)})
    missing_graph = root.joinpath(*MORPHOLOGIST_6, "aa02")
    for graph in missing_graph.rglob("R*.arg"):
        graph.unlink()
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, root), "--stages", STAGE2)
    expected = _stage2_written_rows(main_module, monkeypatch, _config(main_module, tmp_path, root), tmp_path)
    # Stage 2 keys its rows by scan (subject_acquisition), TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F.
    assert {row["participant_id"] for row in expected} == {"aa01_3TV0", "aa02_3TV0", "aa03_3TV0"}, expected
    assert plan.get("input_qc") == expected


def test_plan_rows_equal_real_run_rows_for_a_multi_acquisition_subject(main_module, monkeypatch, tmp_path):
    """REQ-SCANKEY-BDRABCZUK-DA7B7092A372, REQ-GUI-BDRABCZUK-5F4973E0425D (DEF-SCANKEY-BDRABCZUK-F4232850EEA3): aa01
    holds 3TV0 and 3TV1, --acquisition-default 3TV1 decides it: the plan's input_qc rows and subjects equal the rows
    run_cortical_tiles writes for the same command without --plan (aa01_3TV1 and aa02_3TV0, keyed by the named
    acquisition, user decision 2026-12-04 Q1).

    No orchestrator guard: the oracle run needs the real orchestrator (stage 2 script mocked); the plan runs first.
    """
    root = _morphologist_root(tmp_path, {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0",)})
    args = ("--stages", STAGE2, ACQUISITION_DEFAULT_OPTION, "3TV1")
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, root), *args)
    expected = _stage2_written_rows(main_module, monkeypatch, _config(main_module, tmp_path, root), tmp_path, *args[2:])
    assert {row["participant_id"] for row in expected} == {"aa01_3TV1", "aa02_3TV0"}, expected
    assert plan.get("input_qc") == expected
    passing = list(dict.fromkeys(row["participant_id"] for row in expected if row["qc"] == 1))
    assert plan.get("subjects") == passing, plan


@pytest.mark.usefixtures("no_stage_run")
def test_plan_input_qc_and_subjects_null_after_stage_2(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-A59FE3F6A472: the first stage comes after run_cortical_tiles: input_qc and subjects null."""
    config = _config(main_module, tmp_path, _morphologist_root(tmp_path))
    plan = _plan(main_module, monkeypatch, config, "--stages", "generate_embeddings", "put_together_embeddings")
    assert "input_qc" in plan and plan["input_qc"] is None, plan
    assert "subjects" in plan and plan["subjects"] is None, plan


@pytest.mark.usefixtures("no_stage_run")
def test_plan_subjects_are_the_passing_participants(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-A4CBA6AE5E07: subjects lists the participant_id of each qc 1 row, in row order, once."""
    raw = tmp_path / "t1subjects"
    for name in ("sub-01", "sub-03", "sub-04"):
        _write_nifti(raw / f"{name}.nii.gz")
    (raw / "sub-02.nii.gz").write_bytes(b"synthetic")
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, raw), "--stages", STAGE1, STAGE2)
    assert plan.get("subjects") == ["sub-01", "sub-03", "sub-04"], plan


@pytest.mark.usefixtures("no_stage_run")
def test_plan_acquisition_choices_leave_out_acquisition_default_holders(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-EA17D22AEFCA (TASK-ARGDISC-BDRABCZUK-D2D3B419892D, user answer 2026-12-01 Q2):
    --acquisition-default 3TV0 then 3TV2: aa01 holds 3TV0 and aa02 holds 3TV2, so neither is listed; aa03 holds
    neither name and stays listed, in natural order."""
    root = _morphologist_root(tmp_path, ACQUISITION_DEFAULT_TREE)
    defaults = [arg for name in ("3TV0", "3TV2") for arg in (ACQUISITION_DEFAULT_OPTION, name)]
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, root), "--stages", STAGE2, *defaults)
    assert plan.get("acquisition_choices") == {"aa03": ["3TV1", "3TV10"]}, plan
