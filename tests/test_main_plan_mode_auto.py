"""champollion-pipeline --plan --auto: the plan shows the acquisition pick --auto would make, not an open choice.

Task TASK-AUTO-BDRABCZUK-0FFCBC7E0492 (epic TASK-AUTO-BDRABCZUK-B262DBBB83BD); user decision 2026-12-08: with --plan
and --auto, the plan shows the picks --auto would make instead of the open choices. The pick is the first acquisition
folder in natural order (3TV2 before 3TV10), as main.py --auto writes it (TASK-AUTO-BDRABCZUK-C40410303DF5).

Choices made at red (shape of acquisition_choices, schema_version 1 kept): with --auto each subject folder still
undecided after the --scan-choices lines and the --acquisition-default values maps to a one-item list holding its
pick, so a schema 1 reader still reads a list of acquisition folder names; an open choice always lists two names or
more, so a one-item list is never an open choice. The input_qc rows follow the picks, as the --auto run writes them.

Red pass 2, user decision 2026-12-08: the plan under --auto matches exactly what the --auto run processes, so the
input_qc rows also follow the BIDS filter picks (only the first ses-, run- or ana- folder in natural order,
REQ-AUTO-BDRABCZUK-C050D19893BD) and the graph picks of scan_choice_graphs.choose_graphs (the first labelling set and
the first graph folder, Task TASK-AUTO-BDRABCZUK-46E70297B19A); the plan JSON keeps schema 1 and adds no key. Each
input_qc test compares the plan with the rows run_cortical_tiles writes for the same command without --plan, and names
the scans the oracle must hold, so a wrong oracle fails too.

Red fix pass (like with like): the plan and the oracle read the same tree and the same output. The BIDS and graph
discovery trees sit below no derivatives folder, so each gets an existing stage 2 output folder, and the oracle writes
its input_qc.tsv there (same_output); the BIDS trees hold their scan skeletons before the plan runs, since the oracle's
skeleton stub (tests/conftest.py) lays them only during the run after the plan.

Out of scope: --session non-empty (acquisition_choices stays the empty object, REQ-SCANKEY-BDRABCZUK-4C93EAC1900F).

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only; subject ids
are made up.
"""

from pathlib import Path

import pytest

from tests.acquisition_choice_fixtures import SCAN_CHOICES_OPTION, bids_tree, scan_choices_file
from tests.graph_choice_fixtures import discovery_config, graph_folders_tree, labelled_tree
from tests.main_input_autodetect_harness import (
    STAGE2,
    _batch,
    _config,
    _main_module_under_test,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.stage2_skeletons import lay_scan_skeletons
from tests.test_main_plan_mode import _stage2_written_rows, no_stage_run  # noqa: F401, V103 - usefixtures
from tests.test_main_plan_mode_choices import _morphologist_root, _plan

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
ACQUISITION_DEFAULT_OPTION = "--acquisition-default"
# aa01: natural order 3TV2 before 3TV10 (a plain string sort puts 3TV10 first); bb02: 3TV0 before 3TV1.
OPEN_ACQUISITIONS = {"aa01": ("3TV10", "3TV2"), "bb02": ("3TV1", "3TV0"), "cc03": ("3TV0",)}
FIRST_ACQUISITION = {"aa01": "3TV2", "bb02": "3TV0"}
LINED = {"bb02": "3TV1"}  # a --scan-choices line deciding bb02: left out of acquisition_choices
ANSWERS_FILE_GLOB = "scan_choices_*.tsv"
# BIDS mode: entity (DatasetConfig field) -> (folder prefix, index in a (ses, run, ana) scan). Each graph-only subject
# folder holds one scan per number of BIDS_NUMBERS for that entity; natural order puts X-2 before X-10.
BIDS_ENTITIES = {"session": ("ses-", 0), "run": ("run-", 1), "analysis": ("ana-", 2)}
BIDS_BASE_SCAN = ("ses-1", "run-0", "ana-0")
BIDS_NUMBERS = (10, 2)
BIDS_FIRST = 2
BIDS_SUBJECTS = ("sub-01", "sub-02")
# Graph discovery (tests/graph_choice_fixtures.py): aa01 and aa02 each hold two labelling sets (aa01: v10 and v2,
# natural order v2 first); aa01 holds one graph per side in two graph folders (analysis2 first), aa02 in one.
LABEL_SETS = {"aa01": ("v10", "v2"), "aa02": ("auto", "manual")}
FIRST_FOLDER = "analysis2/folds/3.1/0_auto"
GRAPH_FOLDERS = {"aa01": ("analysis10/folds/3.1/0_auto", FIRST_FOLDER), "aa02": (FIRST_FOLDER,)}
GRAPH_SCANS = {"aa01_3TV0", "aa02_3TV0"}  # stage 2 keys its rows <subject>_<acquisition>; the fixtures' acquisition
TILES_OUTPUT = "tiles"  # the stage 2 output folder of the trees below no derivatives folder


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    """cli.py under a private module name; no_stage_run (tests/test_main_plan_mode.py) guards its orchestrator."""
    return _main_module_under_test(monkeypatch, tmp_path)


def _with_output(config, tmp_path: Path):
    """``config`` with an existing stage 2 output folder below tmp_path (no dataset root to infer one from)."""
    output = tmp_path / TILES_OUTPUT
    output.mkdir(exist_ok=True)
    config.dataset.cortical_tiles_output = str(output)  # noqa: V101
    return config


def _answers_files(tmp_path: Path) -> list[Path]:
    """The scan choices answers files written below ``tmp_path``."""
    return sorted(tmp_path.rglob(ANSWERS_FILE_GLOB))


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("stream", ["batch", "terminal"])
def test_plan_auto_maps_each_open_subject_folder_to_its_first_acquisition(main_module, monkeypatch, tmp_path, stream):
    """--plan --auto, empty --session, no --acquisition-default: aa01 and bb02 map to a one-item list holding their
    first acquisition folder in natural order; cc03, one acquisition folder, is left out. Nothing is read from standard
    input, on a terminal too, and no answers file is written (REQ of this Task)."""
    terminal = _batch(monkeypatch) if stream == "batch" else _terminal(monkeypatch)
    config = _config(main_module, tmp_path, _morphologist_root(tmp_path, OPEN_ACQUISITIONS))
    plan = _plan(main_module, monkeypatch, config, "--stages", STAGE2, AUTO_OPTION)
    expected = {subject: [name] for subject, name in FIRST_ACQUISITION.items()}
    assert plan.get("acquisition_choices") == expected, plan
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} reads from standard input with --plan --auto"
    assert _answers_files(tmp_path) == [], "--plan --auto wrote a scan choices answers file"


@pytest.mark.usefixtures("no_stage_run")
def test_plan_auto_leaves_out_subject_folders_decided_by_scan_choices_lines(main_module, monkeypatch, tmp_path):
    """--plan --auto with a --scan-choices line for bb02: only aa01 is listed, with its pick 3TV2 (REQ of this
    Task)."""
    _batch(monkeypatch)
    choices = scan_choices_file(tmp_path / "choices.tsv", LINED)
    config = _config(main_module, tmp_path, _morphologist_root(tmp_path, OPEN_ACQUISITIONS))
    plan = _plan(main_module, monkeypatch, config, "--stages", STAGE2, SCAN_CHOICES_OPTION, str(choices), AUTO_OPTION)
    assert plan.get("acquisition_choices") == {"aa01": ["3TV2"]}, plan


@pytest.mark.usefixtures("no_stage_run")
def test_plan_auto_leaves_out_subject_folders_decided_by_acquisition_default(main_module, monkeypatch, tmp_path):
    """--plan --auto with --acquisition-default 3TV1: bb02 holds 3TV1 and is decided by it; only aa01 is listed,
    with its pick 3TV2 (REQ of this Task)."""
    _batch(monkeypatch)
    config = _config(main_module, tmp_path, _morphologist_root(tmp_path, OPEN_ACQUISITIONS))
    args = ("--stages", STAGE2, ACQUISITION_DEFAULT_OPTION, "3TV1", AUTO_OPTION)
    plan = _plan(main_module, monkeypatch, config, *args)
    assert plan.get("acquisition_choices") == {"aa01": ["3TV2"]}, plan


def test_plan_auto_input_qc_rows_equal_auto_run_rows(main_module, monkeypatch, tmp_path):
    """--plan --auto: the input_qc rows are the rows run_cortical_tiles writes for the same command without --plan,
    keyed by the picked acquisition folders (aa01_3TV2, bb02_3TV0, cc03_3TV0), and subjects follows them (REQ of this
    Task).

    The plan runs first; the oracle run without --plan needs the real orchestrator (stage 2 script mocked).
    """
    _batch(monkeypatch)
    root = _morphologist_root(tmp_path, OPEN_ACQUISITIONS)
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, root), "--stages", STAGE2, AUTO_OPTION)
    config = _config(main_module, tmp_path, root)
    expected = _stage2_written_rows(main_module, monkeypatch, config, tmp_path, AUTO_OPTION)
    assert {row["participant_id"] for row in expected} == {"aa01_3TV2", "bb02_3TV0", "cc03_3TV0"}, expected
    assert plan.get("input_qc") == expected
    passing = list(dict.fromkeys(row["participant_id"] for row in expected if row["qc"] == 1))
    assert plan.get("subjects") == passing, plan


def _bids_root(tmp_path: Path, entity: str) -> Path:
    """Graph-only BIDS subject folders, each holding one scan per number of BIDS_NUMBERS for ``entity``, with both
    skeletons of each scan beside its graphs."""
    index = BIDS_ENTITIES[entity][1]
    prefix = BIDS_ENTITIES[entity][0]
    scans = tuple(
        tuple(f"{prefix}{number}" if i == index else part for i, part in enumerate(BIDS_BASE_SCAN))
        for number in BIDS_NUMBERS
    )
    root = bids_tree(tmp_path / "s", {subject: scans for subject in BIDS_SUBJECTS})
    for subject in BIDS_SUBJECTS:
        lay_scan_skeletons(root / subject)
    return root


def _bids_config(main_module, tmp_path: Path, root: Path):
    """A BIDS-mode configuration on graph discovery (the classic t1mri default graph folder does not apply), with an
    existing stage 2 output folder."""
    config = _with_output(_config(main_module, tmp_path, root), tmp_path)
    config.dataset.bids = True
    config.dataset.path_to_graph = None
    return config


def _assert_plan_rows_equal_auto_run_rows(main_module, monkeypatch, tmp_path, make_config, scans: set[str]) -> None:
    """--plan --auto: input_qc equals the rows run_cortical_tiles writes for the command without --plan, and subjects
    follows them. ``make_config`` returns a fresh configuration (the run changes the one it is given); ``scans`` is the
    set of participant_id the oracle must hold. The oracle writes to the run's own output folder, after the plan."""
    _batch(monkeypatch)
    plan = _plan(main_module, monkeypatch, make_config(), "--stages", STAGE2, AUTO_OPTION)
    expected = _stage2_written_rows(main_module, monkeypatch, make_config(), tmp_path, AUTO_OPTION, same_output=True)
    assert {row["participant_id"] for row in expected} == scans, f"the oracle is wrong: {expected}"
    assert plan.get("input_qc") == expected, f"plan input_qc {plan.get('input_qc')!r}, run rows {expected!r}"
    passing = list(dict.fromkeys(row["participant_id"] for row in expected if row["qc"] == 1))
    assert plan.get("subjects") == passing, plan


@pytest.mark.parametrize("entity", list(BIDS_ENTITIES))
def test_plan_auto_bids_input_qc_keeps_first_folder_rows(main_module, monkeypatch, tmp_path, entity):
    """--plan --auto, BIDS mode, two ses- (run-, ana-) folders per graph-only subject folder and that option empty: the
    input_qc rows are those of the scans in the first folder in natural order (X-2), one per subject folder, keyed
    <subject>_<ses>_<run>_<ana> as the --auto run writes them; the plan does not keep the X-10 scans (REQs of this
    Task, one per entity)."""
    root = _bids_root(tmp_path, entity)
    prefix, index = BIDS_ENTITIES[entity]
    first = (f"{prefix}{BIDS_FIRST}" if i == index else part for i, part in enumerate(BIDS_BASE_SCAN))
    scan = "_".join(first)
    scans = {f"{subject}_{scan}" for subject in BIDS_SUBJECTS}
    _assert_plan_rows_equal_auto_run_rows(
        main_module, monkeypatch, tmp_path, lambda: _bids_config(main_module, tmp_path, root), scans
    )


def _graph_config(main_module, tmp_path: Path, root: Path):
    """A maker of fresh graph discovery configurations on ``root``, with an existing stage 2 output folder."""
    return lambda: _with_output(discovery_config(_config(main_module, tmp_path, root)), tmp_path)


def test_plan_auto_input_qc_lists_scans_of_open_labelling_sets(main_module, monkeypatch, tmp_path):
    """--plan --auto on graph discovery, aa01 and aa02 each holding two labelling sets and undecided: input_qc lists
    the rows of aa01_3TV0 and aa02_3TV0, as the --auto run writes them after picking the first labelling set (REQ of
    this Task)."""
    root = labelled_tree(tmp_path / "subjects", LABEL_SETS)
    _assert_plan_rows_equal_auto_run_rows(
        main_module, monkeypatch, tmp_path, _graph_config(main_module, tmp_path, root), GRAPH_SCANS
    )


def test_plan_auto_input_qc_lists_scans_of_open_graph_folders(main_module, monkeypatch, tmp_path):
    """--plan --auto on graph discovery, aa01 holding one graph per side in two graph folders: input_qc lists the rows
    of aa01_3TV0 and aa02_3TV0, as the --auto run writes them after picking the first graph folder (REQ of this
    Task)."""
    root = graph_folders_tree(tmp_path / "subjects", GRAPH_FOLDERS)
    _assert_plan_rows_equal_auto_run_rows(
        main_module, monkeypatch, tmp_path, _graph_config(main_module, tmp_path, root), GRAPH_SCANS
    )
