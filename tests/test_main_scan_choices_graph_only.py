"""--scan-choices lines of subject folders holding no t1mri folder: the empty acquisition cell and several BIDS lines.

TASK-ARGDISC-BDRABCZUK-62ACD28D4BFD.
User answer 2026-12-02 13:30 (Q5): "a subject folder with no t1mri folder (BIDS, graph-only) leaves the acquisition
cell empty, and only those folders do. Classic subject folders always name their acquisition. A wrong empty or filled
cell exits 2." It refines Q2 (12:25: the acquisition is required).
User answer 2026-12-02 12:25 (Q3): "several lines per participant in BIDS."

- REQ-ARGDISC-BDRABCZUK-1D5465729197: a line with an empty acquisition cell and a graph_label value, for a subject
  folder holding no t1mri folder, gives stage 2 the graphs of that labelling set alone for that subject folder.
- REQ-ARGDISC-BDRABCZUK-F68AFE6613E6: a non-empty acquisition cell on the line of a subject folder holding no t1mri
  folder ends with exit status 2 before any stage.
- REQ-ARGDISC-BDRABCZUK-7CA422D74832: an empty acquisition cell on the line of a subject folder holding a t1mri folder
  ends with exit status 2 before any stage.
- REQ-ARGDISC-BDRABCZUK-654B1F72A37D: in BIDS mode, several lines of one subject folder, each with a graph_folder value
  inside a different scan, give stage 2, per scan, the graphs of that folder alone.

Labels are the text after the last underscore of the graph folder name (user answer 2026-12-02 12:02). Stage 2 is read
through the real run_cortical_tiles on the argv main.py built (tests/graph_choice_fixtures.py). Harness:
tests/main_input_autodetect_harness.py (mocked stage scripts, no terminal here). Trees: names only.
"""

from pathlib import Path

import pytest

from tests.graph_choice_fixtures import (
    CHOICES_COLUMNS,
    SCAN_CHOICES_OPTION,
    SIDES,
    assert_keeps,
    discovery_config,
    labelled_tree,
    stage2_folders,
)
from tests.main_input_autodetect_harness import (
    _assert_stopped,
    _batch,
    _config,
    _main_module_under_test,
    _run_stages,
    _stop_config,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

BIDS_SUBJECT, OTHER_BIDS_SUBJECT = "sub-01", "sub-02"
SCAN_FOLDS = "run-0/ana-0/folds/3.1"  # below a ses- folder of a graph-only (BIDS) subject folder
# sub-01 holds the labels auto and manual; sub-02 holds auto alone
TWO_LABELS = {
    BIDS_SUBJECT: (("ses-1", "sul-0_auto"), ("ses-1", "sul-0_manual")),
    OTHER_BIDS_SUBJECT: (("ses-1", "sul-0_auto"),),
}
# two scans of sub-01, each holding two graph folders of the label auto (two graphs per hemisphere per scan)
SHARED_LABEL_FOLDERS = ("deepcnn_session_auto", "sul-0_auto")
TWO_SCANS = {BIDS_SUBJECT: tuple((ses, folder) for ses in ("ses-1", "ses-2") for folder in SHARED_LABEL_FOLDERS)}
CLASSIC_ACQUISITION = "3TV0"


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _scan_folder(session: str, folder: str) -> str:
    """The graph folder ``folder`` of the scan of ``session``, relative to its BIDS subject folder."""
    return f"{session}/{SCAN_FOLDS}/{folder}"


def _bids_graph_tree(root: Path, folders: dict[str, tuple[tuple[str, str], ...]]) -> Path:
    """Lay, per graph-only subject folder, one graph per side in each (ses- folder, graph folder) of ``folders``."""
    for subject, entries in folders.items():
        for session, folder in entries:
            graph_dir = root / subject / _scan_folder(session, folder)
            for side in SIDES:
                graph = graph_dir / f"{subject}_{session}_run-0_hemi-{side}.arg"
                graph.parent.mkdir(parents=True, exist_ok=True)
                graph.touch()
                graph.with_suffix(".data").mkdir(exist_ok=True)
    return root


def _table(path: Path, rows: list[tuple[str, str, str, str]]) -> Path:
    """A --scan-choices table at ``path``: the CHOICES_COLUMNS header, then one line per row, in order."""
    lines = ["\t".join(CHOICES_COLUMNS), *("\t".join(row) for row in rows)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _bids_config(config):
    """``config`` in BIDS mode on graph discovery; returns ``config``."""
    config.dataset.bids = True  # noqa: V101
    return discovery_config(config)


def test_empty_acquisition_cell_of_a_graph_only_subject_folder_is_read(main_module, monkeypatch, tmp_path):
    """BIDS mode, no terminal: the line sub-01, empty acquisition, graph_label manual gives stage 2 sub-01's manual
    graphs alone."""
    _batch(monkeypatch)
    subjects = _bids_graph_tree(tmp_path / "subjects", TWO_LABELS)
    table = _table(tmp_path / "choices.tsv", [(BIDS_SUBJECT, "", "manual", "")])
    config = _bids_config(_config(main_module, tmp_path, subjects))
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(table))
    assert_keeps(stage2_folders(status, argv, tmp_path, subjects), BIDS_SUBJECT, _scan_folder("ses-1", "sul-0_manual"))


def test_filled_acquisition_cell_of_a_graph_only_subject_folder_exit_2(main_module, monkeypatch, tmp_path):
    """BIDS mode, no terminal: the line sub-01 (no t1mri folder) names acquisition 3TV0: exit 2 before any stage."""
    _batch(monkeypatch)
    subjects = _bids_graph_tree(tmp_path / "subjects", TWO_LABELS)
    table = _table(tmp_path / "choices.tsv", [(BIDS_SUBJECT, CLASSIC_ACQUISITION, "manual", "")])
    config = _bids_config(_stop_config(main_module, tmp_path, subjects))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(table)), expected=2)


def test_empty_acquisition_cell_of_a_classic_subject_folder_exit_2(main_module, monkeypatch, tmp_path):
    """No terminal: the line aa01 (a t1mri folder, one acquisition) leaves the acquisition cell empty beside
    graph_label manual: exit 2 before any stage."""
    _batch(monkeypatch)
    subjects = labelled_tree(tmp_path / "subjects", {"aa01": ("auto", "manual")})
    table = _table(tmp_path / "choices.tsv", [("aa01", "", "manual", "")])
    config = discovery_config(_stop_config(main_module, tmp_path, subjects))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(table)), expected=2)


def test_bids_lines_of_one_subject_folder_give_each_scan_its_graph_folder(main_module, monkeypatch, tmp_path):
    """BIDS mode, no terminal: sub-01 holds two scans (ses-1, ses-2) of two auto graph folders each. Two lines of
    sub-01 name deepcnn_session_auto in ses-1 and sul-0_auto in ses-2: stage 2 keeps those two folders alone."""
    _batch(monkeypatch)
    subjects = _bids_graph_tree(tmp_path / "subjects", TWO_SCANS)
    chosen = [_scan_folder("ses-1", "deepcnn_session_auto"), _scan_folder("ses-2", "sul-0_auto")]
    table = _table(tmp_path / "choices.tsv", [(BIDS_SUBJECT, "", "", folder) for folder in chosen])
    config = _bids_config(_config(main_module, tmp_path, subjects))
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(table))
    kept = stage2_folders(status, argv, tmp_path, subjects)
    for side in SIDES:
        folders = sorted(kept.get(BIDS_SUBJECT, {}).get(side, []))
        assert folders == chosen, f"stage 2 keeps for {BIDS_SUBJECT} side {side} the graphs of {folders}, not {chosen}"
