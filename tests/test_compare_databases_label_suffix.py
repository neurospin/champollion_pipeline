"""Compare databases campaign labels follow the stage 2 label rule (TASK-ARGDISC-BDRABCZUK-74FED4862803).

Without --path_to_graph_a / --path_to_graph_b, a campaign reads the discovered graphs whose holding folder's name has
the campaign's label as the text after its last underscore: --label_a manual reads the graphs of a base2018_manual
folder, and folders sharing that text (sul-0_auto, deepcnn_session_auto) make one campaign. A folder name without an
underscore (folds/3.1) has no label. The stop on a label without graph names the labels found, not the folder names.

Synthetic trees only (tests/morphologist_layout_fixtures.py plus empty .arg files); ``soma.aims`` is replaced by a fake
reader that records each path read, so no graph is opened. --njobs 1 keeps the joblib workers in this process.

Requirements: REQ-ARGDISC-BDRABCZUK-079B1B2D9B7B (label = text after the last underscore of the graph folder name),
REQ-ARGDISC-BDRABCZUK-851D33E36243 (the ERROR names the labels found).
"""

import logging
import re

import pytest

from compare_databases import CompareDatabases
from tests.log_assertions import COMPARE_LOGGER_NAME
from tests.morphologist_layout_fixtures import (
    CLI_LABELLED_SUBJECTS,
    CLI_SUBJECTS,
    HEMISPHERES,
    build_classic_tree,
)
from tests.test_compare_databases_discovery import (
    CLI_SET,
    SULCUS,
    _add_cli_labelling_set,
    _cli_graph,
    _csv_row,
    _databases,
    _install_fake_aims,
    _messages,
    _parse,
    _relative_reads,
    _status,
    _two_set_cli_reads,
    _two_set_cli_tree,
)

AUTO_FOLDER = CLI_SET
MANUAL_FOLDER = "base2018_manual"
SECOND_AUTO_FOLDER = "deepcnn_session_auto"


@pytest.fixture
def fake_aims(monkeypatch):
    """The discovery tests' fake ``soma.aims`` reader, installed where the compare databases mode reads graphs."""
    return _install_fake_aims(monkeypatch)


def _auto_and_manual_tree(root):
    """morphologist-cli tree: sub-01 holds sul-0_auto graphs; sub-01 and sub-02 hold base2018_manual graphs."""
    return _two_set_cli_tree(root, MANUAL_FOLDER)


def _names_word(message: str, word: str) -> bool:
    """True when word stands alone in message: not preceded by a word character or a hyphen (so not sul-0_auto)."""
    return re.search(rf"(?<![\w-]){re.escape(word)}\b", message) is not None


# --------------------------------------------------------------------------- #
# REQ-ARGDISC-BDRABCZUK-079B1B2D9B7B: the label is the text after the last underscore
# --------------------------------------------------------------------------- #


def test_label_suffix_reads_the_graphs_of_each_campaign(tmp_path, fake_aims):
    """--label_a auto reads the sul-0_auto graphs, --label_b manual the base2018_manual graphs; nothing else."""
    root = _auto_and_manual_tree(tmp_path / "subjects")
    output = tmp_path / "db.csv"
    script = _databases(root, output, "--label_a=auto", "--label_b=manual")

    assert _status(script) == 0
    assert _relative_reads(fake_aims, root) == _two_set_cli_reads(MANUAL_FOLDER)
    row = _csv_row(output, SULCUS)
    assert (row["N_auto"], row["N_manual"]) == (str(len(CLI_LABELLED_SUBJECTS)), str(len(CLI_SUBJECTS)))


def test_full_folder_name_as_label_finds_no_graph(tmp_path, fake_aims):
    """--label_a base2018_manual is a folder name, not a label: exit status 2, no graph read, no CSV."""
    root = _auto_and_manual_tree(tmp_path / "subjects")
    output = tmp_path / "db.csv"
    script = _databases(root, output, f"--label_a={MANUAL_FOLDER}", "--label_b=auto")

    assert _status(script) == 2
    assert fake_aims.read_paths == []
    assert not output.exists()


def test_folders_sharing_a_label_make_one_campaign(tmp_path, fake_aims):
    """sub-01's sul-0_auto and sub-02's deepcnn_session_auto graphs are both campaign auto."""
    root = _auto_and_manual_tree(tmp_path / "subjects")
    unlabelled_before = [subject for subject in CLI_SUBJECTS if subject not in CLI_LABELLED_SUBJECTS]
    _add_cli_labelling_set(root, unlabelled_before, SECOND_AUTO_FOLDER)
    output = tmp_path / "db.csv"
    script = _databases(root, output, "--label_a=auto", "--label_b=manual")

    assert _status(script) == 0
    auto_reads = [path for path in _relative_reads(fake_aims, root) if f"/{MANUAL_FOLDER}/" not in path]
    expected = [_cli_graph(s, hemi, AUTO_FOLDER) for s in CLI_LABELLED_SUBJECTS for hemi in HEMISPHERES] + [
        _cli_graph(s, hemi, SECOND_AUTO_FOLDER) for s in unlabelled_before for hemi in HEMISPHERES
    ]
    assert auto_reads == sorted(expected)
    assert _csv_row(output, SULCUS)["N_auto"] == str(len(CLI_SUBJECTS))


def test_folder_without_underscore_is_in_no_campaign(tmp_path, fake_aims):
    """The classic folds/3.1 graphs have no label: --label_a 3.1 finds no graph, exit status 2, nothing read."""
    root = build_classic_tree(tmp_path / "subjects")
    output = tmp_path / "db.csv"
    script = _databases(root, output, "--label_a=3.1", "--label_b=auto")

    assert _status(script) == 2
    assert fake_aims.read_paths == []


def test_compare_databases_script_reads_campaigns_by_label_suffix(tmp_path, fake_aims):
    """src/compare_databases.py with --label_a auto --label_b manual writes both campaigns' counts."""
    root = _auto_and_manual_tree(tmp_path / "subjects")
    output = tmp_path / "db.csv"
    argv = ["--labeled_subjects_dir", str(root), "--njobs", "1", "--output", str(output)]
    script = _parse(CompareDatabases(), [*argv, "--label_a=auto", "--label_b=manual"])

    assert _status(script) == 0
    row = _csv_row(output, SULCUS)
    assert (row["N_auto"], row["N_manual"]) == (str(len(CLI_LABELLED_SUBJECTS)), str(len(CLI_SUBJECTS)))


# --------------------------------------------------------------------------- #
# REQ-ARGDISC-BDRABCZUK-851D33E36243: the ERROR names the labels found
# --------------------------------------------------------------------------- #


def test_error_names_the_labels_found(tmp_path, fake_aims, caplog):
    """--label_a v2 matches nothing: the ERROR names v2 and the labels auto and manual, as words of their own."""
    caplog.set_level(logging.ERROR, logger=COMPARE_LOGGER_NAME)
    root = _auto_and_manual_tree(tmp_path / "subjects")
    script = _databases(root, tmp_path / "db.csv", "--label_a=v2", "--label_b=manual")

    assert _status(script) == 2
    errors = [message for message in _messages(caplog, logging.ERROR) if _names_word(message, "v2")]
    assert any(_names_word(message, "auto") and _names_word(message, "manual") for message in errors), errors
