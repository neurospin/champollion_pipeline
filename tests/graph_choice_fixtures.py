"""Names-only Morphologist trees and stage 2 readers for the graph choice tests of TASK-ARGDISC-BDRABCZUK-62ACD28D4BFD.

Each subject folder holds one classic scan <subject>/t1mri/<acquisition> (tests/classic_acquisition_fixtures.py, empty
files, made-up subject ids). The label of a graph is the text after the last underscore of the name of the folder
holding it (user answer 2026-12-02 12:02: "the label is the text after the graph folder's LAST underscore, for example
default_session_auto -> "auto" and default_session_v2 -> "v2". Every distinct suffix among a subject's graph folders is
a candidate."); the graphs of one label make one labelling set, named by that label. Two graph folders of one label
(0_auto and deepcnn_session_auto, both auto) give one hemisphere of the scan more than one graph to keep.

stage2_folders reads, through the real run_cortical_tiles on the argv main.py built for stage 2
(tests/acquisition_choice_fixtures.py stage2_graphs_map), the graph folders stage 2 keeps. A module calling it imports
the autouse fixture tests.stage2_layout._stub_whole_brain_functions.
"""

from pathlib import Path

from tests.acquisition_choice_fixtures import stage2_graphs_map
from tests.classic_acquisition_fixtures import _add_scan
from tests.main_input_autodetect_harness import STAGE2

ACQUISITION = "3TV0"
GRAPH_LABEL_OPTION = "--graph-label"  # main.py's flag of dataset.graph_label (stage 2's own is --graph_label)
SCAN_CHOICES_OPTION = "--scan-choices"
GRAPH_LABEL_COLUMN = "graph_label"  # user answer 2026-12-02 Q2: a new graph_label column in --scan-choices
GRAPH_FOLDER_COLUMN = "graph_folder"  # user answer 2026-12-02 Q3: a new graph_folder column in --scan-choices
CHOICES_COLUMNS = ("participant_id", "acquisition", GRAPH_LABEL_COLUMN, GRAPH_FOLDER_COLUMN)
FOLDS = "folds/3.1"
FIRST_ANALYSIS = "default_analysis"
SECOND_ANALYSIS = "second_analysis"
SIDES = "LR"
REPLAY_OUTPUT = "stage2-replay"  # stage2_folders output of a replayed run, apart from the first run's


SESSION = "default_session"


def label_folder(label: str, analysis: str = FIRST_ANALYSIS, session: str = SESSION) -> str:
    """The graph folder, below an acquisition folder, of the ``session`` graphs labelled ``label`` in ``analysis``."""
    return f"{analysis}/{FOLDS}/{session}_{label}"


def labelled_tree(root: Path, labels_by_subject: dict[str, tuple[str, ...]]) -> Path:
    """Lay, per subject folder, one graph per side of each of its labels (label_folder) in one acquisition; return
    ``root``."""
    for subject, labels in labels_by_subject.items():
        for label in labels:
            _add_scan(root, subject, ACQUISITION, graph_folder=label_folder(label))
    return root


def graph_folders_tree(root: Path, folders_by_subject: dict[str, tuple[str, ...]]) -> Path:
    """Lay, per subject folder, one graph per side in each of its graph folders (below the acquisition folder) of one
    acquisition; return ``root``."""
    for subject, folders in folders_by_subject.items():
        for folder in folders:
            _add_scan(root, subject, ACQUISITION, graph_folder=folder)
    return root


def graph_path(subject: str, folder: str, side: str) -> str:
    """The path, relative to the subjects folder, of the ``side`` graph of ``subject`` in ``folder``, a graph folder
    below its acquisition folder."""
    return f"{subject}/t1mri/{ACQUISITION}/{folder}/{side}{subject}.arg"


def subject_relative(folder: str) -> str:
    """``folder``, a graph folder below the acquisition folder, as a path relative to its subject folder."""
    return f"t1mri/{ACQUISITION}/{folder}"


def discovery_config(config):
    """``config`` with stage 2 on graph discovery (dataset.path_to_graph None); returns ``config``."""
    config.dataset.path_to_graph = None  # noqa: V101
    return config


def choices_file(path: Path, rows: dict[str, dict[str, str]]) -> Path:
    """Write a --scan-choices table at ``path`` and return ``path``.

    A header line of CHOICES_COLUMNS separated by tabs, then one line per subject folder of ``rows`` (subject folder
    name -> column -> value); the acquisition column holds ACQUISITION unless given, any other column left out is empty.
    """
    lines = ["\t".join(CHOICES_COLUMNS)]
    for subject, values in rows.items():
        cells = {"participant_id": subject, "acquisition": ACQUISITION, **values}
        lines.append("\t".join(cells.get(column, "") for column in CHOICES_COLUMNS))
    path.write_text("\n".join(lines) + "\n")
    return path


def stage2_folders(
    status, argv, tmp_path: Path, subjects: Path, output: str = "stage2"
) -> dict[str, dict[str, list[str]]]:
    """Subject folder -> side -> the graph folders, relative to the subject folder, of the graphs stage 2 keeps.

    The real run_cortical_tiles writes below tmp_path/``output``; a second read in one test (a replayed run) passes
    another ``output``, since a crop marker left by the first read makes stage 2 run no crop. Fails when stage 2 did
    not run, or when the real run_cortical_tiles built no single --graphs map from its argv.
    """
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"
    graphs = stage2_graphs_map(argv[STAGE2], tmp_path / output)
    kept: dict[str, dict[str, list[str]]] = {}
    for entry in graphs.values():
        for side in SIDES:
            for graph in entry.get(side, []):
                parts = Path(graph).resolve().relative_to(subjects.resolve()).parts
                kept.setdefault(parts[0], {}).setdefault(side, []).append("/".join(parts[1:-1]))
    return kept


def answer_last_named(monkeypatch, terminal, answers: dict[str, str]) -> tuple[list[str], list[str]]:
    """Answer each prompt with the answer of the subject folder of ``answers`` named last in it, else end of input.

    The text written since the previous read is the prompt; the question naming the subject folder asked comes last,
    after any notice about the subject folders a NAME* answer decided. Returns (prompts, subject folders answered), both
    in reading order. Shared with tests/test_main_acquisition_choice_default.py.
    """
    prompts: list[str] = []
    asked: list[str] = []

    def readline(*_args) -> str:
        terminal.stdin.reads += 1
        prompt = terminal.written()[sum(len(text) for text in prompts) :]
        prompts.append(prompt)
        named = [(prompt.rfind(subject), subject) for subject in answers if subject in prompt]
        if not named:
            return ""
        subject = max(named)[1]
        asked.append(subject)
        return f"{answers[subject]}\n"

    monkeypatch.setattr(terminal.stdin, "readline", readline)
    return prompts, asked


def assert_keeps(kept: dict[str, dict[str, list[str]]], subject: str, folder: str) -> None:
    """Stage 2 keeps for ``subject``, on each side, the one graph of ``folder`` (relative to the subject folder)."""
    for side in SIDES:
        folders = kept.get(subject, {}).get(side, [])
        assert folders == [folder], f"stage 2 keeps for {subject} side {side} the graphs of {folders}, not {folder}"
