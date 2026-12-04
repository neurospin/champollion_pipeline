"""main.py keeps several t1mri acquisition folders of one classic subject folder, each with its own crop key.

TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F, user decision 2026-11-30 14:08: once cortical_tiles keys a classic scan by its
subject plus its t1mri acquisition folder (cortical_tiles TASK-ARGDISC-BDRABCZUK-603F3B14D076, gitlink bumped by this
Task), the one-acquisition-per-subject limit of Task TASK-ARGDISC-BDRABCZUK-1975F8F58041 is lifted: an acquisition
prompt answer or a --session value that keeps 3TV0 and 3TV5 of one subject folder keeps both. Stages 3 to 5 are not
tested here (one embedding row per scan needs TASK-ARGDISC-BDRABCZUK-7A1164DDE2C1).

The crop key spelling is cortical_tiles' own: the tests compare with skip_list.session_key of the checkout, they never
restate it.

- REQ-ARGDISC-BDRABCZUK-883DD16834E6 (user rule): two acquisitions of one subject folder reach stage 2 under two crop
  keys, each the cortical_tiles session key of its graphs.
- REQ-ARGDISC-BDRABCZUK-8118E158F327 (supersedes 93856510BA9F): outside BIDS mode the pipeline scan key of a graph
  equals the cortical_tiles session key.
- REQ-ARGDISC-BDRABCZUK-E14D5B1203FD (supersedes 84A1211DEFA0, 06FBEC7B0E59, 30263F4A500D): an answer selecting two
  acquisition folders (or *) gives stage 2 both.
- REQ-ARGDISC-BDRABCZUK-AACC9BA6167F: the acquisition prompt says names may be separated by commas.
- REQ-ARGDISC-BDRABCZUK-8208E6802FF5 (supersedes 2CA368F2110F): a --session value keeping two acquisition folders of
  an undecided subject folder gives stage 2 both, with or without a terminal.
- REQ-ARGDISC-BDRABCZUK-DA2F697EB288: the headless stop (empty --session) no longer asks for one acquisition folder
  per subject folder.
- REQ-ARGDISC-BDRABCZUK-907A876F5D86: the replay config repeats an answer selecting two acquisition folders.

User decision 2026-12-03 10:45 (Q1): the --scan-choices file may hold several lines of one participant_id, each keeping
its acquisition folder.

- REQ-ARGDISC-BDRABCZUK-097B1A04DB8A (supersedes B2983345405B): the lines of a subject folder give stage 2 the
  acquisition folders on those lines alone.
- REQ-ARGDISC-BDRABCZUK-408B9AA88682 (supersedes 7DC95BA82CE0): stage 2 --scan-choices omits each graph of a named
  subject folder whose acquisition folder is on no line of that subject folder.
- REQ-ARGDISC-BDRABCZUK-3AB49F96E476 (supersedes 491848669767): the replay config repeats those lines.

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts); stage 2 maps read by the real
run_cortical_tiles (tests/acquisition_choice_fixtures.py). Trees: names only, synthetic subject ids.
"""

import csv
from pathlib import Path

import pytest
from cortical_tiles.brainvisa.utils.skip_list import session_key

from champollion_pipeline.file_indexer.scan_id import scan_key
from champollion_pipeline.utils.scan_choices import read_scan_choices, write_scan_choices
from tests.acquisition_choice_fixtures import (
    ANSWER_EVERY,
    MAIN_GRAPH_FOLDER,
    SCAN_CHOICES_OPTION,
    SESSION_OPTION,
    classic_tree,
    graph_folders,
    replay_file,
    stage2_graphs_map,
)
from tests.main_input_autodetect_harness import (
    STAGE2,
    _assert_stopped,
    _batch,
    _config,
    _error_messages,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _streams,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.test_main_scan_choices import _replayed_stage2_acquisitions
from tests.test_run_cortical_tiles_graph_discovery import _output, _parsed, _run

pytestmark = pytest.mark.unit  # noqa: V107

SUBJECT = "aa01"
# aa01 alone has a choice (3TV0 and 3TV5); aa02 holds one acquisition folder.
TWO_FOR_ONE_SUBJECT = {SUBJECT: ("3TV0", "3TV5"), "aa02": ("3TV0",)}
# --session 3TV0|3TV5 equals no folder name: it keeps 3TV0 and 3TV5 of aa01, leaves 3TV1 out.
THREE_FOR_ONE_SUBJECT = {SUBJECT: ("3TV0", "3TV1", "3TV5"), "aa02": ("3TV0",)}
SESSION_KEEPING_TWO = "3TV0|3TV5"
KEPT_BOTH = {(SUBJECT, "3TV0"), (SUBJECT, "3TV5"), ("aa02", "3TV0")}
TWO_NAMED = "3TV0,3TV5"
ONE_PER_SUBJECT_TEXT = "one acquisition folder per subject folder"
COMMA_TEXT = "separated by commas"
ACQUISITION_DEPTH = 2  # <subject>/t1mri/<acquisition>
SIDES = "LR"
STREAMS = pytest.mark.parametrize(
    "ttys", [(False, True), (True, False), (True, True)], ids=["stdin_not_tty", "stdout_not_tty", "terminal"]
)

# Classic graph paths of SUBJECT: in an acquisition folder (relative and absolute), in default_acquisition, in a
# Morphologist folder right below t1mri, and in no t1mri folder.
ACQUISITION_GRAPH = f"{SUBJECT}/t1mri/3TV0/{MAIN_GRAPH_FOLDER}/L{SUBJECT}.arg"
OTHER_ACQUISITION_GRAPH = f"{SUBJECT}/t1mri/3TV5/{MAIN_GRAPH_FOLDER}/L{SUBJECT}.arg"
CLASSIC_GRAPHS = [
    ACQUISITION_GRAPH,
    f"/data/subjects/{SUBJECT}/t1mri/3TV10/{MAIN_GRAPH_FOLDER}/R{SUBJECT}.arg",
    f"{SUBJECT}/t1mri/default_acquisition/{MAIN_GRAPH_FOLDER}/L{SUBJECT}.arg",
    f"{SUBJECT}/t1mri/folds/3.1/L{SUBJECT}.arg",
    f"{SUBJECT}/default_analysis/folds/3.1/L{SUBJECT}.arg",
]
CLASSIC_GRAPH_IDS = ["acquisition", "absolute_acquisition", "default_acquisition", "folds_below_t1mri", "no_t1mri"]

# --scan-choices lines: two of aa01 (3TV0, 3TV5), one of aa02 (3TV1); 3TV1 of aa01 and 3TV0 of aa02 on no line.
LINED = (("aa01", "3TV0"), ("aa01", "3TV5"), ("aa02", "3TV1"))
LINED_TREE = {SUBJECT: ("3TV0", "3TV1", "3TV5"), "aa02": ("3TV0", "3TV1")}


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _stage2_acquisitions(status, argv, tmp_path: Path, subjects: Path) -> set[tuple[str, str]]:
    """(subject folder, acquisition folder) of each graph stage 2 keeps; fails when stage 2 did not run."""
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"
    return graph_folders(stage2_graphs_map(argv[STAGE2], tmp_path / "stage2"), subjects, ACQUISITION_DEPTH)


def _crop_keys(graphs: dict, subjects: Path, subject: str) -> dict[str, set[tuple[str, str]]]:
    """Acquisition folder of ``subject`` -> the (entry key, graph path) pairs of its graphs in a --graphs map."""
    result: dict[str, set[tuple[str, str]]] = {}
    for key, entry in graphs.items():
        for side in SIDES:
            for graph in entry.get(side, []):
                parts = Path(graph).resolve().relative_to(subjects.resolve()).parts
                if parts[0] == subject:
                    result.setdefault(parts[ACQUISITION_DEPTH], set()).add((key, graph))
    return result


def _lines_file(path: Path, lines: tuple[tuple[str, str], ...]) -> Path:
    """Write a --scan-choices table at ``path``, one (participant_id, acquisition) line per item; return ``path``."""
    rows = (("participant_id", "acquisition"), *lines)
    path.write_text("".join(f"{subject}\t{acquisition}\n" for subject, acquisition in rows))
    return path


def _read_lines(path: Path) -> set[tuple[str, str]]:
    """(participant_id, acquisition) of each line of a --scan-choices table."""
    with path.open(encoding="utf-8", newline="") as stream:
        return {(row["participant_id"], row["acquisition"]) for row in csv.DictReader(stream, delimiter="\t")}


# ====================== User rule: two acquisitions of one subject folder, two crop keys ======================


def test_two_acquisitions_of_one_subject_get_two_crop_keys(main_module, monkeypatch, tmp_path):
    """aa01's answer 3TV0,3TV5: stage 2 lists the graphs of both, under two keys, each cortical_tiles' session key."""
    _terminal(monkeypatch, TWO_NAMED)
    subjects = classic_tree(tmp_path / "s", TWO_FOR_ONE_SUBJECT, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    assert STAGE2 in argv, f"stage 2 did not run after the answer {TWO_NAMED!r} (exit status {status})"
    by_acquisition = _crop_keys(stage2_graphs_map(argv[STAGE2], tmp_path / "stage2"), subjects, SUBJECT)
    assert set(by_acquisition) == {"3TV0", "3TV5"}, f"stage 2 lists {SUBJECT}'s acquisitions {sorted(by_acquisition)}"
    keys = {name: {key for key, _ in pairs} for name, pairs in by_acquisition.items()}
    assert keys["3TV0"].isdisjoint(keys["3TV5"]), f"3TV0 and 3TV5 share a crop key: {keys}"
    for pairs in by_acquisition.values():
        for key, graph in pairs:
            expected = session_key(SUBJECT, graph, False)
            assert key == expected, f"crop key {key!r} of {graph}, cortical_tiles session key {expected!r}"


# ====================== The pipeline scan key outside BIDS mode ======================


@pytest.mark.parametrize("path", CLASSIC_GRAPHS, ids=CLASSIC_GRAPH_IDS)
def test_scan_key_outside_bids_equals_cortical_tiles_session_key(path):
    """Outside BIDS mode, scan_key of a classic graph path equals cortical_tiles' session_key of that path."""
    assert session_key(SUBJECT, ACQUISITION_GRAPH, False) != SUBJECT, (
        "the cortical_tiles checkout keys a classic acquisition graph by the subject alone: external/cortical_tiles "
        "is not bumped to the classic acquisition key (cortical_tiles TASK-ARGDISC-BDRABCZUK-603F3B14D076)"
    )
    expected = session_key(SUBJECT, path, False)
    assert scan_key(SUBJECT, path, False) == expected, f"scan key of {path}, cortical_tiles session key {expected!r}"


def test_two_acquisition_graphs_get_two_scan_keys():
    """Outside BIDS mode, graphs of 3TV0 and 3TV5 of one subject folder get two pipeline scan keys."""
    first, second = (scan_key(SUBJECT, path, False) for path in (ACQUISITION_GRAPH, OTHER_ACQUISITION_GRAPH))
    assert first != second, f"3TV0 and 3TV5 of {SUBJECT} share the scan key {first!r}"


# ====================== Interactive: an answer selecting several acquisition folders ======================


@pytest.mark.parametrize("answer", [TWO_NAMED, ANSWER_EVERY], ids=["two_named", "answer_every"])
def test_answer_selecting_two_acquisitions_feeds_stage2_both(main_module, monkeypatch, tmp_path, answer):
    """aa01 answers 3TV0,3TV5 (or *): one answer read, stage 2 keeps both acquisition folders of aa01."""
    terminal = _terminal(monkeypatch, answer)
    subjects = classic_tree(tmp_path / "s", TWO_FOR_ONE_SUBJECT, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read after the answer {answer!r}"
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == KEPT_BOTH, f"stage 2 keeps {sorted(kept)}"


def test_acquisition_prompt_states_comma_separated_answer(main_module, monkeypatch, tmp_path):
    """The acquisition prompt of aa01 contains the text 'separated by commas'."""
    terminal = _terminal(monkeypatch, "3TV0")
    _run_stages(
        main_module, monkeypatch, _config(main_module, tmp_path, classic_tree(tmp_path / "s", TWO_FOR_ONE_SUBJECT))
    )
    written = terminal.written()
    assert SUBJECT in written, f"no acquisition prompt naming {SUBJECT}: {written!r}"
    assert COMMA_TEXT in written, f"the acquisition prompt lacks {COMMA_TEXT!r}: {written!r}"


# ====================== --session keeping several acquisition folders of one subject folder ======================


@STREAMS
def test_session_keeping_two_acquisitions_feeds_stage2_both(main_module, monkeypatch, tmp_path, ttys):
    """--session 3TV0|3TV5 keeps 3TV0 and 3TV5 of aa01: no answer read, stage 2 keeps both, with or without a
    terminal."""
    terminal = _streams(monkeypatch, *ttys)
    subjects = classic_tree(tmp_path / "s", THREE_FOR_ONE_SUBJECT, MAIN_GRAPH_FOLDER)
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, SESSION_OPTION, SESSION_KEEPING_TWO)
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} answers read although --session was given"
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == KEPT_BOTH, f"stage 2 keeps {sorted(kept)}"


# ====================== Headless stop without --session ======================


def test_headless_stop_lacks_one_per_subject_text(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """No terminal, no --session, aa01 with two acquisition folders: exit 2, no ERROR asks for one per subject."""
    _batch(monkeypatch)
    config = _stop_config(main_module, tmp_path, classic_tree(tmp_path / "s", TWO_FOR_ONE_SUBJECT))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config), expected=2)
    messages = _error_messages(pipeline_caplog)
    assert messages, "the stop logged no ERROR record"
    stale = [message for message in messages if ONE_PER_SUBJECT_TEXT in message]
    assert not stale, f"ERROR records still contain {ONE_PER_SUBJECT_TEXT!r}: {stale}"


# ====================== Replay ======================


def test_replay_gives_stage2_both_answered_acquisitions(main_module, monkeypatch, tmp_path):
    """The replay config of a run answered 3TV0,3TV5, run again without a terminal: stage 2 keeps both again."""
    _terminal(monkeypatch, TWO_NAMED)
    subjects = classic_tree(tmp_path / "s", TWO_FOR_ONE_SUBJECT, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    assert STAGE2 in argv, f"the answered run did not reach stage 2 (exit status {status})"
    replay = replay_file(tmp_path)

    _batch(monkeypatch)
    status, argv = _run_stages(main_module, monkeypatch, None, "--config", str(replay))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == KEPT_BOTH, f"the replayed run's stage 2 keeps {sorted(kept)}"


# ====================== --scan-choices: several lines of one subject folder (2026-12-03 Q1) ======================


def test_read_scan_choices_keeps_each_acquisition_of_one_subject(tmp_path):
    """Two lines of aa01 (3TV0, 3TV5) and one of aa02 are read without refusal; written back, each line is kept."""
    choices = read_scan_choices(str(_lines_file(tmp_path / "choices.tsv", LINED)))
    write_scan_choices(str(tmp_path / "written.tsv"), choices)
    assert _read_lines(tmp_path / "written.tsv") == set(LINED)


def test_scan_choices_lines_of_one_subject_feed_stage2_both(main_module, monkeypatch, tmp_path):
    """No terminal, lines aa01 -> 3TV0, aa01 -> 3TV5, aa02 -> 3TV1: stage 2 keeps exactly those three folders."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", LINED_TREE, MAIN_GRAPH_FOLDER)
    choices = _lines_file(tmp_path / "choices.tsv", LINED)
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(choices))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == set(LINED), f"stage 2 keeps {sorted(kept)}"


def test_stage2_scan_choices_keeps_each_lined_acquisition(tmp_path):
    """run_cortical_tiles --scan-choices with two lines of aa01: its --graphs map keeps 3TV0 and 3TV5 of aa01 and
    3TV1 of aa02, nothing else."""
    subjects = classic_tree(tmp_path / "subjects", LINED_TREE)
    choices = _lines_file(tmp_path / "choices.tsv", LINED)
    run = _run(_parsed(subjects, _output(tmp_path), SCAN_CHOICES_OPTION, str(choices)))
    assert run.commands, f"stage 2 started no crop command (exit status {run.status})"
    kept = graph_folders(run.single_map(), subjects, ACQUISITION_DEPTH)
    assert kept == set(LINED), f"the --graphs map keeps {sorted(kept)}"


def test_replay_gives_stage2_both_lined_acquisitions(main_module, monkeypatch, tmp_path):
    """The replay config of a run given two lines of aa01, run again with no option: stage 2 keeps the same folders."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", LINED_TREE, MAIN_GRAPH_FOLDER)
    choices = _lines_file(tmp_path / "choices.tsv", LINED)
    kept = _replayed_stage2_acquisitions(main_module, monkeypatch, tmp_path, subjects, choices)
    assert kept == set(LINED), f"the replayed stage 2 keeps {sorted(kept)}"
