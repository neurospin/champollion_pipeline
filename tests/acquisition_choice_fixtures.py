"""Names-only Morphologist trees and stage 2 readers: acquisition choice tests of TASK-ARGDISC-BDRABCZUK-1975F8F58041.

Each classic subject folder holds the classic scans <subject>/t1mri/<acquisition> that
tests/classic_acquisition_fixtures.py lays (empty files, made-up subject ids, SENIOR-like acquisition names, 3TV0 ..
3TV10). Each BIDS subject folder holds graph-only scans <subject>/<ses>/<run>/<ana>/folds/3.1 (no t1mri folder).

stage2_graphs_map runs the real run_cortical_tiles on the argv main.py built for stage 2 (crop subprocess mocked, see
tests/test_run_cortical_tiles_graph_discovery.py), so a test reads which graphs stage 2 keeps whatever option main.py
used to pass the choice. A module calling it imports the autouse fixture
tests.stage2_layout._stub_whole_brain_functions.
"""

from pathlib import Path

from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from tests.classic_acquisition_fixtures import DEFAULT_GRAPH_FOLDER, _add_scan
from tests.main_input_autodetect_harness import STAGE2, _batch, _config, _run_stages
from tests.test_run_cortical_tiles_graph_discovery import _run

SESSION_OPTION = "--session"
SCAN_CHOICES_OPTION = "--scan-choices"  # user decision 2026-11-30 15:08 (Q1): the per-subject acquisition map
SCAN_CHOICES_COLUMNS = ("participant_id", "acquisition")
MAIN_GRAPH_FOLDER = DEFAULT_GRAPH_FOLDER  # below <subject>/t1mri/<acquisition>, as main.py's default --path_to_graph
ANSWER_EVERY = "*"
BIDS_SIDES = "LR"
BidsScan = tuple[str, str, str]  # ses-, run- and ana- folder names of one graph-only scan


def classic_tree(root: Path, acquisitions: dict[str, tuple[str, ...]], graph_folder: str | None = None) -> Path:
    """Lay ``acquisitions`` (subject -> its acquisition folder names) below ``root``; return ``root``.

    graph_folder: the graph folder below each acquisition folder, tests/classic_acquisition_fixtures.py's default
    (folds/3.1) when None; DEFAULT_GRAPH_FOLDER is the one main.py's default --path_to_graph names.
    """
    for subject, names in acquisitions.items():
        for name in names:
            if graph_folder is None:
                _add_scan(root, subject, name)
            else:
                _add_scan(root, subject, name, graph_folder=graph_folder)
    return root


def bids_tree(root: Path, scans: dict[str, tuple[BidsScan, ...]]) -> Path:
    """Lay ``scans`` (subject -> its graph-only scans) below ``root``, an unlabelled graph per side; return ``root``."""
    for subject, entries in scans.items():
        for session, run, analysis in entries:
            folds = root / subject / session / run / analysis / "folds" / "3.1"
            for side in BIDS_SIDES:
                graph = folds / f"{subject}_{session}_{run}_hemi-{side}.arg"
                graph.parent.mkdir(parents=True, exist_ok=True)
                graph.touch()
                graph.with_suffix(".data").mkdir(exist_ok=True)
    return root


def stage2_graphs_map(stage2_argv: list[str], output: Path) -> dict:
    """The --graphs map the real run_cortical_tiles builds from ``stage2_argv``, written below ``output``.

    stage2_argv is the argv main.py gave stage 2: its first argument (the subjects folder) and every option are kept,
    its output folder is replaced by ``output``. The crop subprocess is mocked and the paths taken as valid.
    """
    output.mkdir(parents=True, exist_ok=True)
    script = RunCorticalTiles()
    script.parse_args([stage2_argv[0], str(output), *stage2_argv[2:]])
    return _run(script).single_map()


def graph_folders(graphs: dict, root: Path, depth: int) -> set[tuple[str, str]]:
    """(subject folder, folder name at ``depth`` below it) of each graph of a --graphs map, relative to ``root``.

    depth 1 is the ses- folder of a BIDS scan, 2 its run- folder, 3 its ana- folder; depth 2 is the acquisition
    folder of a classic scan (<subject>/t1mri/<acquisition>).
    """
    folders = set()
    for entry in graphs.values():
        for side in BIDS_SIDES:
            for graph in entry.get(side, []):
                parts = Path(graph).resolve().relative_to(root.resolve()).parts
                folders.add((parts[0], parts[depth]))
    return folders


def scan_choices_file(path: Path, rows: dict[str, str], columns: tuple[str, ...] = SCAN_CHOICES_COLUMNS) -> Path:
    """Write a --scan-choices table at ``path`` and return ``path``.

    A header line of ``columns`` separated by tabs, then one line per item of ``rows`` (subject folder name ->
    acquisition folder name) in the participant_id and acquisition columns; any other column holds 1.
    """
    lines = ["\t".join(columns)]
    for subject, acquisition in rows.items():
        values = {"participant_id": subject, "acquisition": acquisition}
        lines.append("\t".join(values.get(column, "1") for column in columns))
    path.write_text("\n".join(lines) + "\n")
    return path


def answer_by_subject(monkeypatch, terminal, answers: dict[str, str]) -> list[str]:
    """Make the fake standard input of ``terminal`` answer each prompt with the answer of the subject it names.

    answers maps a subject folder name to its answer. At each read, the text written since the previous read is the
    prompt: when it names exactly one subject folder of ``answers``, that subject folder's answer is read, else end of
    input. Returns the list the prompts are appended to, in reading order; reads are counted as by the fake.
    """
    prompts: list[str] = []

    def readline(*_args) -> str:
        terminal.stdin.reads += 1
        written = terminal.written()
        prompt = written[sum(len(text) for text in prompts) :]
        prompts.append(prompt)
        named = [subject for subject in answers if subject in prompt]
        return f"{answers[named[0]]}\n" if len(named) == 1 else ""

    monkeypatch.setattr(terminal.stdin, "readline", readline)
    return prompts


def replay_file(root: Path) -> Path:
    """The newest replay config main.py wrote below ``root`` (a configless run puts its outputs folder under the working
    directory); fails when there is none."""
    replays = sorted(root.rglob("replay_*.yaml"), key=lambda path: path.stat().st_mtime_ns)
    assert replays, f"no replay config below {root}"
    return replays[-1]


def assert_session_runs_stage2(
    main_module, monkeypatch, tmp_path, acquisitions: dict[str, tuple[str, ...]], session: str
):
    """No terminal, --session ``session`` on a classic tree of ``acquisitions``: the run goes on to stage 2."""
    _batch(monkeypatch)
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "subjects", acquisitions))
    status, argv = _run_stages(main_module, monkeypatch, config, SESSION_OPTION, session)
    assert STAGE2 in argv, f"stage 2 did not run with --session {session} (exit status {status})"
