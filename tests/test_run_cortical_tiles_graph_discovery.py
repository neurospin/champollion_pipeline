"""Stage 2 hands each subject's graph files to cortical_tiles (TASK-ARGDISC-BDRABCZUK-1601F53514C5).

Without --path_to_graph, run_cortical_tiles lists each subject folder's graphs by graph discovery and passes them to
generate_sulcal_regions as a --graphs map file (cortical_tiles dev 6e01c5b: {subject folder name: {"L": [.arg],
"R": [.arg]}}, exclusive with a path_to_graph). A given --path_to_graph keeps today's behaviour.

- REQ-ARGDISC-BDRABCZUK-86F0D7690C07: a command line without --path_to_graph is accepted.
- REQ-ARGDISC-BDRABCZUK-50ACE43F2815: a --graphs file maps each subject folder name to absolute graph paths per side.
- REQ-ARGDISC-BDRABCZUK-B11227A6DA6D: no graph folder path on the crop command line nor in its JSON configuration.
- REQ-ARGDISC-BDRABCZUK-238665BDCA47: a labelled graph is listed in preference to an unlabelled one.
- REQ-ARGDISC-BDRABCZUK-44BACEC2B222: one WARNING names the subject folder whose listed graph is unlabelled.
- REQ-ARGDISC-BDRABCZUK-4D0B8D27B9A6: for now, the first graph of a side in natural path order (3TV2 before 3TV10).
- REQ-ARGDISC-BDRABCZUK-1B165C63FF65: several labelling sets without --graph_label stop with status 2 before cropping.
- REQ-ARGDISC-BDRABCZUK-04208DE4587D: that stop logs an ERROR naming the labelling sets.
- REQ-ARGDISC-BDRABCZUK-10F7B3E6AF8C: --graph_label picks the graphs of its labelling set.
- REQ-ARGDISC-BDRABCZUK-69B4D8B125B3: a given --path_to_graph reaches the crop command in place of a --graphs file.
- REQ-ARGDISC-BDRABCZUK-E26273C27C70: the input QC reads missing_graph_<side> from graph discovery.
- REQ-ARGDISC-BDRABCZUK-70D2199E103B: the ventricle removal gets no graph folder path.

TASK-ARGDISC-BDRABCZUK-62ACD28D4BFD (user answer 2026-12-02 12:25, Q1 and Q4): a label is the text after the last
underscore of the graph folder name; --graph_label is repeatable; per subject folder stage 2 keeps its --scan-choices
graph_label, else the first --graph_label value it holds, else its only labelling set; several left stop with status 2;
labelling sets are counted after the acquisition and --session/--run/--analysis narrowing.
- REQ-ARGDISC-BDRABCZUK-F71E772034B4, -7578520DD117, -E7BC8DA6AEA8, -CDBDB84C5D97: the four steps of that rule.
- REQ-ARGDISC-BDRABCZUK-43DB4C574D72: labelling sets counted after the narrowing.

TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F (user decision 2026-11-30 14:08): the --graphs map keys a classic scan by its scan
key, cortical_tiles' session key of the checkout, so two acquisition folders of one subject folder are two entries; the
natural path order rule holds among the graphs of one scan.

Trees are names only (tests/morphologist_layout_fixtures.py); the crop subprocess is mocked, so no data is read.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import pytest
from cortical_tiles.brainvisa.utils.skip_list import session_key

from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.classic_acquisition_fixtures import _add_scan
from tests.morphologist_layout_fixtures import (
    CLASSIC_SUBJECTS,
    CLI_SUBJECTS,
    build_classic_tree,
    build_morphologist_cli_tree,
)
from tests.stage2_layout import (  # noqa: F401
    GRAPH_DIR,
    TEMPLATE_CONFIG,
    _stub_whole_brain_functions,  # noqa: V103 - autouse fixture
    stage_dirs,
)
from tests.whole_brain_step import _make_skeletons, _RemoveVentricleRecorder

SKELETON_DIR = "skeleton"
CROP_SCRIPT = "generate_sulcal_regions"
GRAPHS_OPTION = "--graphs"
PATH_TO_GRAPH_OPTION = "--path_to_graph"
SIDES = ("L", "R")
CLI_LABELLED, CLI_UNLABELLED = CLI_SUBJECTS  # sub-01 holds sul-0_auto graphs, sub-02 unlabelled graphs only
GRAPH_LABEL = "--graph_label"
SCAN_CHOICES = "--scan-choices"
ACQUISITION, OTHER_ACQUISITION = "3TV0", "3TV1"
LABELLED = "aa01"
# Labels are the text after the last underscore of the graph folder name (user answer 2026-12-02 12:02):
# default_session_auto -> auto, default_session_manual -> manual.
TWO_SETS = {LABELLED: ("auto", "manual")}


@dataclass
class CropRun:
    """What run() did with the crop subprocess mocked: status, crop commands, and per command the --graphs map and the
    pipeline JSON configuration as they were when the command started."""

    status: int
    commands: list[list[str]] = field(default_factory=list)
    graphs_maps: list[dict | None] = field(default_factory=list)
    configs: list[dict] = field(default_factory=list)

    def single_map(self) -> dict:
        """The --graphs map of the one crop command."""
        assert len(self.commands) == 1, self.commands
        (graphs,) = self.graphs_maps
        assert graphs is not None, f"no {GRAPHS_OPTION} option in {self.commands[0]}"
        return graphs


def _parsed(input_dir: Path, output_dir: Path, *extra_args: str) -> RunCorticalTiles:
    """A RunCorticalTiles parsed on the two folders, a skeleton folder and ``extra_args``; no --path_to_graph unless
    ``extra_args`` holds one."""
    script = RunCorticalTiles()
    script.parse_args([str(input_dir), str(output_dir), "--path_sk_with_hull", SKELETON_DIR, *extra_args])
    return script


def _option_value(command: list[str], option: str) -> str | None:
    """The value after ``option`` in ``command`` (``option value`` or ``option=value``), None without the option."""
    for index, arg in enumerate(command):
        if arg == option:
            return command[index + 1]
        if arg.startswith(option + "="):
            return arg.partition("=")[2]
    return None


def _run(script: RunCorticalTiles, recorder: _RemoveVentricleRecorder | None = None) -> CropRun:
    """Run ``script`` with its paths taken as valid, the crop subprocess mocked and the mask arrays skipped.

    A SystemExit gives its code as the status. ``recorder`` replaces cortical_tiles' remove_ventricle when given.
    """
    run = CropRun(status=-1)
    config_path = Path(script.args.output).resolve() / TEMPLATE_CONFIG.name

    def execute(cmd, *args, **kwargs):
        command = [str(arg) for arg in cmd]
        if any(CROP_SCRIPT in arg for arg in command):
            run.commands.append(command)
            graphs_file = _option_value(command, GRAPHS_OPTION)
            run.graphs_maps.append(json.loads(Path(graphs_file).read_text()) if graphs_file else None)
            run.configs.append(json.loads(config_path.read_text()) if config_path.is_file() else {})
        return 0

    patches = [
        patch.object(script, "validate_paths", return_value=True),
        patch.object(script, "execute_command", side_effect=execute),
        patch.object(script, "_generate_mask_npys"),
    ]
    if recorder is not None:
        patches.append(
            patch("champollion_pipeline.run_cortical_tiles.remove_ventricle.remove_ventricle", side_effect=recorder)
        )
    for active in patches:
        active.start()
    try:
        run.status = script.run()
    except SystemExit as error:
        run.status = error.code
    finally:
        for active in reversed(patches):
            active.stop()
    return run


def _output(tmp_path: Path) -> Path:
    """An empty output folder below tmp_path."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return output_dir


def _cli_input(tmp_path: Path) -> Path:
    """A morphologist-cli subjects folder: qc/qc.tsv, sub-01 (labelled and unlabelled graphs), sub-02 (unlabelled)."""
    return build_morphologist_cli_tree(tmp_path / "morphologist")


def _cli_graph(subjects: Path, subject: str, side: str, labelled: bool) -> str:
    """Absolute path of a morphologist-cli graph of the fixture tree."""
    folds = subjects / subject / "ses-1" / "run-0" / "ana-0" / "folds" / "3.1"
    prefix = f"{subject}_ses-1_run-0"
    if labelled:
        return str((folds / "sul-0_auto" / f"{prefix}_sul-0_hemi-{side}_auto.arg").resolve())
    return str((folds / f"{prefix}_hemi-{side}.arg").resolve())


def _label_folder(label: str) -> str:
    """The graph folder, below an acquisition folder, of the graphs labelled ``label``."""
    return f"default_analysis/folds/3.1/default_session_{label}"


def _labelled_subjects(tmp_path: Path, labels_by_subject: dict[str, tuple[str, ...]]) -> Path:
    """A classic subjects folder: per subject folder, one graph per side of each of its labels in acquisition 3TV0."""
    subjects = tmp_path / "subjects"
    for subject, labels in labels_by_subject.items():
        for label in labels:
            _add_scan(subjects, subject, ACQUISITION, graph_folder=_label_folder(label))
    return subjects


def _stage2_choices(tmp_path: Path, rows: dict[str, tuple[str, str]]) -> Path:
    """A stage 2 --scan-choices table: subject folder -> (acquisition, graph_label); graph_folder left empty."""
    lines = ["participant_id\tacquisition\tgraph_label\tgraph_folder"]
    lines += [f"{subject}\t{acquisition}\t{label}\t" for subject, (acquisition, label) in rows.items()]
    table = tmp_path / "choices.tsv"
    table.write_text("\n".join(lines) + "\n")
    return table


def _assert_lists(graphs: dict, subjects: Path, subject: str, label: str, acquisition: str = ACQUISITION) -> None:
    """The --graphs map lists, on each side of the scan of ``subject`` in ``acquisition`` (keyed by its scan key),
    the one graph of its ``label`` set."""
    folder = subjects / subject / "t1mri" / acquisition / _label_folder(label)
    key = session_key(subject, str(folder / f"{SIDES[0]}{subject}.arg"), False)
    for side in SIDES:
        expected = [str((folder / f"{side}{subject}.arg").resolve())]
        assert graphs.get(key, {}).get(side) == expected, f"{key} {side}: {graphs.get(key)}"


def _records(pipeline_caplog, caplog, level: int) -> list[str]:
    """Messages of the records at ``level`` from the champollion_pipeline loggers and any propagating logger."""
    records = [*pipeline_caplog.records, *caplog.records]
    return [record.getMessage() for record in records if record.levelno == level]


def test_command_line_without_path_to_graph_parses(tmp_path: Path) -> None:
    """--path_to_graph is optional: a command line without it parses, and leaves no graph folder path."""
    script = _parsed(tmp_path / "input", tmp_path / "output")
    assert script.args.path_to_graph is None


def test_graphs_map_names_each_cli_subject_folder(tmp_path: Path) -> None:
    """The map has one key per subject folder of a morphologist-cli input; the qc folder holding no graph is none."""
    graphs = _run(_parsed(_cli_input(tmp_path), _output(tmp_path))).single_map()
    assert sorted(graphs) == sorted(CLI_SUBJECTS)


def test_graphs_map_lists_classic_graphs_of_both_hemispheres(tmp_path: Path) -> None:
    """Each subject of a classic tree gets one absolute, existing graph path per hemisphere."""
    subjects = build_classic_tree(tmp_path / "morphologist-6.0")
    graphs = _run(_parsed(subjects, _output(tmp_path))).single_map()
    assert sorted(graphs) == sorted(CLASSIC_SUBJECTS)
    for subject in CLASSIC_SUBJECTS:
        for side in SIDES:
            (listed,) = graphs[subject][side]
            assert Path(listed).is_absolute(), listed
            assert Path(listed).is_file(), listed
            assert Path(listed).suffix == ".arg"
            assert (subjects / subject).resolve() in Path(listed).resolve().parents


def test_crop_command_holds_no_path_to_graph(tmp_path: Path) -> None:
    """The crop command carries no --path_to_graph: cortical_tiles refuses one beside a graphs map."""
    run = _run(_parsed(_cli_input(tmp_path), _output(tmp_path)))
    run.single_map()
    assert _option_value(run.commands[0], PATH_TO_GRAPH_OPTION) is None, run.commands[0]


def test_crop_config_holds_no_path_to_graph(tmp_path: Path) -> None:
    """The pipeline JSON configuration the crop command reads holds no graph folder path either."""
    run = _run(_parsed(_cli_input(tmp_path), _output(tmp_path)))
    run.single_map()
    (config,) = run.configs
    assert config.get("path_to_graph") is None, config.get("path_to_graph")


def test_labelled_graph_listed_in_preference(tmp_path: Path) -> None:
    """sub-01 holds an unlabelled and a sul-0_auto graph per side: the labelled one is listed, alone."""
    subjects = _cli_input(tmp_path)
    graphs = _run(_parsed(subjects, _output(tmp_path))).single_map()
    for side in SIDES:
        assert graphs[CLI_LABELLED][side] == [_cli_graph(subjects, CLI_LABELLED, side, labelled=True)]


def test_unlabelled_graph_listed_without_a_labelled_graph(tmp_path: Path) -> None:
    """sub-02 holds unlabelled graphs only: they are listed."""
    subjects = _cli_input(tmp_path)
    graphs = _run(_parsed(subjects, _output(tmp_path))).single_map()
    for side in SIDES:
        assert graphs[CLI_UNLABELLED][side] == [_cli_graph(subjects, CLI_UNLABELLED, side, labelled=False)]


def test_unlabelled_listed_graph_logs_a_warning(tmp_path: Path, pipeline_caplog, caplog) -> None:
    """A WARNING names sub-02, listed with unlabelled graphs; none names sub-01, listed with labelled graphs."""
    caplog.set_level(logging.INFO)
    run = _run(_parsed(_cli_input(tmp_path), _output(tmp_path)))
    run.single_map()
    warnings = _records(pipeline_caplog, caplog, logging.WARNING)
    assert [message for message in warnings if CLI_UNLABELLED in message], warnings
    assert not [message for message in warnings if CLI_LABELLED in message], warnings


def test_first_acquisition_in_natural_order_is_listed(tmp_path: Path) -> None:
    """Graphs of one labelling set in folds versions 3.2 and 3.10 of acquisition 3TV0 (one scan): 3.2 comes first in
    natural order, alone. Two acquisition folders are two scans since TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F, so the two
    graphs now differ below the acquisition folder."""
    subjects, subject, session = tmp_path / "subjects", "s001", "default_session_auto"
    expected = {}
    for version in ("3.10", "3.2"):
        folder = subjects / subject / "t1mri" / ACQUISITION / "default_analysis" / "folds" / version / session
        folder.mkdir(parents=True)
        for side in SIDES:
            graph = folder / f"{side}{subject}_{session}.arg"
            graph.touch()
            if version == "3.2":
                expected[side] = [str(graph.resolve())]
    key = session_key(subject, expected[SIDES[0]][0], False)
    graphs = _run(_parsed(subjects, _output(tmp_path))).single_map()
    for side in SIDES:
        assert graphs.get(key, {}).get(side) == expected[side], f"{key} {side}: {graphs}"


def test_several_labelling_sets_stop_with_status_2_before_cropping(tmp_path: Path) -> None:
    """A subject folder labelled by two sets (auto, manual), no --graph_label: status 2 and no crop command."""
    run = _run(_parsed(_labelled_subjects(tmp_path, TWO_SETS), _output(tmp_path)))
    assert run.status == 2
    assert run.commands == []


def test_several_labelling_sets_error_names_the_sets(tmp_path: Path, pipeline_caplog, caplog) -> None:
    """The stop logs an ERROR naming both labelling sets of the subject folder."""
    caplog.set_level(logging.INFO)
    _run(_parsed(_labelled_subjects(tmp_path, TWO_SETS), _output(tmp_path)))
    errors = _records(pipeline_caplog, caplog, logging.ERROR)
    assert [message for message in errors if all(name in message for name in TWO_SETS[LABELLED])], errors


def test_graph_label_picks_its_labelling_set(tmp_path: Path) -> None:
    """--graph_label manual lists the graphs of the manual labelling set (folder default_session_manual)."""
    subjects = _labelled_subjects(tmp_path, TWO_SETS)
    graphs = _run(_parsed(subjects, _output(tmp_path), GRAPH_LABEL, "manual")).single_map()
    _assert_lists(graphs, subjects, LABELLED, "manual")


# ====================== The per-subject-folder label rule (user answer 2026-12-02 12:25, Q1; Q4) ======================


def test_scan_choices_graph_label_keeps_that_labelling_set(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-F71E772034B4: the line aa01 3TV0 manual lists aa01's manual graphs alone."""
    subjects = _labelled_subjects(tmp_path, TWO_SETS)
    table = _stage2_choices(tmp_path, {LABELLED: (ACQUISITION, "manual")})
    graphs = _run(_parsed(subjects, _output(tmp_path), SCAN_CHOICES, str(table))).single_map()
    _assert_lists(graphs, subjects, LABELLED, "manual")


def test_first_held_graph_label_value_is_kept(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-7578520DD117: --graph_label v5 --graph_label auto: aa01 (auto, manual) keeps auto, the
    first value it holds; aa02 (auto, v5) keeps v5."""
    subjects = _labelled_subjects(tmp_path, {"aa01": ("auto", "manual"), "aa02": ("auto", "v5")})
    graphs = _run(_parsed(subjects, _output(tmp_path), GRAPH_LABEL, "v5", GRAPH_LABEL, "auto")).single_map()
    _assert_lists(graphs, subjects, "aa01", "auto")
    _assert_lists(graphs, subjects, "aa02", "v5")


def test_only_labelling_set_is_kept_beside_an_unheld_graph_label(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-E7BC8DA6AEA8: aa01 holds the v2 labelling set alone; --graph_label auto names none of
    its sets, and its v2 graphs are listed."""
    subjects = _labelled_subjects(tmp_path, {LABELLED: ("v2",)})
    graphs = _run(_parsed(subjects, _output(tmp_path), GRAPH_LABEL, "auto")).single_map()
    _assert_lists(graphs, subjects, LABELLED, "v2")


def test_several_labelling_sets_left_stop_with_status_2(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-CDBDB84C5D97: aa01 (auto, manual), --graph_label v5 names neither: status 2, no crop."""
    run = _run(_parsed(_labelled_subjects(tmp_path, TWO_SETS), _output(tmp_path), GRAPH_LABEL, "v5"))
    assert run.status == 2
    assert run.commands == []


@pytest.mark.parametrize(
    ("narrowing", "kept_acquisition", "kept_label"),
    [("scan_choices", ACQUISITION, "auto"), ("session", OTHER_ACQUISITION, "manual")],
)
def test_labelling_sets_counted_after_the_scan_choices_acquisition(
    tmp_path: Path, narrowing: str, kept_acquisition: str, kept_label: str
) -> None:
    """REQ-ARGDISC-BDRABCZUK-43DB4C574D72: aa01 holds auto in 3TV0 and manual in 3TV1. Narrowed to one acquisition
    by a --scan-choices line (3TV0) or by --session (3TV1), aa01 holds one labelling set: no stop, that set listed."""
    subjects = tmp_path / "subjects"
    _add_scan(subjects, LABELLED, ACQUISITION, graph_folder=_label_folder("auto"))
    _add_scan(subjects, LABELLED, OTHER_ACQUISITION, graph_folder=_label_folder("manual"))
    if narrowing == "scan_choices":
        extra = (SCAN_CHOICES, str(_stage2_choices(tmp_path, {LABELLED: (ACQUISITION, "")})))
    else:
        extra = ("--session", OTHER_ACQUISITION)
    run = _run(_parsed(subjects, _output(tmp_path), *extra))
    assert run.status == 0, f"stage 2 stopped with status {run.status}"
    _assert_lists(run.single_map(), subjects, LABELLED, kept_label, kept_acquisition)


def test_given_path_to_graph_reaches_the_crop_command(tmp_path: Path) -> None:
    """A given --path_to_graph is passed to generate_sulcal_regions unchanged."""
    input_dir, output_dir = stage_dirs(tmp_path)
    run = _run(_parsed(input_dir, output_dir, PATH_TO_GRAPH_OPTION, GRAPH_DIR))
    (command,) = run.commands
    assert _option_value(command, PATH_TO_GRAPH_OPTION) == GRAPH_DIR


def test_given_path_to_graph_passes_no_graphs_file(tmp_path: Path) -> None:
    """With a given --path_to_graph the crop command carries no --graphs file."""
    input_dir, output_dir = stage_dirs(tmp_path)
    run = _run(_parsed(input_dir, output_dir, PATH_TO_GRAPH_OPTION, GRAPH_DIR))
    (command,) = run.commands
    assert _option_value(command, GRAPHS_OPTION) is None, command


def _input_qc(output_dir: Path) -> dict[str, dict]:
    """input_qc.tsv rows of a run, by participant_id."""
    rows = read_qc_tsv(output_dir / DERIVATIVES_FOLDER / "input_qc.tsv")
    return {str(row["participant_id"]): row for row in rows}


def test_input_qc_names_the_hemisphere_without_graph(tmp_path: Path) -> None:
    """sub-02 without its right graph gets missing_graph_R; sub-01 holding both passes."""
    subjects = _cli_input(tmp_path)
    Path(_cli_graph(subjects, CLI_UNLABELLED, "R", labelled=False)).unlink()
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir))
    rows = _input_qc(output_dir)
    assert rows[CLI_UNLABELLED]["qc"] == 0
    assert "missing_graph_R" in str(rows[CLI_UNLABELLED]["reason"])
    assert "missing_graph_L" not in str(rows[CLI_UNLABELLED]["reason"])
    assert rows[CLI_LABELLED]["qc"] == 1


def test_input_qc_passes_cli_subjects_holding_both_graphs(tmp_path: Path) -> None:
    """Both morphologist-cli subjects hold a graph per side below their folder: both pass the input QC."""
    output_dir = _output(tmp_path)
    _run(_parsed(_cli_input(tmp_path), output_dir))
    rows = _input_qc(output_dir)
    assert {subject: rows[subject]["qc"] for subject in CLI_SUBJECTS} == dict.fromkeys(CLI_SUBJECTS, 1)


@pytest.mark.usefixtures("_stub_whole_brain_functions")
def test_ventricle_removal_gets_no_graph_folder(tmp_path: Path) -> None:
    """On a classic tree labelled by default_session_auto, each remove_ventricle call gets no graph folder path."""
    subjects = build_classic_tree(tmp_path / "morphologist-6.0")
    output_dir = _output(tmp_path)
    for subject in CLASSIC_SUBJECTS:
        _make_skeletons(output_dir, subject)
    recorder = _RemoveVentricleRecorder()
    _run(_parsed(subjects, output_dir), recorder)
    assert recorder.path_to_graph_by_subject, "remove_ventricle processed no subject"
    for subject, values in recorder.path_to_graph_by_subject.items():
        assert values == [None] * len(values), subject


# TASK-GRAPHDISC-BDRABCZUK-148C09F8B099 (user decision 2026-12-21 14:30): pin that discovery, with no --path_to_graph,
# is layout-free. No production code changes; the tests pass at WIP 78420f9.
LEADING_FOLDER = "anat"
FOLDS_VERSIONS = ("3.1", "3.3", "3.4")


def _graph_below(subjects: Path, subject: str, leading: str | None, version: str) -> dict[str, Path]:
    """Create one graph per side of ``subject`` in <subject>[/<leading>]/t1mri/default_acquisition/default_analysis/
    folds/<version>/default_session_auto and return their paths by side."""
    base = subjects / subject
    if leading:
        base = base / leading
    folder = base / "t1mri" / "default_acquisition" / "default_analysis" / "folds" / version / "default_session_auto"
    folder.mkdir(parents=True)
    graphs = {}
    for side in SIDES:
        graphs[side] = folder / f"{side}{subject}_default_session_auto.arg"
        graphs[side].touch()
    return graphs


def _listed(graphs_map: dict, side: str) -> list[str]:
    """Every graph path the --graphs map lists on ``side``, over all its scans."""
    return [path for scan in graphs_map.values() for path in scan.get(side, [])]


def test_leading_folder_graphs_listed(tmp_path: Path) -> None:
    """A subject folder holding t1mri below a folder (anat/t1mri/...) has its graphs listed, no --path_to_graph."""
    subjects, subject = tmp_path / "subjects", "sub-SUBJ_e316449e"
    expected = _graph_below(subjects, subject, LEADING_FOLDER, FOLDS_VERSIONS[0])
    graphs = _run(_parsed(subjects, _output(tmp_path))).single_map()
    for side in SIDES:
        assert _listed(graphs, side) == [str(expected[side].resolve())], graphs


def test_any_folds_version_listed(tmp_path: Path) -> None:
    """Graphs below folds/3.1, folds/3.3 and folds/3.4 of three subject folders are each listed."""
    subjects, expected = tmp_path / "subjects", {}
    for index, version in enumerate(FOLDS_VERSIONS):
        subject = f"sub-SUBJ_v{index}"
        expected[subject] = _graph_below(subjects, subject, LEADING_FOLDER, version)
    graphs = _run(_parsed(subjects, _output(tmp_path))).single_map()
    assert len(graphs) == len(FOLDS_VERSIONS), graphs
    for subject, by_side in expected.items():
        for side in SIDES:
            assert str(by_side[side].resolve()) in _listed(graphs, side), f"{subject} {side}: {graphs}"
