"""The graph choices of a batch run, made once before any stage: labelling sets and graph folders.

User rule 2026-11-30 "If there are choices make them interactive": where stage 2 would keep one of several candidates
silently, main.py asks on a terminal or, without one, takes a filter (--graph-label, the --scan-choices graph_label and
graph_folder columns) or stops with exit status 2 naming the candidates. choose_graphs runs once, in sequential mode
with run_cortical_tiles enabled and stage 2 on graph discovery (dataset.path_to_graph None), after choose_scans and
before the replay config is written, so the replay holds the answers.

It reads the same graph plan stage 2 reads (file_indexer.graph_plan, one rule): a label is the text after the last
underscore of a graph folder name, and the graphs of one label below a subject folder make one labelling set.

- Each subject folder holding more than one labelling set and undecided after the --scan-choices lines and the
  --graph-label values gets one graph label prompt; an answer NAME* also gives NAME to each later undecided subject
  folder holding it, unasked.
- Then each scan whose kept graphs hold more than one graph of one hemisphere gets one graph folder prompt listing the
  folders, relative to its subject folder, holding them; an answer FOLDER* also gives FOLDER to each later open scan
  holding it, unasked.

The given lines and the answers are written to <logs>/scan_choices_<stamp>.tsv, which becomes dataset.scan_choices:
stage 2 and any replay read that one file and find nothing left to choose.
"""

import logging
import os
from collections.abc import Mapping

from champollion_pipeline.config import DatasetConfig, PipelineConfig, graph_selection_filters
from champollion_pipeline.file_indexer.graph_plan import GraphPlan, compute_graph_folder, compute_graph_plan
from champollion_pipeline.file_indexer.pipeline_checks import (
    T1MRI_DIR,
    FileIndexStageIndexer,
    kept_acquisitions,
    natural_key,
)
from champollion_pipeline.input_kind_choice import LooseGraphInput, auto_pick, is_auto, is_terminal, read_answer
from champollion_pipeline.pipeline_stages import _compute_morphologist_subjects_dir
from champollion_pipeline.scan_choice import (
    ANSWER_DEFAULT_SUFFIX,
    CORTICAL_TILES_STAGE,
    ScanChoiceStop,
    read_lines,
    selected_names,
    write_answers,
)
from champollion_pipeline.utils.graph_item import LooseGraphError
from champollion_pipeline.utils.scan_choices import ScanChoice

GRAPH_LABEL_OPTION = "--graph-label"
GRAPH_LABEL_COLUMN = "graph_label"
GRAPH_FOLDER_COLUMN = "graph_folder"
# The words opening the prompt questions, also naming the choice in the --auto INFO record.
_LABEL_CHOICE = "Labelling set of {}"
_FOLDER_CHOICE = "Graph folder of {}"

logger = logging.getLogger(__name__)

OpenScans = dict[str, tuple[str, list[str]]]  # entry key -> (subject folder, its graph folders to choose among)


def choose_graphs(config: PipelineConfig) -> None:  # noqa: V103 - used by cli.py
    """Make, in place, the labelling set and graph folder choices of a batch run on graph discovery.

    Sets dataset.scan_choices to a new answers file when a prompt answered or --auto picked. Raises ScanChoiceStop
    (exit 2), InputChoiceError (exit 1: unlisted item, end of input, answers file not written), LooseGraphInput
    (exit 2).
    """
    assert config is not None, 'graph_choice.choose_graphs pre: params["config"] is not None'
    subjects_dir = _graph_subjects_dir(config)
    if subjects_dir is None:
        return
    lines = _answer_lines(config.dataset, subjects_dir, read_lines(config.dataset))
    if lines is not None:
        write_answers(config, lines)


def plan_graphs(  # noqa: V103 - used by plan_mode
    config: PipelineConfig, lines: Mapping[str, ScanChoice] | None
) -> dict[str, ScanChoice] | None:
    """--plan --auto: the lines choose_graphs would write with --auto, in memory; None without --auto, without graph
    discovery or with nothing picked. No prompt, no stdin read, no write. Raises as choose_graphs."""
    if not is_auto():
        return None
    subjects_dir = _graph_subjects_dir(config)
    if subjects_dir is None:
        return None
    base = read_lines(config.dataset) if lines is None else dict(lines)
    return _answer_lines(config.dataset, subjects_dir, base)


def _graph_subjects_dir(config: PipelineConfig) -> str | None:
    """The stage 2 subjects folder; None when run_cortical_tiles is off, path_to_graph is set or it is no folder."""
    if not config.stages.get(CORTICAL_TILES_STAGE) or config.dataset.path_to_graph is not None:
        return None
    subjects_dir = _compute_morphologist_subjects_dir(config.dataset)
    if not subjects_dir or not os.path.isdir(subjects_dir):
        return None
    return subjects_dir


def _answer_lines(
    dataset: DatasetConfig, subjects_dir: str, lines: dict[str, ScanChoice]
) -> dict[str, ScanChoice] | None:
    """``lines`` with the labelling set and graph folder answers; None when nothing was answered. Writes nothing."""
    plan = _plan(dataset, subjects_dir, lines)
    label_answers = _label_answers(plan)
    if label_answers:
        lines = _with_labels(dataset, subjects_dir, lines, label_answers)
        plan = _plan(dataset, subjects_dir, lines)
    folder_answers = _folder_answers(plan, subjects_dir)
    if folder_answers:
        lines = _with_folders(dataset, subjects_dir, lines, plan, folder_answers)
    return lines if label_answers or folder_answers else None


def _label_answers(plan: GraphPlan) -> dict[str, str]:
    """Subject folder -> labelling set for each undecided subject folder: picked with --auto, asked on a terminal,
    else ScanChoiceStop (exit 2)."""
    if not plan.undecided:
        return {}
    if is_auto():
        return _auto_labels(plan.undecided)
    if not is_terminal():
        raise ScanChoiceStop(_several_labels_text(plan.undecided))
    return _ask_labels(plan.undecided)


def _folder_answers(plan: GraphPlan, subjects_dir: str) -> dict[str, str]:
    """Entry key -> graph folder for each open scan: picked with --auto, asked on a terminal, else ScanChoiceStop
    (exit 2)."""
    open_ = _find_open_scans(plan, subjects_dir)
    if not open_:
        return {}
    if is_auto():
        return _auto_folders(open_)
    if not is_terminal():
        raise ScanChoiceStop(_several_graphs_text(plan, subjects_dir, open_))
    return _ask_folders(open_)


def _plan(dataset: DatasetConfig, subjects_dir: str, lines: dict[str, ScanChoice]) -> GraphPlan:
    """The graph plan of the stage 2 input, as stage 2 computes it; ValueError -> ScanChoiceStop (exit 2)."""
    try:
        return compute_graph_plan(
            subjects_dir,
            dataset.graph_label,
            FileIndexStageIndexer("").select_graphs,
            bids=dataset.bids,
            filters=graph_selection_filters(dataset),
            choices=lines,
        )
    except LooseGraphError as error:
        raise LooseGraphInput(str(error)) from error
    except ValueError as error:
        raise ScanChoiceStop(str(error)) from error


def _find_open_scans(plan: GraphPlan, subjects_dir: str) -> OpenScans:
    """Entry key -> (subject folder, the distinct folders, relative to it, of its pool graphs in natural order), for
    each entry whose L or R pool holds more than one graph."""
    result: OpenScans = {}
    for key, pools in plan.pools.items():
        if all(len(pool) <= 1 for pool in pools.values()):
            continue
        subject = plan.subjects[key]
        subject_dir = os.path.join(subjects_dir, subject)
        folders = {compute_graph_folder(subject_dir, path) for pool in pools.values() for path in pool}
        result[key] = (subject if key == subject else f"{subject} ({key})", sorted(folders, key=natural_key))
    return result


def _several_labels_text(undecided: dict[str, tuple[str, ...]]) -> str:
    """The ERROR text of the headless labelling set stop: each subject folder, its labels and --graph-label."""
    listed = "; ".join(f"{subject} ({', '.join(labels)})" for subject, labels in undecided.items())
    return (
        f"{len(undecided)} subject folder(s) hold graphs of more than one labelling set: {listed}. A labelling set is "
        "named by the text after the last underscore of its graph folder name. Choose one per subject folder with "
        f"{GRAPH_LABEL_OPTION} (repeatable; each subject folder takes the first given name it holds), with "
        f"--scan-choices <file.tsv> (column {GRAPH_LABEL_COLUMN}), or run on a terminal to be asked."
    )


def _several_graphs_text(plan: GraphPlan, subjects_dir: str, open_: OpenScans) -> str:
    """The ERROR text of the headless graph folder stop: each scan and side, its graphs and the graph_folder column."""
    clauses = []
    for key, (scan, _folders) in open_.items():
        for side, pool in plan.pools[key].items():
            if len(pool) > 1:
                graphs = ", ".join(os.path.relpath(path, subjects_dir).replace(os.sep, "/") for path in pool)
                clauses.append(f"{scan} {side}: {graphs}")
    return (
        f"{len(open_)} scan(s) hold more than one graph of one hemisphere: {'; '.join(clauses)}. Choose one graph "
        f"folder per scan with --scan-choices <file.tsv> (column {GRAPH_FOLDER_COLUMN}: a folder relative to the "
        "subject folder), or run on a terminal to be asked."
    )


def _auto_labels(undecided: dict[str, tuple[str, ...]]) -> dict[str, str]:
    """--auto: each undecided subject folder takes its first labelling set, one INFO record per pick."""
    return {subject: auto_pick(_LABEL_CHOICE.format(subject), labels) for subject, labels in undecided.items()}


def _auto_folders(open_: OpenScans) -> dict[str, str]:
    """--auto: each open scan takes its first graph folder, one INFO record per pick."""
    return {key: auto_pick(_FOLDER_CHOICE.format(scan), folders) for key, (scan, folders) in open_.items()}


def _ask_labels(undecided: dict[str, tuple[str, ...]]) -> dict[str, str]:
    """Ask each undecided subject folder in order; a NAME* answer gives NAME to each later one holding it, unasked."""
    result: dict[str, str] = {}
    for subject, labels in undecided.items():
        if subject in result:
            continue
        header = (
            f"{subject} holds graphs of {len(labels)} labelling sets (a labelling set is named by the text after the "
            "last underscore of its graph folder name):"
        )
        question = (
            f"{_LABEL_CHOICE.format(subject)} (one name as listed, or NAME{ANSWER_DEFAULT_SUFFIX} to give NAME to "
            f"every undecided subject folder holding it, for example {labels[0]}{ANSWER_DEFAULT_SUFFIX}): "
        )
        on_eof = f"No labelling set was read for {subject}."
        name, cascades = _ask_one(subject, header, list(labels), question, on_eof, "labelling sets")
        result[subject] = name
        if cascades:
            given = {s: name for s, held in undecided.items() if s not in result and name in held}
            result.update(given)
            logger.info("Graph label %s given to %s", name, ", ".join([subject, *given]))
    return result


def _ask_folders(open_: OpenScans) -> dict[str, str]:
    """Ask each open scan in order; a FOLDER* answer gives FOLDER to each later open scan holding it, unasked."""
    result: dict[str, str] = {}
    for key, (scan, folders) in open_.items():
        if key in result:
            continue
        header = f"{scan} holds more than one graph of one hemisphere in {len(folders)} graph folders:"
        question = (
            f"{_FOLDER_CHOICE.format(scan)} (one folder as listed, or FOLDER{ANSWER_DEFAULT_SUFFIX} to give FOLDER "
            f"to every undecided scan holding it, for example {folders[0]}{ANSWER_DEFAULT_SUFFIX}): "
        )
        on_eof = f"No graph folder was read for {scan}."
        folder, cascades = _ask_one(scan, header, folders, question, on_eof, "graph folders")
        result[key] = folder
        if cascades:
            given = {k: folder for k, (_scan, held) in open_.items() if k not in result and folder in held}
            result.update(given)
            logger.info("Graph folder %s given to %s", folder, ", ".join([key, *given]))
    return result


def _ask_one(  # noqa: PLR0913 - one prompt's texts
    subject: str, header: str, names: list[str], question: str, on_eof: str, what: str
) -> tuple[str, bool]:
    """(name, cascades): the one name read at a prompt listing ``names``, and whether the answer was NAME*. An answer
    selecting several is refused and asked again, the refusal as the first line of the next prompt."""
    refusal: list[str] = []
    while True:
        answer = read_answer([*refusal, header, *(f"  {name}" for name in names)], question, on_eof)
        stripped = answer.strip()
        if stripped.endswith(ANSWER_DEFAULT_SUFFIX) and stripped[: -len(ANSWER_DEFAULT_SUFFIX)] in names:
            return stripped[: -len(ANSWER_DEFAULT_SUFFIX)], True
        selected = selected_names(answer, names)
        if len(selected) == 1:
            return selected[0], False
        refusal = [f"{subject}: {', '.join(selected)} selects {len(selected)} {what}; keep one."]


def _with_labels(
    dataset: DatasetConfig, subjects_dir: str, lines: dict[str, ScanChoice], answers: dict[str, str]
) -> dict[str, ScanChoice]:
    """``lines`` (file order) with the graph_label of each answered subject folder; one with no line gets one."""
    result = dict(lines)
    for subject, label in answers.items():
        line = result.get(subject) or _new_line(dataset, subjects_dir, subject)
        result[subject] = ScanChoice(line.acquisitions, label, line.graph_folders)
    return result


def _with_folders(
    dataset: DatasetConfig,
    subjects_dir: str,
    lines: dict[str, ScanChoice],
    plan: GraphPlan,
    answers: dict[str, str],
) -> dict[str, ScanChoice]:
    """``lines`` with the graph folders of each subject folder holding an answered scan: the answer for that scan, the
    folders of its listed graphs for its other scans (so they stay listed), scan order."""
    result = dict(lines)
    answered = {plan.subjects[key] for key in answers}
    for subject in answered:
        line = result.get(subject) or _new_line(dataset, subjects_dir, subject)
        subject_dir = os.path.join(subjects_dir, subject)
        folders = list(line.graph_folders)
        for key, pools in plan.pools.items():
            if plan.subjects[key] != subject:
                continue
            chosen = (
                [answers[key]] if key in answers else [compute_graph_folder(subject_dir, p) for p in _firsts(pools)]
            )
            folders.extend(folder for folder in chosen if folder not in folders)
        result[subject] = ScanChoice(line.acquisitions, line.graph_label, tuple(folders))
    return result


def _firsts(pools: dict[str, list[str]]) -> list[str]:
    """The listed graph of each side of a scan (the first of its pool)."""
    return [pool[0] for pool in pools.values() if pool]


def _new_line(dataset: DatasetConfig, subjects_dir: str, subject: str) -> ScanChoice:
    """A line for a subject folder named on none: every acquisition folder --session keeps there (outside BIDS mode)
    when it holds a t1mri folder, else none."""
    if not os.path.isdir(os.path.join(subjects_dir, subject, T1MRI_DIR)):
        return ScanChoice()
    names = kept_acquisitions(subjects_dir, "" if dataset.bids else dataset.session).get(subject, [])
    return ScanChoice(acquisitions=tuple(names))
