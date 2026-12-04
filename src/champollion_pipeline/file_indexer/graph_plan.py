"""Graph plan: the graphs stage 2 chooses among, per scan and hemisphere, after every narrowing and the label rule.

One rule, two callers: main.py's graph choice (scan_choice_graphs: prompts, stops, the answers file) and stage 2's
graph handoff (run_cortical_tiles_graphs: the --graphs map) both call compute_graph_plan with the same inputs, so
main.py asks about exactly the candidates stage 2 would choose among, and stage 2 finds nothing left to choose once the
answers file is written.

A graph's label is the text after the last underscore of the name of the folder holding it (default_session_auto ->
auto); the graphs of one label below a subject folder make one labelling set, named by that label. Labelling sets are
counted after the acquisition choice and the --session, --run and --analysis filters. Per subject folder the kept
label is its --scan-choices graph_label, else the first --graph_label value it holds, else its only label; more than
one label and none kept leaves it undecided. Pure core: the only I/O is the given ``select`` callable (the StageIndexer
port) and ``os.path.isdir`` on each ``<subject folder>/t1mri``.
"""

import os
import posixpath
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from champollion_pipeline.file_indexer.pipeline_checks import (
    T1MRI_DIR,
    compute_folder_label,
    kept_acquisitions,
    natural_key,
)
from champollion_pipeline.file_indexer.scan_id import scan_key
from champollion_pipeline.utils.graph_item import GraphItem
from champollion_pipeline.utils.scan_choices import ScanChoice, find_wrong_acquisition_cells

GRAPH_SIDES = ("L", "R")
Select = Callable[..., list[GraphItem]]  # select(folder) or select(folder, filters): the port's select_graphs
Filters = Mapping[str, str] | None  # the select_graphs filters (session, run, analysis)
Choices = Mapping[str, ScanChoice] | None  # subject folder name -> its --scan-choices line
Sided = list[tuple[str, str]]  # (side, absolute .arg path) of one subject folder's graphs
_NO_CHOICE = ScanChoice()
_WRONG_CELLS_HINT = (
    "Name the t1mri acquisition folder of each subject folder holding a t1mri folder; leave the cell empty for the "
    "others."
)


@dataclass
class GraphPlan:
    """The graphs stage 2 chooses among below one input.

    labels: subject folder name -> the labels of its narrowed graphs, natural order.
    undecided: subject folder name -> those labels, for each subject folder of more than one label and none kept;
        nothing is listed for it.
    pools: entry key -> side -> the absolute .arg paths stage 2 chooses among for that scan and side, natural order.
    subjects: entry key -> its subject folder name; same keys as pools.
    """

    labels: dict[str, tuple[str, ...]] = field(default_factory=dict)
    undecided: dict[str, tuple[str, ...]] = field(default_factory=dict)
    pools: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    subjects: dict[str, str] = field(default_factory=dict)


def compute_graph_plan(  # noqa: PLR0913 - keyword-only run options beside the three positional inputs
    input_abs: str,
    labels: Sequence[str] | None,
    select: Select,
    *,
    bids: bool = False,
    filters: Filters = None,
    choices: Choices = None,
) -> GraphPlan:
    """The graph plan of ``input_abs``: per subject folder its labels, the undecided ones, and per scan the side pools.

    labels: the --graph_label values in priority order; choices: subject folder name -> its --scan-choices line.
    Steps: acquisition cells checked; in BIDS mode with filters, a subject folder holding no t1mri folder keeps the
    graphs ``select(input_abs, filters)`` returns; outside BIDS mode, with --session or a line naming an acquisition,
    a classic subject folder keeps the graphs of the acquisition folders kept_acquisitions keeps (the acquisition
    folders on its lines alone, when it has lines naming some);
    labels counted; kept label chosen; graph_folder lines narrow; graphs grouped by scan_key and side.

    Raises:
        ValueError: a wrong acquisition cell; from ``select`` or kept_acquisitions, a filter that is no valid regular
            expression.
        LooseGraphError, NotADirectoryError: from ``select``.

    Complexity: O(graphs below input_abs) per select call (two with BIDS filters) plus one sort per pool.
    """
    assert len(input_abs) > 0, 'graph_plan.compute_graph_plan pre: len(params["input_abs"]) > 0'
    choices = choices or {}
    groups = _group_by_subject(input_abs, select(input_abs))
    classic = {subject for subject in groups if os.path.isdir(os.path.join(input_abs, subject, T1MRI_DIR))}
    wrong = find_wrong_acquisition_cells(choices, classic, groups)
    if wrong:
        raise ValueError(f"--scan-choices: {'; '.join(wrong)}. {_WRONG_CELLS_HINT}")
    if bids and filters:
        groups = _bids_narrowed(input_abs, groups, classic, select(input_abs, filters))
    if not bids:
        groups = _acquisition_narrowed(input_abs, groups, (filters or {}).get("session", ""), choices)
    plan = GraphPlan()
    for subject, sided in groups.items():
        _add_subject(plan, input_abs, subject, sided, labels or (), choices.get(subject, _NO_CHOICE), bids)
    _check_plan(plan, input_abs)
    return plan


def _add_subject(  # noqa: PLR0913 - one subject folder's inputs
    plan: GraphPlan,
    input_abs: str,
    subject: str,
    sided: Sided,
    given: Sequence[str],
    line: ScanChoice,
    bids: bool,
) -> None:
    """Record one subject folder in ``plan``: its labels, undecided or its kept label's side pools per scan."""
    held = compute_held_labels(path for _side, path in sided)
    plan.labels[subject] = held
    kept = compute_kept_label(held, line.graph_label, given)
    if kept is None and len(held) > 1:
        plan.undecided[subject] = held
        return
    if line.graph_folders:
        subject_dir = os.path.join(input_abs, subject)
        wanted = {posixpath.normpath(value.strip("/")) for value in line.graph_folders}
        sided = [(side, path) for side, path in sided if compute_graph_folder(subject_dir, path) in wanted]
    by_key: dict[str, Sided] = {}
    for side, path in sided:
        by_key.setdefault(scan_key(subject, path, bids), []).append((side, path))
    for key, entry in by_key.items():
        pools = compute_side_pools(entry, kept)
        if any(pools.values()):
            plan.pools[key] = pools
            plan.subjects[key] = subject


def _check_plan(plan: GraphPlan, input_abs: str) -> None:
    """The postconditions of compute_graph_plan."""
    assert set(plan.pools) == set(plan.subjects), (
        'graph_plan.compute_graph_plan post: set(result["pools"]) == set(result["subjects"])'
    )
    assert set(plan.undecided) <= set(plan.labels), (
        'graph_plan.compute_graph_plan post: set(result["undecided"]) <= set(result["labels"])'
    )
    assert not set(plan.subjects.values()) & set(plan.undecided), (
        "graph_plan.compute_graph_plan post: no listed subject folder is undecided"
    )
    assert all(
        os.path.isabs(path)
        and path.endswith(".arg")
        and path.startswith(os.path.join(input_abs, plan.subjects[key]) + os.sep)
        for key, pools in plan.pools.items()
        for pool in pools.values()
        for path in pool
    ), "graph_plan.compute_graph_plan post: every pool path is an absolute .arg below its subject folder"


def get_graph_label(path: str) -> str | None:
    """The label of a graph: compute_folder_label of the name of the folder holding it; pure, no I/O."""
    result = compute_folder_label(os.path.basename(os.path.dirname(path)))
    assert result is None or (len(result) > 0 and "_" not in result), (
        'graph_plan.get_graph_label post: result is None or (len(result) > 0 and "_" not in result)'
    )
    return result


def compute_held_labels(paths: Iterable[str]) -> tuple[str, ...]:
    """The distinct labels of ``paths`` (None left out), in natural order."""
    result = tuple(sorted({label for label in map(get_graph_label, paths) if label is not None}, key=natural_key))
    assert list(result) == sorted(set(result), key=natural_key), (
        "graph_plan.compute_held_labels post: list(result) == sorted(set(result), key=natural_key)"
    )
    return result


def compute_kept_label(held: Sequence[str], line_label: str, given: Sequence[str]) -> str | None:
    """The label a subject folder keeps: its line's graph_label when non-empty, else the first of ``given`` it holds,
    else its only label, else None."""
    if line_label:
        result: str | None = line_label
    else:
        result = next((label for label in given if label in held), None)
        if result is None and len(held) == 1:
            result = held[0]
    assert result is None or result == line_label or result in held, (
        'graph_plan.compute_kept_label post: result is None or result == params["line_label"] or result in '
        'params["held"]'
    )
    return result


def compute_side_pools(sided: Iterable[tuple[str, str]], label: str | None) -> dict[str, list[str]]:
    """Side -> the paths of that side labelled ``label`` (none when it is None), else its unlabelled paths; each list
    in natural order."""
    entries = list(sided)
    pools = {}
    for side in GRAPH_SIDES:
        paths = [path for entry_side, path in entries if entry_side == side]
        pool = [path for path in paths if label is not None and get_graph_label(path) == label]
        if not pool:
            pool = [path for path in paths if get_graph_label(path) is None]
        pools[side] = sorted(pool, key=natural_key)
    return pools


def compute_graph_folder(subject_dir: str, path: str) -> str:
    """The folder holding ``path``, relative to ``subject_dir``, in POSIX form; pure, no I/O."""
    return os.path.relpath(os.path.dirname(path), subject_dir).replace(os.sep, "/")


def _group_by_subject(input_abs: str, items: list[GraphItem]) -> dict[str, Sided]:
    """Subject folder name -> (side, absolute path) of its items holding a side, first-seen order kept."""
    groups: dict[str, Sided] = {}
    for item in items:
        side = item.attributes.get("hemisphere")
        if side is not None:
            path = os.path.join(input_abs, *item.path.split("/"))
            groups.setdefault(str(item.attributes["subject"]), []).append((str(side), path))
    return groups


def _sided_paths(input_abs: str, items: list[GraphItem]) -> Sided:
    """(side, absolute path) of each item, in item order."""
    return [(str(item.attributes.get("hemisphere")), os.path.join(input_abs, *item.path.split("/"))) for item in items]


def _bids_narrowed(
    input_abs: str, groups: dict[str, Sided], classic: set[str], filtered: list[GraphItem]
) -> dict[str, Sided]:
    """``groups`` with each subject folder holding no t1mri folder narrowed to the ``filtered`` items' paths."""
    kept = {path for _side, path in _sided_paths(input_abs, filtered)}
    return {s: sided if s in classic else [(d, p) for d, p in sided if p in kept] for s, sided in groups.items()}


def _acquisition_narrowed(
    input_abs: str, groups: dict[str, Sided], session: str, choices: Mapping[str, ScanChoice]
) -> dict[str, Sided]:
    """``groups`` with each classic subject folder narrowed to its kept acquisition folders, when --session or a line
    naming an acquisition narrows; else unchanged."""
    if not session and not any(choice.acquisitions for choice in choices.values()):
        return groups
    names = kept_acquisitions(input_abs, session)
    return {s: _in_acquisitions(input_abs, s, sided, names, choices) for s, sided in groups.items()}


def _in_acquisitions(
    input_abs: str,
    subject: str,
    sided: Sided,
    names: Mapping[str, list[str]],
    choices: Mapping[str, ScanChoice],
) -> Sided:
    """The paths of a classic subject folder whose acquisition folder ``names`` keeps (the acquisition folders on its
    lines alone when its lines name some); a subject folder absent from ``names`` is not narrowed."""
    if subject not in names:
        return sided
    lined = choices.get(subject, _NO_CHOICE).acquisitions
    kept = {name for name in names[subject] if not lined or name in lined}
    subject_dir = os.path.join(input_abs, subject)
    return [(side, path) for side, path in sided if _acquisition_of(subject_dir, path) in kept]


def _acquisition_of(subject_dir: str, path: str) -> str | None:
    """The <acquisition> of a path <subject_dir>/t1mri/<acquisition>/..., else None; pure, no I/O."""
    relative = os.path.relpath(path, subject_dir).split(os.sep)
    return relative[1] if len(relative) > 2 and relative[0] == T1MRI_DIR else None
