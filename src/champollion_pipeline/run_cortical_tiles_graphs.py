"""
Stage 2 graph handoff: the graphs of each scan, found by graph selection, as the map cortical_tiles reads.

Without --path_to_graph, run_cortical_tiles lists the graphs below its input once (the StageIndexer port's
select_graphs), chooses per scan and hemisphere the graph to crop (cortical_tiles' select_graphs: a graph of the chosen
labelling set in preference to an unlabelled one, then the first in natural path order, for now) and hands
generate_sulcal_regions the result as a ``--graphs`` file: {entry key: {"L": [.arg], "R": [.arg]}}. The entry key is
the scan_key of the graph's subject folder and path: the subject folder name outside BIDS mode, the scan key (the key
cortical_tiles gives that graph's crops) in BIDS mode. In BIDS mode the --session, --run and --analysis filters narrow
the graphs of the subject folders holding no t1mri folder. Outside BIDS mode --session and the --scan-choices lines
narrow the graphs of a classic subject folder to its kept t1mri acquisition folders (an equal name first). The
pipeline owns this choice; cortical_tiles does none once it is given a map (anticorruption layer: select_graphs is its
pure function, called through this module only).

Inputs:
    input_abs: absolute folder of subject folders; label: the --graph_label value or None
    select: the port's select_graphs (FileIndexStageIndexer("").select_graphs), or the --path_to_graph glob
    bids, filters: the run's options; choices: subject folder name -> acquisition folder name (--scan-choices)
Outputs:
    GraphListing: the map, the subject folder of each entry, the entries listed with an unlabelled graph, the subject
    folders with several labelling sets (to stop on, when no label was given); a graphs file for the crop command.
"""

import json
import logging
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from tempfile import TemporaryDirectory

from cortical_tiles.brainvisa.subject_graphs import GraphSelection, SeveralLabellingSetsError, select_graphs

from champollion_pipeline.file_indexer.pipeline_checks import T1MRI_DIR, kept_acquisitions
from champollion_pipeline.file_indexer.scan_id import scan_key
from champollion_pipeline.utils.graph_item import GraphItem

logger = logging.getLogger(
    "champollion_pipeline.run_cortical_tiles"
)  # the stage 2 logger, as the other stage 2 modules

GRAPH_SIDES = ("L", "R")
GRAPHS_FILENAME = "graphs.json"
GraphsMap = dict[str, dict[str, list[str]]]  # entry key -> side -> absolute .arg paths
Select = Callable[..., list[GraphItem]]  # select(folder) or select(folder, filters): the port's select_graphs


@dataclass
class GraphListing:
    """What graph selection chose below an input.

    graphs: entry key -> side -> the listed graphs (at most one per side, an empty list for a side without).
    subjects: entry key -> the subject folder name of the entry; same keys as graphs.
    unlabelled: entry key -> the sides whose listed graph is unlabelled.
    several_sets: subject folder path -> sorted labelling sets, for each subject folder holding several of them
        while no label was given.
    """

    graphs: GraphsMap = field(default_factory=dict)
    subjects: dict[str, str] = field(default_factory=dict)
    unlabelled: dict[str, tuple[str, ...]] = field(default_factory=dict)
    several_sets: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def has_side(self, subject: str, side: str) -> bool:
        """True when an entry of the subject folder ``subject`` lists a graph of ``side``."""
        return any(self.graphs[key].get(side) for key, owner in self.subjects.items() if owner == subject)


def graph_filters(session: str, run: str, analysis: str) -> dict[str, str]:
    """The select_graphs filters: keys session, run and analysis in that order, non-empty values only, unchanged."""
    values = {"session": session, "run": run, "analysis": analysis}
    result = {name: value for name, value in values.items() if value}
    assert len(result) <= 3, "stage2_graph_handoff.graph_filters post: len(result) <= 3"
    return result


def list_subject_graphs(  # noqa: PLR0913 - keyword-only run options beside the three positional inputs
    input_abs: str,
    label: str | None,
    select: Select,
    *,
    bids: bool = False,
    filters: Mapping[str, str] | None = None,
    choices: Mapping[str, str] | None = None,
) -> GraphListing:
    """List the graphs of each scan below ``input_abs``, one entry per entry key (scan_key).

    A scan with no graph gets no entry. With ``label`` None and a subject folder holding graphs of two or more
    labelling sets (all its graphs, filters not applied), nothing is listed for it and it goes to ``several_sets``;
    all such folders are collected. In BIDS mode with non-empty ``filters``, a subject folder holding no t1mri folder
    keeps only its graphs that ``select(input_abs, filters)`` returns. Outside BIDS mode only ``filters["session"]``
    is read: with it or with ``choices``, a classic subject folder keeps the graphs of its acquisition folders that
    kept_acquisitions(input_abs, session) keeps and, when ``choices`` names it, of that acquisition alone; a graph
    outside any acquisition folder is left out. Subject folders holding no t1mri folder are not narrowed there.

    Raises:
        LooseGraphError: from ``select``, a graph directly in ``input_abs`` outside any subject folder.
        NotADirectoryError: from ``select``, ``input_abs`` is no folder.
        ValueError: from ``select`` or kept_acquisitions, a filter that is no valid regular expression.

    Complexity: O(graphs below input_abs) per select call (two with filters) plus the sort of each entry's graphs.
    """
    assert len(input_abs) > 0, 'stage2_graph_handoff.list_subject_graphs pre: len(params["input_abs"]) > 0'
    by_subject = _group_by_subject(input_abs, select(input_abs))
    kept = set(_absolute_paths(input_abs, select(input_abs, filters))) if bids and filters else None
    acquisitions = None if bids else _kept_acquisitions(input_abs, (filters or {}).get("session", ""), choices or {})
    listing = GraphListing()
    for subject, arg_paths in by_subject.items():
        subject_dir = os.path.join(input_abs, subject)
        try:
            select_graphs(subject_dir, arg_paths, label)  # the labelling-set stop, over all the subject's graphs
        except SeveralLabellingSetsError as error:
            listing.several_sets.update(error.sets_by_folder)
            continue
        arg_paths = _narrowed(subject_dir, arg_paths, kept, (acquisitions or {}).get(subject))
        for key, entry_paths in _group_by_entry_key(subject, arg_paths, bids).items():
            _add_entry(listing, key, subject, select_graphs(subject_dir, entry_paths, label))
    assert listing is not None, "stage2_graph_handoff.list_subject_graphs post: result is not None"
    return listing


def _narrowed(
    subject_dir: str, arg_paths: list[str], kept: set[str] | None, acquisitions: set[str] | None
) -> list[str]:
    """The paths of one subject folder left by the filters.

    kept: the BIDS-filtered paths, read for a subject folder holding no t1mri folder; acquisitions: the acquisition
    folder names a classic subject folder keeps (None: not narrowed).
    """
    if kept is not None and not os.path.isdir(os.path.join(subject_dir, T1MRI_DIR)):
        arg_paths = [path for path in arg_paths if path in kept]
    if acquisitions is not None:
        arg_paths = [path for path in arg_paths if acquisition_of(subject_dir, path) in acquisitions]
    return arg_paths


def _kept_acquisitions(input_abs: str, session: str, choices: Mapping[str, str]) -> dict[str, set[str]] | None:
    """Classic subject folder -> the acquisition folder names its graphs may come from; None when nothing narrows.

    kept_acquisitions(input_abs, session), each subject folder named in ``choices`` narrowed to its line's
    acquisition (none when session leaves that one out).
    """
    if not session and not choices:
        return None
    return {
        subject: {name for name in names if subject not in choices or name == choices[subject]}
        for subject, names in kept_acquisitions(input_abs, session).items()
    }


def acquisition_of(subject_dir: str, path: str) -> str | None:
    """The <acquisition> of a path <subject_dir>/t1mri/<acquisition>/..., else None; pure, no I/O."""
    relative = os.path.relpath(path, subject_dir).split(os.sep)
    result = relative[1] if len(relative) > 2 and relative[0] == T1MRI_DIR else None
    assert result is None or "/" not in result, "stage2_graph_handoff.acquisition_of post: one folder name"
    return result


def _absolute_paths(input_abs: str, items: list[GraphItem]) -> list[str]:
    """The absolute path of each item, in item order."""
    return [os.path.join(input_abs, *item.path.split("/")) for item in items]


def _group_by_subject(input_abs: str, items: list[GraphItem]) -> dict[str, list[str]]:
    """Subject folder name -> the absolute paths of its items, first-seen order kept."""
    by_subject: dict[str, list[str]] = {}
    for item, path in zip(items, _absolute_paths(input_abs, items), strict=True):
        by_subject.setdefault(str(item.attributes["subject"]), []).append(path)
    return by_subject


def _group_by_entry_key(subject: str, arg_paths: list[str], bids: bool) -> dict[str, list[str]]:
    """scan_key(subject, path, bids) -> the paths of that key, first-seen order kept."""
    by_key: dict[str, list[str]] = {}
    for path in arg_paths:
        by_key.setdefault(scan_key(subject, path, bids), []).append(path)
    return by_key


def _add_entry(listing: GraphListing, key: str, subject: str, selection: GraphSelection) -> None:
    """Record the cortical_tiles selection of one entry: its graphs per side, its subject, its unlabelled sides."""
    listing.graphs[key] = {side: list(selection.graphs[side]) for side in GRAPH_SIDES}
    listing.subjects[key] = subject
    if selection.unlabelled_sides:
        listing.unlabelled[key] = tuple(selection.unlabelled_sides)


def log_unlabelled(listing: GraphListing) -> None:
    """One WARNING per entry listed with an unlabelled graph, naming its key and hemispheres."""
    for key, sides in sorted(listing.unlabelled.items()):
        logger.warning(f"{key}: the listed graph of hemisphere {', '.join(sides)} is unlabelled")


def compute_several_sets_message(listing: GraphListing) -> str:
    """The ERROR text naming each subject folder with several labelling sets and its sets, and the option to give."""
    return str(SeveralLabellingSetsError(listing.several_sets))


@contextmanager
def write_graphs_file(graphs: GraphsMap) -> Iterator[str]:
    """Write ``graphs`` as JSON in a temporary folder and yield the file's path; the folder goes away on exit."""
    assert len(graphs) >= 0, 'stage2_graph_handoff.write_graphs_file pre: len(params["graphs"]) >= 0'
    with TemporaryDirectory(prefix="graphs_map_") as folder:
        path = os.path.join(folder, GRAPHS_FILENAME)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(graphs, stream, indent=1, sort_keys=True)
        assert len(path) > 0, "stage2_graph_handoff.write_graphs_file post: len(result) > 0"
        yield path
