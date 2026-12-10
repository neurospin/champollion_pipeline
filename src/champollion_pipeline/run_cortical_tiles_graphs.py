"""
Stage 2 graph handoff: the graphs of each scan, found by graph selection, as the map cortical_tiles reads.

Without --path_to_graph, run_cortical_tiles lists the graphs below its input once (the StageIndexer port's
select_graphs), chooses per scan and hemisphere the graph to crop (graph_plan, the rule main.py's graph choice also
applies: the graphs of the subject folder's kept labelling set in preference to unlabelled ones, then the first in
natural path order) and hands generate_sulcal_regions the result as a ``--graphs`` file: {entry key: {"L": [.arg],
"R": [.arg]}}. The entry key is the scan_key of the graph's subject folder and path: outside BIDS mode the subject
folder name, followed by "_" and the t1mri acquisition folder name for a graph held in a named acquisition folder; in
BIDS mode the scan key (the key cortical_tiles gives that graph's crops). In BIDS mode the --session,
--run and --analysis filters narrow the graphs of the subject folders holding no t1mri folder. Outside BIDS mode
--session and the --scan-choices acquisitions narrow the graphs of a classic subject folder to its kept t1mri
acquisition folders (an equal name first); in both modes the --scan-choices graph_label and graph_folder values narrow
too. The pipeline owns this choice; cortical_tiles does none once it is given a map (anticorruption layer: this module
imports no cortical_tiles code).

Inputs:
    input_abs: absolute folder of subject folders; labels: the --graph_label values, in priority order
    select: the port's select_graphs (FileIndexStageIndexer("").select_graphs), or the --path_to_graph glob
    bids, filters: the run's options; choices: subject folder name -> its --scan-choices line (ScanChoice)
Outputs:
    GraphListing: the map, the subject folder of each entry, the entries listed with an unlabelled graph, the subject
    folders with several labelling sets and none kept (to stop on); a graphs file for the crop command.
"""

import argparse
import functools
import json
import logging
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from tempfile import TemporaryDirectory

from champollion_utils.script_builder import ScriptBuilder

from champollion_pipeline.file_indexer.graph_plan import GRAPH_SIDES, compute_graph_plan, get_graph_label
from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer
from champollion_pipeline.flag_aliases import add_kebab_argument
from champollion_pipeline.utils.graph_item import GraphItem
from champollion_pipeline.utils.scan_choices import ScanChoice, read_scan_choices

logger = logging.getLogger(
    "champollion_pipeline.run_cortical_tiles"
)  # the stage 2 logger, as the other stage 2 modules

GRAPHS_FILENAME = "graphs.json"
GraphsMap = dict[str, dict[str, list[str]]]  # entry key -> side -> absolute .arg paths
Select = Callable[..., list[GraphItem]]  # select(folder) or select(folder, filters): the port's select_graphs

# The stage 2 option helps (run_cortical_tiles' parser).
GRAPH_LABEL_HELP = (
    "Label of a labelling set: the text after the last underscore of a graph folder name (auto for "
    "default_session_auto). Repeatable, in priority order: a subject folder holding several labelling sets and no "
    "--scan-choices graph_label keeps the first given label it holds. Without one, several labelling sets stop the run "
    "(status 2)."
)
GRAPH_FILTER_HELP = (
    "Regular expression matched at the start of the {prefix} folder name (Python re.match) of a graph of a subject "
    "folder holding no t1mri folder, read with --bids; a value equal to a folder name selects that folder alone."
    "{extra} Default empty: no filter."
)
SESSION_EXTRA = (
    " Without --bids, it matches the t1mri acquisition folder name of a classic subject folder "
    "(<subject>/t1mri/<acquisition>) the same way: every acquisition folder it matches is kept."
)
SCAN_CHOICES_HELP = (
    "Tab-separated file with a header line and the columns participant_id (subject folder name), acquisition (t1mri "
    "acquisition folder name, empty for a subject folder holding no t1mri folder), graph_label (a label) and "
    "graph_folder (a graph folder relative to the subject folder; one line per folder). Without --bids, for each "
    "subject folder named, only the graphs of the acquisition folders on its lines are listed (one line per "
    "acquisition folder); in both modes, only the graphs of its graph_label labelling set and of its graph_folder "
    "folders. Default empty: no file."
)


def add_graph_selection_options(script: ScriptBuilder) -> None:
    """Register the stage 2 graph selection options, --path-to-graph to --scan-choices, on the parser."""
    add_kebab_argument(
        script.parser,
        "--path-to-graph",
        type=str,
        default=None,
        help=(
            "Contains the sub-path that, for each subject, permits getting the sulcal graphs. "
            "Without it, the graphs of each subject folder are found by graph discovery."
        ),
    )
    add_kebab_argument(
        script.parser, "--graph-label", action="append", default=None, metavar="LABEL", help=GRAPH_LABEL_HELP
    )
    (
        script.add_argument(
            "--session",
            default="",
            metavar="REGEX",
            help=GRAPH_FILTER_HELP.format(prefix="ses-", extra=SESSION_EXTRA),
        )
        .add_argument("--run", default="", metavar="REGEX", help=GRAPH_FILTER_HELP.format(prefix="run-", extra=""))
        .add_argument("--analysis", default="", metavar="REGEX", help=GRAPH_FILTER_HELP.format(prefix="ana-", extra=""))
        .add_argument("--scan-choices", default="", metavar="FILE", help=SCAN_CHOICES_HELP)
    )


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


def graph_filters(session: str, run: str, analysis: str) -> dict[str, str]:
    """The select_graphs filters: keys session, run and analysis in that order, non-empty values only, unchanged."""
    values = {"session": session, "run": run, "analysis": analysis}
    result = {name: value for name, value in values.items() if value}
    assert len(result) <= 3, "stage2_graph_handoff.graph_filters post: len(result) <= 3"
    return result


def list_subject_graphs(  # noqa: PLR0913 - keyword-only run options beside the three positional inputs
    input_abs: str,
    labels: Sequence[str] | None,
    select: Select,
    *,
    bids: bool = False,
    filters: Mapping[str, str] | None = None,
    choices: Mapping[str, ScanChoice] | None = None,
) -> GraphListing:
    """List the graphs of each scan below ``input_abs``, one entry per entry key (scan_key), over compute_graph_plan.

    labels: the --graph_label values in priority order (None reads as none); choices: the --scan-choices lines. Each
    entry lists per side the first graph of its pool in natural order (the kept labelling set's, else an unlabelled
    one). A scan with no graph gets no entry. A subject folder of several labelling sets and none kept lists nothing
    and goes to ``several_sets``; all such folders are collected.

    Raises:
        LooseGraphError: from ``select``, a graph directly in ``input_abs`` outside any subject folder.
        NotADirectoryError: from ``select``, ``input_abs`` is no folder.
        ValueError: a wrong --scan-choices acquisition cell; from ``select`` or kept_acquisitions, a filter that is no
            valid regular expression.

    Complexity: compute_graph_plan's.
    """
    assert len(input_abs) > 0, 'stage2_graph_handoff.list_subject_graphs pre: len(params["input_abs"]) > 0'
    plan = compute_graph_plan(input_abs, labels or [], select, bids=bids, filters=filters, choices=choices)
    listing = GraphListing()
    for key, pools in plan.pools.items():
        listing.graphs[key] = {side: pools.get(side, [])[:1] for side in GRAPH_SIDES}
        listing.subjects[key] = plan.subjects[key]
        unlabelled = tuple(
            side
            for side in GRAPH_SIDES
            if listing.graphs[key][side] and get_graph_label(listing.graphs[key][side][0]) is None
        )
        if unlabelled:
            listing.unlabelled[key] = unlabelled
    listing.several_sets = {os.path.join(input_abs, subject): sets for subject, sets in plan.undecided.items()}
    assert listing is not None, "stage2_graph_handoff.list_subject_graphs post: result is not None"
    assert set(listing.graphs) == set(listing.subjects), (
        "stage2_graph_handoff.list_subject_graphs post: set(graphs) == set(subjects)"
    )
    assert all(len(paths) <= 1 for entry in listing.graphs.values() for paths in entry.values()), (
        "stage2_graph_handoff.list_subject_graphs post: each side holds at most one path"
    )
    return listing


def list_run_graphs(
    input_abs: str,
    args: argparse.Namespace,
    glob_select: Select,
    *,
    choices: Mapping[str, ScanChoice] | None = None,
) -> GraphListing | None:
    """The graph listing of a stage 2 run: always without --path_to_graph; with it, only when --session or
    --scan-choices narrows a non-BIDS run (the folders --path_to_graph matches are then listed, and the rest of the
    run is a map run). None for the legacy --path_to_graph route. One WARNING per unlabelled listing found by graph
    discovery. A --scan-choices file that cannot be read raises ScanChoicesFileError, a ValueError.

    glob_select: the --path_to_graph glob (run_cortical_tiles_inputs.glob_graph_items), passed in by the caller.
    choices: when not None, the scan choices to apply in place of the --scan-choices file (not read then): the
    in-memory answers of plan_mode.
    """
    if choices is None:
        choices = read_scan_choices(args.scan_choices) if args.scan_choices else {}
    narrows = not args.bids and bool(args.session or choices)
    if args.path_to_graph is not None and not narrows:
        return None
    if args.path_to_graph is None:
        select = FileIndexStageIndexer("").select_graphs
    else:
        select = functools.partial(glob_select, path_to_graph=args.path_to_graph)
    listing = list_subject_graphs(
        input_abs,
        args.graph_label,
        select,
        bids=args.bids,
        filters=graph_filters(args.session, args.run, args.analysis),
        choices=choices,
    )
    if args.path_to_graph is None:
        log_unlabelled(listing)
    args.path_to_graph = None
    return listing


def log_unlabelled(listing: GraphListing) -> None:
    """One WARNING per entry listed with an unlabelled graph, naming its key and hemispheres."""
    for key, sides in sorted(listing.unlabelled.items()):
        logger.warning(f"{key}: the listed graph of hemisphere {', '.join(sides)} is unlabelled")


def compute_several_sets_message(listing: GraphListing) -> str:
    """The ERROR text naming each subject folder with several labelling sets and its sets, and the option to give."""
    named = "; ".join(f"{folder}: several labelling sets {list(sets)}" for folder, sets in listing.several_sets.items())
    return f"{named}; name one with a graph label (--graph-label)"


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
