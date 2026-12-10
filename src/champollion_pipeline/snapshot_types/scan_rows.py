"""Stage 6 scans as stage 2 keeps them: which scans the snapshots input QC judges and the sulcal snapshots render.

Stage 2 (run_cortical_tiles.py) keys each scan by its scan key and narrows its graphs by --graph_label, --session,
--run, --analysis, --scan-choices and --bids through graph_plan.compute_graph_plan. Stage 6 calls the same rule with
the same inputs, so its keys and graph pools equal stage 2's, then narrows them by its own --subject and
--acquisition. Core layer: imports kernel modules and snapshot_types.sulcal only; never a stage module nor config.
"""

import os
from collections.abc import Collection
from dataclasses import dataclass, field, fields

from champollion_utils.script_builder import ScriptBuilder

from champollion_pipeline.file_indexer.graph_plan import GraphPlan, Select, compute_graph_plan
from champollion_pipeline.file_indexer.pipeline_checks import T1MRI_DIR, FileIndexStageIndexer, natural_key
from champollion_pipeline.flag_aliases import add_kebab_argument
from champollion_pipeline.snapshot_types.sulcal import HEMISPHERES, SIDE_NAME, discover_sulcal_graphs
from champollion_pipeline.utils.graph_item import GraphItem
from champollion_pipeline.utils.scan_choices import ScanChoice, read_scan_choices
from champollion_pipeline.utils.subject_folders import find_graph_subject_folder

# The select_graphs filter fields, in the order of config.GRAPH_SELECTION_FIELDS (not imported: config belongs to the
# Orchestration context, which AnalysisSnapshots does not import).
_FILTER_FIELDS: tuple[str, ...] = ("session", "run", "analysis")
# The stage 2 selection options stage 6 takes, under stage 2's names.
SCAN_SELECTION_OPTIONS: tuple[str, ...] = (
    "--graph-label",
    "--session",
    "--run",
    "--analysis",
    "--scan-choices",
    "--bids",
)
# option -> (argparse action, default, metavar, help clause); --bids is a flag: its clause only.
_OPTION_SETTINGS: dict[str, tuple] = {
    "--graph-label": ("append", None, "LABEL", "the labelling set kept, in priority order, repeatable"),
    "--session": ("store", "", "REGEX", "the session or acquisition folders kept"),
    "--run": ("store", "", "REGEX", "the run- folders kept"),
    "--analysis": ("store", "", "REGEX", "the ana- folders kept"),
    "--scan-choices": ("store", "", "FILE", "the acquisition and labelling set kept per subject"),
    "--bids": ("BIDS-named input, scans keyed by their ses, acq, run and ana entities",),
}
# The selection options declared in kebab-case with their underscore spelling as a deprecated alias.
_KEBAB_ALIASED = frozenset({"--graph-label"})
_HELP = (
    "As run_cortical_tiles.py {option}: {clause}; it selects the graphs the snapshots input QC judges and the sulcal "
    "snapshots render."
)

ScanSides = dict[str, list[GraphItem]]  # "left"/"right" -> the discovered items of one scan's pool on that side


@dataclass(frozen=True)
class ScanSelection:
    """The stage 2 selection options and --subject, --acquisition given to generate_snapshots."""

    subject: str | None = None
    acquisition: str | None = None
    graph_label: tuple[str, ...] = ()
    session: str = ""
    run: str = ""
    analysis: str = ""
    scan_choices: str = ""
    bids: bool = False

    @classmethod
    def from_args(cls, args: object | None) -> "ScanSelection":
        """The selection of parsed ``args``: each field from the attribute of its name; None or "" is the default."""
        values = {}
        for item in fields(cls):
            value = getattr(args, item.name, None)
            if value is not None and value != "":
                values[item.name] = tuple(value) if item.name == "graph_label" else value
        return cls(**values)

    def compute_filters(self) -> dict[str, str]:
        """The select_graphs filters: session, run, analysis in that order, non-empty values only."""
        return {name: getattr(self, name) for name in _FILTER_FIELDS if getattr(self, name)}

    def fetch_choices(self) -> dict[str, ScanChoice]:
        """The --scan-choices lines, {} without a file; ScanChoicesFileError (a ValueError) propagates."""
        return read_scan_choices(self.scan_choices) if self.scan_choices else {}


@dataclass(frozen=True)
class ScanGraphs:
    """Scan key (natural order) -> left/right -> the discovered items of the stage 2 pool of that scan and side."""

    by_key: dict[str, ScanSides] = field(default_factory=dict)

    def find_first_kept(self, excluded: Collection[str]) -> ScanSides:
        """The item lists of the first scan key not in ``excluded``, as new lists; both empty when there is none."""
        key = next((key for key in self.by_key if key not in excluded), None)
        result = (
            {hemi: [] for hemi in HEMISPHERES} if key is None else {h: list(v) for h, v in self.by_key[key].items()}
        )
        assert key is None or result == self.by_key[key], "ScanGraphs.find_first_kept post: the lists of a kept key"
        assert key is not None or not any(result.values()), "ScanGraphs.find_first_kept post: both lists empty"
        return result


def add_scan_selection_options(script: ScriptBuilder) -> None:
    """Add the stage 2 selection options to ``script``'s parser, with stage 2's names, dests, defaults and metavars."""
    for option in SCAN_SELECTION_OPTIONS:
        *settings, clause = _OPTION_SETTINGS[option]
        help_text = _HELP.format(option=option, clause=clause)
        if option == "--bids":
            script.add_flag(option, help_text)
        else:
            action, default, metavar = settings
            if option in _KEBAB_ALIASED:
                add_kebab_argument(
                    script.parser, option, action=action, default=default, metavar=metavar, help=help_text
                )
            else:
                script.add_argument(option, action=action, default=default, metavar=metavar, help=help_text)


def list_scan_graphs(
    morphologist_dir: str, args: object | None = None, items: list[GraphItem] | None = None
) -> ScanGraphs:
    """The scans stage 2 keeps under ``morphologist_dir``, narrowed to --subject and --acquisition, with their items.

    ``items`` is the discover_graphs result when the caller holds it, else it is discovered now.

    Raises:
        ValueError: a wrong --scan-choices acquisition cell, an unreadable --scan-choices file, a filter that is no
            valid regular expression (compute_graph_plan, read_scan_choices).
        LooseGraphError, NotADirectoryError: from discovery.

    Complexity: one select walk per parent of subject folders plus compute_graph_plan's sorts.
    """
    selection = ScanSelection.from_args(args)
    if items is None:
        items = discover_sulcal_graphs(morphologist_dir)
    if not items:
        return ScanGraphs({})
    root = os.path.abspath(morphologist_dir)
    choices = selection.fetch_choices()
    kept: dict[str, dict[str, list[str]]] = {}
    for parent, subject_dirs in _list_subject_dirs(root, items, selection.subject).items():
        select = _select_parent(root, parent, subject_dirs)
        plan = compute_graph_plan(
            parent,
            selection.graph_label,
            select,
            bids=selection.bids,
            filters=selection.compute_filters(),
            choices=choices,
        )
        for key, pools in plan.pools.items():
            if key not in kept and _keep_key(plan, key, selection):
                kept[key] = pools
    return _map_items(root, items, kept)


def _list_subject_dirs(root: str, items: list[GraphItem], subject: str | None) -> dict[str, list[str]]:
    """Parent folder (natural order) -> its subject folders (absolute) holding ``items``, narrowed to ``subject``."""
    root_name = os.path.basename(root)
    by_parent: dict[str, list[str]] = {}
    for item in items:
        if subject is not None and item.attributes["subject"] != subject:
            continue
        *parts, name = item.path.split("/")
        folder = os.path.join(root, *(find_graph_subject_folder(root_name, tuple(parts), name) or ()))
        subject_dirs = by_parent.setdefault(os.path.dirname(folder), [])
        if folder not in subject_dirs:
            subject_dirs.append(folder)
    return {parent: by_parent[parent] for parent in sorted(by_parent, key=natural_key)}


def _select_parent(root: str, parent: str, subject_dirs: list[str]) -> Select:
    """Stage 2's select on ``parent`` when it is ``root`` or below it, else the subject folder's prefixed select."""
    if parent == root or parent.startswith(root + os.sep):
        return FileIndexStageIndexer("").select_graphs
    return _select_subject_folder(subject_dirs[0])


def _select_subject_folder(subject_dir: str) -> Select:
    """A select on the parent of ``subject_dir`` that lists ``subject_dir`` alone, item paths prefixed by its name."""
    prefix = os.path.basename(subject_dir)
    indexer = FileIndexStageIndexer("")

    def select(_folder: str, filters=None) -> list[GraphItem]:
        found = indexer.select_graphs(subject_dir, filters)
        return [GraphItem(f"{prefix}/{item.path}", item.attributes) for item in found]

    return select


def _find_acquisition_folder(path: str) -> str | None:
    """The folder right below the last t1mri folder of ``path`` (its last component read as a file name); else None."""
    folders = path.split(os.sep)[:-1]
    if T1MRI_DIR not in folders:
        return None
    index = len(folders) - 1 - folders[::-1].index(T1MRI_DIR)
    return folders[index + 1] if index + 1 < len(folders) else None


def _keep_key(plan: GraphPlan, key: str, selection: ScanSelection) -> bool:
    """Tell whether scan ``key`` of ``plan`` belongs to --subject and --acquisition, when given."""
    if selection.subject is not None and plan.subjects[key] != selection.subject:
        return False
    if selection.acquisition is None:
        return True
    paths = (path for pool in plan.pools[key].values() for path in pool)
    return any(_find_acquisition_folder(path) == selection.acquisition for path in paths)


def _map_items(root: str, items: list[GraphItem], kept: dict[str, dict[str, list[str]]]) -> ScanGraphs:
    """ScanGraphs of the kept pools: each absolute pool path mapped back to its discovered item, keys natural order."""
    index = {os.path.join(root, *item.path.split("/")): item for item in items}
    by_key = {
        key: {SIDE_NAME[side]: [index[path] for path in kept[key].get(side, [])] for side in SIDE_NAME}
        for key in sorted(kept, key=natural_key)
    }
    result = ScanGraphs({key: {hemi: sides[hemi] for hemi in HEMISPHERES} for key, sides in by_key.items()})
    assert list(result.by_key) == sorted(result.by_key, key=natural_key), "list_scan_graphs post: natural key order"
    assert all(
        key.startswith(str(item.attributes["subject"]))
        for key, sides in result.by_key.items()
        for found in sides.values()
        for item in found
    ), "list_scan_graphs post: every key starts with the subject attribute of each of its items"
    members = set(items)
    assert all(item in members for sides in result.by_key.values() for found in sides.values() for item in found), (
        "list_scan_graphs post: every listed item is a member of items"
    )
    return result
