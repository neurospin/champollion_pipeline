"""The scan choices of a batch run, made once before any stage.

User rule 2026-11-30 "If there are choices make them interactive": where stage 2 would keep the first of several
candidates silently, main.py asks on a terminal or, without one, takes a filter flag or stops with exit status 2.
choose_scans runs once, in sequential mode with run_cortical_tiles enabled, before the replay config is written, so the
replay holds the answers.

- Outside BIDS mode, each classic subject folder (<subject>/t1mri/<acquisition>) left with more than one acquisition
  folder that --session keeps, named on no --scan-choices line and holding no --acquisition-default name (the first
  one it holds wins), gets one acquisition prompt on a terminal: the answer keeps one or several of its acquisition
  folders (cortical_tiles keys a classic scan by <subject>_<acquisition>, so each kept folder gets its own crops); an
  answer NAME* also gives NAME to each later undecided subject folder holding it, unasked. A non-empty --session keeps
  every acquisition folder it matches, with no prompt and no stop. Otherwise, without a terminal, the run stops with
  exit status 2. The given lines, the defaulted subject folders and the answers are written to
  <logs>/scan_choices_<stamp>.tsv (one line per acquisition folder), which becomes dataset.scan_choices: stage 2 and
  any replay read that one file.
- In BIDS mode on a terminal, each of --session, --run and --analysis left empty while the graph-only subject folders
  hold more than one ses-, run- or ana- folder gets one prompt; the answer becomes the escaped, anchored alternation
  of the names chosen. Without a terminal BIDS mode keeps every scan, as before.
"""

import logging
import os
import re
from collections.abc import Mapping
from datetime import datetime
from typing import NamedTuple

from champollion_pipeline import replay_config
from champollion_pipeline.config import DatasetConfig, PipelineConfig
from champollion_pipeline.file_indexer.pipeline_checks import (
    T1MRI_DIR,
    FileIndexStageIndexer,
    kept_acquisitions,
    natural_key,
)
from champollion_pipeline.input_kind_choice import (
    InputChoiceError,
    LooseGraphInput,
    auto_pick,
    is_auto,
    is_terminal,
    read_answer,
)
from champollion_pipeline.pipeline_stages import _compute_morphologist_subjects_dir
from champollion_pipeline.utils.graph_item import LooseGraphError
from champollion_pipeline.utils.scan_choices import (
    ScanChoice,
    ScanChoicesFileError,
    read_scan_choices,
    write_scan_choices,
)
from champollion_pipeline.utils.subject_folders import list_morphologist_subjects

ANSWER_EVERY = "*"
ANSWER_DEFAULT_SUFFIX = "*"  # NAME*: NAME for every undecided subject folder holding it
CORTICAL_TILES_STAGE = "run_cortical_tiles"
BIDS_ENTITIES = (("session", "ses-"), ("run", "run-"), ("analysis", "ana-"))  # GRAPH_SELECTION_FIELDS order
_STAMP_FORMAT = "%Y%m%d-%H%M%S"
_ACQUISITION_CHOICE = "Acquisition folders of {subject}"  # head of the acquisition question, --auto pick record
_BIDS_CHOICE = "{prefix} folders to keep"  # head of the BIDS filter question, --auto pick record

logger = logging.getLogger(__name__)


class ScanChoiceStop(InputChoiceError):
    """A choice main.py cannot make: the run stops with exit status 2 before any stage."""

    exit_status = 2  # the usage-error status of cli (_USAGE_ERROR_STATUS)


def choose_scans(config: PipelineConfig) -> None:  # noqa: V103 - used by main.py
    """Make, in place, the scan choices of a batch run whose stages include run_cortical_tiles.

    Sets dataset.session, run or analysis (BIDS prompt answers) or dataset.scan_choices (the file of the acquisition
    answers). Raises ScanChoiceStop (exit 2), InputChoiceError (exit 1: unlisted item, end of input, answers file not
    written), LooseGraphInput (exit 2).
    """
    assert config is not None, 'scan_choice.choose_scans pre: params["config"] is not None'
    if not config.stages.get(CORTICAL_TILES_STAGE):
        return
    subjects_dir = _compute_morphologist_subjects_dir(config.dataset)
    if not subjects_dir or not os.path.isdir(subjects_dir):
        return
    if config.dataset.bids:
        _choose_bids_filters(config.dataset, subjects_dir)
        return
    _choose_acquisitions(config, subjects_dir)


class AcquisitionPlan(NamedTuple):
    """The acquisition choices of a batch run for --plan.

    open_choices: each subject folder still undecided, mapped to its acquisition folder names (natural order); with
    --auto, to a one-item list holding the acquisition folder --auto picks.
    choices: the lines choose_scans would write with no prompt answer (with --auto: with its picks); None when it would
    write no file.
    """

    open_choices: dict[str, list[str]]
    choices: dict[str, ScanChoice] | None


def plan_acquisitions(config: PipelineConfig) -> AcquisitionPlan:  # noqa: V103 - used by plan_mode
    """choose_scans' acquisition steps for --plan: no prompt, no stdin read, no write; no INFO record without --auto.

    AcquisitionPlan({}, None) when run_cortical_tiles is off, in BIDS mode, or when the stage 2 subjects folder is no
    folder. Else open_choices: each classic subject folder holding more than one acquisition folder --session keeps,
    named on no --scan-choices line and given no --acquisition-default name ({} with a non-empty --session); choices:
    the lines choose_scans would write when --acquisition-default decides a subject folder, else None. An open choice
    is listed, never asked and never a stop. Raises ScanChoiceStop as choose_scans does.

    With --auto it plans the picks choose_scans makes, in memory: each open subject folder maps to a one-item list of
    its first acquisition folder and choices holds the picks (one INFO record each); in BIDS mode the BIDS filter
    picks are set on config.dataset, as the run sets them, and the result stays AcquisitionPlan({}, None).
    """
    if not config.stages.get(CORTICAL_TILES_STAGE):
        return AcquisitionPlan({}, None)
    subjects_dir = _compute_morphologist_subjects_dir(config.dataset)
    if not subjects_dir or not os.path.isdir(subjects_dir):
        return AcquisitionPlan({}, None)
    if config.dataset.bids:
        if is_auto():
            _choose_bids_filters(config.dataset, subjects_dir)  # the run's own BIDS picks, on the in-memory config
        return AcquisitionPlan({}, None)
    open_, lines, defaulted = _find_open_acquisitions(config.dataset, subjects_dir)
    open_ = _open_after_session(config.dataset, open_)
    answers = _auto_answers(open_) if open_ and is_auto() else {}
    choices = _decided_lines(lines, defaulted, answers) if defaulted or answers else None
    picked = {subject: list(names) for subject, names in answers.items()}
    return AcquisitionPlan(picked if answers else open_, choices)


def _auto_answers(open_: Mapping[str, list[str]]) -> dict[str, tuple[str, ...]]:
    """--auto: each open subject folder -> (its first acquisition folder,), one auto_pick INFO record each."""
    return {
        subject: (auto_pick(_ACQUISITION_CHOICE.format(subject=subject), names),) for subject, names in open_.items()
    }


def _open_after_session(dataset: DatasetConfig, open_: dict[str, list[str]]) -> dict[str, list[str]]:
    """{} when --session is non-empty (no prompt, no stop: stage 2 keeps every acquisition folder it matches)."""
    return {} if dataset.session else open_


def _decided_lines(
    lines: Mapping[str, ScanChoice], defaulted: Mapping[str, str], answers: Mapping[str, tuple[str, ...]]
) -> dict[str, ScanChoice]:
    """The lines of the answers file: the given lines first, then the defaulted subject folders, then the answers."""
    return {
        **lines,
        **{subject: ScanChoice(acquisitions=(name,)) for subject, name in defaulted.items()},
        **{subject: ScanChoice(acquisitions=names) for subject, names in answers.items()},
    }


def selected_acquisitions(dataset: DatasetConfig, subjects_dir: str) -> dict[str, list[str]]:
    """Each classic subject folder of ``subjects_dir`` -> the acquisition folder names stage 2 keeps, natural order.

    Those --session keeps, narrowed to the ones its --scan-choices lines name, else to its --acquisition-default name
    when it keeps several; no prompt, no write, no INFO. Raises ScanChoiceStop as choose_scans does.
    """
    _open, lines, defaulted = _find_open_acquisitions(dataset, subjects_dir)
    selected = kept_acquisitions(
        subjects_dir, dataset.session, lines={subject: choice.acquisitions for subject, choice in lines.items()}
    )
    selected.update({subject: [name] for subject, name in defaulted.items()})
    return selected


def _choose_acquisitions(config: PipelineConfig, subjects_dir: str) -> None:
    """The acquisition choice of each classic subject folder: --scan-choices lines, then --acquisition-default, then
    a non-empty --session (every acquisition folder it matches kept, stage 2 narrows), then the first acquisition
    folder with --auto, else prompts (NAME* answers included) or a stop. Any subject folder decided here gets its
    lines in the answers file."""
    dataset = config.dataset
    open_, lines, defaulted = _find_open_acquisitions(dataset, subjects_dir)
    _log_given("Acquisition default", defaulted)
    open_ = _open_after_session(dataset, open_)
    if open_ and is_auto():
        answers = _auto_answers(open_)
    elif open_ and not is_terminal():
        raise ScanChoiceStop(_several_acquisitions_text(open_))
    else:
        answers = _ask_open(dataset, open_) if open_ else {}
    if defaulted or answers:
        write_answers(config, _decided_lines(lines, defaulted, answers))


def _log_given(label: str, given: dict[str, str]) -> None:
    """One INFO per acquisition name: '<label> <name> given to <subject folders>', in the order given."""
    by_name: dict[str, list[str]] = {}
    for subject, name in given.items():
        by_name.setdefault(name, []).append(subject)
    for name, subjects in by_name.items():
        logger.info("%s %s given to %s", label, name, ", ".join(subjects))


def _find_open_acquisitions(
    dataset: DatasetConfig, subjects_dir: str
) -> tuple[dict[str, list[str]], dict[str, ScanChoice], dict[str, str]]:
    """(open choices, --scan-choices lines, defaulted): each subject folder left with more than one acquisition folder
    --session keeps, named on no line and given no --acquisition-default name, mapped to those folders in natural order
    (kept_acquisitions order). Raises ScanChoiceStop on a --session that is no regular expression, an unreadable or a
    wrong --scan-choices file."""
    try:
        kept = kept_acquisitions(subjects_dir, dataset.session)
    except ValueError as error:
        raise ScanChoiceStop(f"--session {dataset.session!r}: {error}") from error
    if not kept:
        return {}, {}, {}
    lines = read_lines(dataset)
    _check_lines(dataset, subjects_dir, kept, lines)
    undecided = {subject: names for subject, names in kept.items() if len(names) > 1 and subject not in lines}
    defaulted = _apply_defaults(undecided, dataset.acquisition_default)
    return {s: n for s, n in undecided.items() if s not in defaulted}, lines, defaulted


def _apply_defaults(undecided: dict[str, list[str]], defaults: list[str]) -> dict[str, str]:
    """Each subject folder of ``undecided``, in order, mapped to the first name of ``defaults`` (list order) among its
    names, the acquisition folders --session keeps there; a subject folder holding none is left out, a name no subject
    folder holds is skipped."""
    result = {}
    for subject, names in undecided.items():
        name = next((default for default in defaults if default in names), None)
        if name is not None:
            result[subject] = name
    assert all(result[s] in undecided[s] for s in result), (
        'scan_choice._apply_defaults post: all(result[s] in params["undecided"][s] for s in result)'
    )
    assert all(s in undecided for s in result), (
        'scan_choice._apply_defaults post: all(s in params["undecided"] for s in result)'
    )
    return result


def read_lines(dataset: DatasetConfig) -> dict[str, ScanChoice]:
    """The --scan-choices lines (subject folder -> its ScanChoice); {} without a file. Raises ScanChoiceStop on a file
    that cannot be read as a choices table."""
    if not dataset.scan_choices:
        return {}
    try:
        return read_scan_choices(dataset.scan_choices)
    except ScanChoicesFileError as error:
        raise ScanChoiceStop(f"--scan-choices {dataset.scan_choices}: {error}") from error


def _check_lines(
    dataset: DatasetConfig, subjects_dir: str, kept: dict[str, list[str]], lines: dict[str, ScanChoice]
) -> None:
    """Stop when a line of a subject folder of the input names an acquisition folder --session does not keep there.

    A classic subject folder's empty cell stops; a subject folder holding no t1mri folder passes with an empty cell and
    stops on a filled one. A line of a subject folder the input does not hold is not read further.
    """
    held = set(list_morphologist_subjects(subjects_dir))
    bad = [
        (s, acquisition)
        for s, line in lines.items()
        if s in held
        for acquisition in line.acquisitions or ("",)
        if acquisition not in kept.get(s, []) and (s in kept or acquisition)
    ]
    if not bad:
        return
    keeps = f"that --session {dataset.session!r} keeps " if dataset.session else ""
    clauses = "; ".join(
        f"{subject} -> {acquisition} is no acquisition folder {keeps}in {subject} "
        f"({', '.join(kept.get(subject, [])) or 'none'})"
        for subject, acquisition in bad
    )
    raise ScanChoiceStop(
        f"--scan-choices {dataset.scan_choices}: {clauses}. Name, per subject folder, acquisition folders among its "
        "listed ones."
    )


def _several_acquisitions_text(undecided: dict[str, list[str]]) -> str:
    """The ERROR text of the headless stop: each subject folder, its acquisitions, --session and --scan-choices."""
    listed = "; ".join(f"{subject} ({', '.join(names)})" for subject, names in undecided.items())
    return (
        f"{len(undecided)} subject folder(s) hold more than one {T1MRI_DIR} acquisition folder: {listed}. "
        "Choose the acquisition folders of each subject folder with --session (every acquisition folder it matches "
        "is kept; a value equal to an acquisition folder name selects it alone), with --scan-choices <file.tsv> "
        "(columns participant_id and acquisition, one line per acquisition folder), or run on a terminal to be asked."
    )


def _ask_open(dataset: DatasetConfig, open_: dict[str, list[str]]) -> dict[str, tuple[str, ...]]:
    """Ask each open subject folder in order; a NAME* answer gives NAME to each later open one holding it, unasked."""
    result: dict[str, tuple[str, ...]] = {}
    for subject, names in open_.items():
        if subject in result:
            continue
        selected, cascades = _ask_acquisition(dataset, subject, names)
        result[subject] = selected
        if cascades:
            name = selected[0]
            given = {s: (name,) for s, held in open_.items() if s not in result and name in held}
            result.update(given)
            _log_given("Acquisition folder", {s: name for s in (subject, *given)})
    return result


def _ask_acquisition(dataset: DatasetConfig, subject: str, names: list[str]) -> tuple[tuple[str, ...], bool]:
    """(names, cascades): the acquisition folders of ``subject`` read at one prompt (one or several listed names, or *
    for every one), and whether the answer was NAME* (then NAME alone, for every undecided subject folder holding
    it)."""
    keeps = " that --session keeps" if dataset.session else ""
    header = f"{subject} holds {len(names)} {T1MRI_DIR} acquisition folders{keeps}:"
    answer = read_answer(
        [header, *(f"  {name}" for name in names)],
        f"{_ACQUISITION_CHOICE.format(subject=subject)} (names as listed, separated by commas, {ANSWER_EVERY} for "
        "every one, or "
        f"NAME{ANSWER_DEFAULT_SUFFIX} to give NAME to every undecided subject folder holding it, for example "
        f"{names[0]}{ANSWER_DEFAULT_SUFFIX}): ",
        f"No acquisition folder was read for {subject}.",
    )
    stripped = answer.strip()
    if stripped.endswith(ANSWER_DEFAULT_SUFFIX) and stripped[: -len(ANSWER_DEFAULT_SUFFIX)] in names:
        return (stripped[: -len(ANSWER_DEFAULT_SUFFIX)],), True
    return tuple(selected_names(answer, names)), False


def selected_names(answer: str, names: list[str]) -> list[str]:
    """The listed names a comma-separated answer selects, in listed order, each once; * alone selects every one.

    Items are read without the spaces around them. Raises InputChoiceError (exit 1) on the first item that is none of
    names (an empty item, or * beside names, included).
    """
    items = [item.strip() for item in answer.split(",")]
    if items == [ANSWER_EVERY]:
        result = list(names)
    else:
        unlisted = next((item for item in items if item not in names), None)
        if unlisted is not None:
            raise InputChoiceError(f"{unlisted!r} is not one of {', '.join(names)}; main.py stops.")
        result = [name for name in names if name in items]
    assert len(result) >= 1, "scan_choice.selected_names post: len(result) >= 1"
    assert all(x in names for x in result), 'scan_choice.selected_names post: all(x in params["names"] for x in result)'
    return result


def write_answers(config: PipelineConfig, choices: Mapping[str, ScanChoice]) -> None:
    """Write the choices to <logs>/scan_choices_<stamp>.tsv and set dataset.scan_choices to that file.

    Raises InputChoiceError (exit 1) when the file cannot be written.
    """
    folder = replay_config.logs_folder(config)
    path = folder / f"scan_choices_{datetime.now().strftime(_STAMP_FORMAT)}.tsv"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        write_scan_choices(str(path), choices)
    except OSError as error:
        raise InputChoiceError(f"Scan choices not written to {path}: {error}; main.py stops.") from error
    config.dataset.scan_choices = str(path)
    logger.info("Scan choices written to %s", path)


def _choose_bids_filters(dataset: DatasetConfig, subjects_dir: str) -> None:
    """On a terminal, one prompt per empty --session, --run or --analysis with several folders to choose among; with
    --auto, the first of those folders in natural order (regex-escaped, followed by $), no prompt."""
    if not is_auto() and not is_terminal():
        return
    pending = [(field, prefix) for field, prefix in BIDS_ENTITIES if getattr(dataset, field) == ""]
    if not pending:
        return
    try:
        items = FileIndexStageIndexer("").select_graphs(subjects_dir)
    except LooseGraphError as error:
        raise LooseGraphInput(str(error)) from error
    graph_only = [
        item
        for item in items
        if not os.path.isdir(os.path.join(subjects_dir, str(item.attributes["subject"]), T1MRI_DIR))
    ]
    for field, prefix in pending:
        names = sorted({item.attributes[field] for item in graph_only} - {None}, key=natural_key)
        if len(names) <= 1:  # nothing to choose
            continue
        if is_auto():
            setattr(dataset, field, re.escape(auto_pick(_BIDS_CHOICE.format(prefix=prefix), names)) + "$")
            continue
        answer = read_answer(
            [f"Subject folders without a {T1MRI_DIR} folder hold {len(names)} {prefix} folders:"]
            + [f"  {name}" for name in names],
            f"{_BIDS_CHOICE.format(prefix=prefix)} (names as listed, separated by commas, or * for every one): ",
            f"No {field} was read for {subjects_dir}.",
        )
        setattr(dataset, field, "|".join(re.escape(name) + "$" for name in selected_names(answer, names)))
