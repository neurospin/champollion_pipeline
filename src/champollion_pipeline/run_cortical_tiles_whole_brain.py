"""
Stage 2 whole-brain volume: fusion of the L and R skeletons, labelling pre-check (labelling_qc.tsv) and
ventricle removal. Fusion comes first, since remove_ventricle(F) reads the tree add_left_and_right_volumes
wrote; src_dir is the crop subprocess's skeletons/<vox>/{L,R}, never input_abs (the Morphologist graphs
directory, read-only); morpho_dir stays input_abs, where remove_ventricle locates the labelled graphs.
The cortical_tiles steps come in as callables from run_cortical_tiles, no longer a re-export.
"""

import argparse
import logging
import os
import re
import tempfile
from collections.abc import Callable
from os.path import abspath, isdir, join

from champollion_pipeline.file_indexer.scan_id import scan_key
from champollion_pipeline.generate_labelling_qc import (
    REASON_NO_SESSION_DIR,
    discover_graph_folder,
    fetch_subject_row,
)
from champollion_pipeline.run_cortical_tiles_inputs import (
    CROP_STATUS_PARTIAL,
    GRAPH_SIDES,
    find_subject_folder,
    resolve_bids_graph_paths,
    resolve_graph_paths,
)
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER, LABELLING_SESSION_CANDIDATES
from champollion_pipeline.utils.qc_report import write_qc_tsv
from champollion_pipeline.utils.subject_folders import is_non_subject

# The stage 2 logger the Requirements name (REQ-CTFAIL-BDRABCZUK-547E62BB41B1, -C6A79DB942F0, -F8AFF7D8C015,
# -F8EA34944489, REQ-LOGGING-BDRABCZUK-12F726C73E22, REQ-WHOLEBRAIN-BDRABCZUK-0918A9D01062), not __name__.
logger = logging.getLogger("champollion_pipeline.run_cortical_tiles")

WHOLE_BRAIN_SRC_FILENAME = "resampled_skeleton"
WHOLE_BRAIN_OUT_FILENAME = "skeleton_generated_without_ventricle_"  # upstream default, now passed explicitly
# Whole-brain exclusion reasons; tuple order is the clause order in the warning.
EXCLUDED_NO_GRAPH_FOLDER = "no_graph_folder"  # non-BIDS: --path_to_graph matches no folder
EXCLUDED_SEVERAL_GRAPH_FOLDERS = "several_graph_folders"  # non-BIDS: it matches two or more folders
EXCLUDED_NO_LABELLED_GRAPH = "no_labelled_graph"  # graph folder found, no candidate session dir in it
EXCLUSION_REASONS = (EXCLUDED_NO_GRAPH_FOLDER, EXCLUDED_SEVERAL_GRAPH_FOLDERS, EXCLUDED_NO_LABELLED_GRAPH)
LABELLING_QC_FILENAME = "labelling_qc.tsv"
LABELLING_QC_EXTRA_COLUMNS = ("labelled_L", "labelled_R")  # with write_qc_tsv: generate_labelling_qc.QC_COLUMNS


def list_side_volumes(volumes_dir: str, filename: str, side: str = "F") -> dict[str, str]:
    """Map each subject with a volume in <volumes_dir>/<side>/ to its absolute path.

    The subject id is what follows ``<side><filename>`` in the file name, with one
    leading ``_`` stripped (cortical_tiles' own subject-id rule). A missing folder gives {}.
    """
    side_dir = join(volumes_dir, side)
    if not isdir(side_dir):
        return {}
    pattern = re.compile(rf"^{re.escape(side + filename)}(.*)\.nii\.gz$")
    volumes = {}
    for name in sorted(os.listdir(side_dir)):
        match = pattern.match(name)
        if match:
            subject = match.group(1)
            volumes[subject[1:] if subject.startswith("_") else subject] = abspath(join(side_dir, name))
    return volumes


def find_scan_subject_folder(morpho_dir: str, volume_id: str, bids: bool) -> str:
    """The subject folder of a fused volume id: BIDS the text before the first _, else find_subject_folder's.

    Outside BIDS mode the candidates are the id and each of its underscore prefixes (longest first) that is a
    subject folder of ``morpho_dir`` (isdir only, no listing of the input); the id itself when none is.
    """
    if bids:
        result = volume_id.partition("_")[0]
    else:
        candidates = [volume_id, *(volume_id[:i] for i in range(len(volume_id) - 1, 0, -1) if volume_id[i] == "_")]
        folders = [c for c in candidates if isdir(join(morpho_dir, c)) and not is_non_subject(join(morpho_dir, c))]
        result = find_subject_folder(volume_id, folders) or volume_id
    assert result == volume_id or volume_id[: len(result) + 1] == result + "_", (
        "stage2_whole_brain_scans.find_scan_subject_folder post: result == volume_id or volume_id[:len(result) + 1] "
        '== result + "_"'
    )
    return result


def make_scan_path_filter(volume_id: str, folder: str, bids: bool) -> Callable[[str], bool]:
    """Predicate keeping the graph paths of one scan: those whose scan key is the fused volume id.

    The predicate takes a graph path, POSIX, relative to the subject folder ``folder`` (the file path graph
    discovery returns) and keeps it when its scan key is ``volume_id``, so each scan reads its own graphs; in both
    modes (outside BIDS mode a subject folder whose graphs lie in default_acquisition keeps them all).
    """

    def is_scan_path(rel: str) -> bool:
        return scan_key(folder, rel, bids) == volume_id

    return is_scan_path


def resolve_scan_graph_paths(morpho_dir: str, path_to_graph: str, volume_id: str, bids: bool) -> list[str]:
    """Folders path_to_graph matches below the subject folder of a fused volume id that give that id.

    BIDS mode: resolve_bids_graph_paths. Outside BIDS mode, the folders of the subject folder of the id whose scan
    key (each folder path read with a trailing separator) is the id, sorted.
    """
    if bids:
        return resolve_bids_graph_paths(morpho_dir, path_to_graph, volume_id)
    folder = find_scan_subject_folder(morpho_dir, volume_id, False)
    rels = resolve_graph_paths(morpho_dir, path_to_graph, folder)
    return [rel for rel in rels if scan_key(folder, join(rel, ""), False) == volume_id]


def call_whole_brain_step(name: str, step: Callable[..., None], **kwargs: object) -> bool:
    """Call ``step``; a raise gives one ERROR record with its traceback and False, a return True."""
    try:
        step(**kwargs)
    except Exception:
        logger.exception(f"whole-brain {name} raised")
        return False
    return True


def labelled_session_dir(morpho_dir: str, path_to_graph: str, subject: str, session: str, bids: bool) -> str:
    """Directory holding a subject's labelled graphs for one session.

    ``path_to_graph`` is a resolved graph path (no ``*``); the folder is the subject folder of the
    fused id (find_scan_subject_folder), as in cortical_tiles' get_labelled_graph.
    """
    return join(morpho_dir, find_scan_subject_folder(morpho_dir, subject, bids), path_to_graph, session)


def resolve_labelling_session(
    morpho_dir: str, path_to_graph: str, subject: str, candidates: tuple[str, ...], bids: bool
) -> str | None:
    """First candidate session whose labelled-graph directory exists for the subject, else None."""
    for session in candidates:
        if isdir(labelled_session_dir(morpho_dir, path_to_graph, subject, session, bids)):
            return session
    return None


def fetch_labelling_qc_row(
    morpho_dir: str, path_to_graph: str | None, subject: str, candidates: tuple[str, ...], bids: bool
) -> dict[str, str]:
    """labelling_qc.tsv row of a fused subject, at the graphs whole-brain ventricle removal reads.

    ``*`` must match exactly one folder of the subject folder of the id whose scan key is the fused id
    (resolve_scan_graph_paths). None or several gives qc 0 no_session_dir. Without path_to_graph the graph folder
    is the one graph discovery finds below the subject folder, among the graphs of the fused id's own scan
    (make_scan_path_filter).
    """
    folder = find_scan_subject_folder(morpho_dir, subject, bids)
    if path_to_graph is None:
        path_filter = make_scan_path_filter(subject, folder, bids)
        row = fetch_subject_row(morpho_dir, folder, None, candidates, False, path_filter=path_filter)
        result = {**row, "participant_id": subject}
    else:
        graph_paths = resolve_scan_graph_paths(morpho_dir, path_to_graph, subject, bids)
        if len(graph_paths) == 1:
            row = fetch_subject_row(morpho_dir, folder, graph_paths[0], candidates, False)
            result = {**row, "participant_id": subject}
        else:
            result = {
                "participant_id": subject,
                "qc": "0",
                "labelled_L": "False",
                "labelled_R": "False",
                "reason": REASON_NO_SESSION_DIR,
            }
    assert result["participant_id"] == subject, (
        'stage2_whole_brain_scans.fetch_labelling_qc_row post: result["participant_id"] == subject'
    )
    assert result["qc"] in ["0", "1"], (
        'stage2_whole_brain_scans.fetch_labelling_qc_row post: result["qc"] in ["0", "1"]'
    )
    return result


def exclusion_warning(excluded: dict[str, list[str]], path_to_graph: str | None, candidates: tuple[str, ...]) -> str:
    """One-line warning naming the subjects left out of whole-brain removal, by reason."""
    where = "graph discovery finds" if path_to_graph is None else f"--path_to_graph {path_to_graph!r} matches"
    finder = "graph discovery" if path_to_graph is None else "--path_to_graph"
    clause_for = {
        EXCLUDED_NO_GRAPH_FOLDER: f"{where} no folder for {{ids}}",
        EXCLUDED_SEVERAL_GRAPH_FOLDERS: (f"{where} several folders for {{ids}} (ambiguous, not guessed)"),
        EXCLUDED_NO_LABELLED_GRAPH: (
            f"no labelled graph under {' or '.join(candidates)} for {{ids}} (run Morphologist with sulcal recognition)"
        ),
    }
    clauses = [
        clause_for[reason].format(ids=", ".join(sorted(excluded[reason])))
        for reason in EXCLUSION_REASONS
        if excluded.get(reason)
    ]
    n = sum(len(ids) for ids in excluded.values())
    return (
        f"{n} subject(s) excluded from whole-brain ventricle removal, which "
        f"requires sulcal recognition (one labelled graph per subject, found through {finder}): "
        f"{'; '.join(clauses)}."
    )


def write_labelling_qc(
    args: argparse.Namespace, subjects: list[str], input_abs: str, output_abs: str, candidates: tuple[str, ...]
) -> tuple[str, list[str], bool]:
    """Write labelling_qc.tsv, one ERROR per failing subject; return its path, the subjects with qc 1 and
    whether no subject has a labelling session folder (every row no_session_dir: no ERROR is logged then,
    the caller warns once)."""
    rows = [
        fetch_labelling_qc_row(input_abs, args.path_to_graph, subject, candidates, args.bids)
        for subject in sorted(subjects)
    ]
    qc_path = join(output_abs, DERIVATIVES_FOLDER, LABELLING_QC_FILENAME)
    write_qc_tsv(qc_path, rows, extra_columns=LABELLING_QC_EXTRA_COLUMNS)
    has_no_labels = all(row["reason"] == REASON_NO_SESSION_DIR for row in rows)
    for row in rows:
        if row["qc"] == "0" and not has_no_labels:
            logger.error(f"labelling QC excluded {row['participant_id']}: {row['reason']}")
    return qc_path, [row["participant_id"] for row in rows if row["qc"] == "1"], has_no_labels


def _discover_graph_paths(input_abs: str, subject: str, bids: bool) -> list[str]:
    """The graph folder graph discovery finds below the subject folder of ``subject``, relative to it ([] when none).

    Only the graphs of the scan ``subject`` names count (make_scan_path_filter), in both modes.
    """
    folder = find_scan_subject_folder(input_abs, subject, bids)
    path_filter = make_scan_path_filter(subject, folder, bids)
    graph_dir = discover_graph_folder(join(input_abs, folder), path_filter=path_filter)[0]
    return [os.path.relpath(graph_dir, join(input_abs, folder))] if graph_dir else []


def group_whole_brain_subjects(
    args: argparse.Namespace, subjects: list[str], input_abs: str, candidates: tuple[str, ...]
) -> tuple[dict[tuple[str, str], list[str]], dict[str, list[str]]]:
    """Group subjects by (labelling session, resolved graph path); sort the rest by exclusion reason."""
    groups: dict[tuple[str, str], list[str]] = {}
    excluded: dict[str, list[str]] = {}
    for subject in subjects:
        if args.path_to_graph is None:
            graph_paths = _discover_graph_paths(input_abs, subject, args.bids)
        else:
            graph_paths = resolve_scan_graph_paths(input_abs, args.path_to_graph, subject, args.bids)
        if not graph_paths:
            excluded.setdefault(EXCLUDED_NO_GRAPH_FOLDER, []).append(subject)
            continue
        if len(graph_paths) > 1:
            excluded.setdefault(EXCLUDED_SEVERAL_GRAPH_FOLDERS, []).append(subject)
            continue
        session = resolve_labelling_session(input_abs, graph_paths[0], subject, candidates, args.bids)
        if session is None:
            excluded.setdefault(EXCLUDED_NO_LABELLED_GRAPH, []).append(subject)
        else:
            groups.setdefault((session, graph_paths[0] if args.path_to_graph is not None else ""), []).append(subject)
    return groups, excluded


def fuse_whole_brain(skeleton_src_dir: str, fuse: Callable[..., None]) -> bool:
    """Fuse the L and R skeletons; False when the call raises or a subject with both sides has no fused volume."""
    is_done = call_whole_brain_step(
        "fusion",
        fuse,
        src_dir=skeleton_src_dir,
        parallel=True,
        # Its own -1 default breaks on the string-only revalidation in
        # get_number_subjects in the cortical_tiles brainvisa subjects utils,
        # so pass "all" explicitly to route around that upstream quirk,
        # which lives under external/ and is not ours to fix.
        number_subjects="all",
    )
    left, right = (list_side_volumes(skeleton_src_dir, WHOLE_BRAIN_SRC_FILENAME, side) for side in GRAPH_SIDES)
    fused = list_side_volumes(skeleton_src_dir, WHOLE_BRAIN_SRC_FILENAME)
    lost = sorted((left.keys() & right.keys()) - fused.keys())
    for subject in lost:
        logger.error(f"whole-brain fusion left no volume for {subject}")
    return is_done and not lost


def compute_fusion_failure_status(output_abs: str) -> int:
    """Status of a whole-brain failure: CROP_STATUS_PARTIAL when whole_brain/F holds a volume, else 1."""
    whole_brain_dir = join(output_abs, DERIVATIVES_FOLDER, "whole_brain")
    return CROP_STATUS_PARTIAL if list_side_volumes(whole_brain_dir, WHOLE_BRAIN_OUT_FILENAME) else 1


def remove_ventricle_whole_brain(
    args: argparse.Namespace, skeleton_src_dir: str, input_abs: str, output_abs: str, remove: Callable[..., None]
) -> bool:
    """Strip the ventricle from each fused volume, grouping subjects by labelling session.

    remove_ventricle takes one labelling session per call and enumerates
    subjects from <src_dir>/F/, so when subjects resolve to different
    sessions (or some have none) each group gets a staged F/ of symlinks.
    Without --bids, a ``*`` in path_to_graph is resolved per subject, so
    groups are keyed by (session, graph path). Subjects that cannot be
    resolved are left out with one warning. labelling_qc.tsv is written first;
    with no qc 1 row, one warning names it and no volume is processed.
    False when a call raises (later groups still run) or a qc 1 subject has
    no whole_brain/F volume.
    """
    candidates = (args.labelling_session,) if args.labelling_session_explicit else LABELLING_SESSION_CANDIDATES

    fused = list_side_volumes(skeleton_src_dir, WHOLE_BRAIN_SRC_FILENAME)
    if not fused:
        logger.warning(f"No fused volume under {skeleton_src_dir}/F; whole-brain ventricle removal skipped.")
        return True

    qc_path, passed, has_no_labels = write_labelling_qc(args, list(fused), input_abs, output_abs, candidates)
    groups, excluded = group_whole_brain_subjects(args, list(fused), input_abs, candidates)
    exclusions = exclusion_warning(excluded, args.path_to_graph, candidates) if excluded else ""
    if has_no_labels:
        no_labels = (
            f"Whole-brain volume left out: the Morphologist graphs carry no sulcal labels (no labelling session "
            f"folder for any subject), see {qc_path}. Run stage 1 with --enable-sulcal-recognition to produce it."
        )
        logger.warning(f"{no_labels} {exclusions}".rstrip())
        return True
    if not passed:
        left_out = f"Whole-brain volume left out: no subject passed the labelling pre-check, see {qc_path}."
        logger.warning(f"{left_out} {exclusions}".rstrip())
        return True
    if exclusions:
        logger.warning(exclusions)

    whole_brain_dir = join(output_abs, DERIVATIVES_FOLDER, "whole_brain")

    def call(src_dir: str, session: str, graph_path: str) -> bool:
        return call_whole_brain_step(
            "ventricle removal",
            remove,
            side="F",
            src_dir=src_dir,
            morpho_dir=input_abs,
            path_to_graph=graph_path or None,  # "": graph discovery, no graph folder path
            # add_left_and_right_volumes' default output_filename
            # ("resampled_skeleton") does not match remove_ventricle's
            # default src_filename ("skeleton_generated_") -- pass it
            # explicitly so remove_ventricle reads what was just fused.
            src_filename=WHOLE_BRAIN_SRC_FILENAME,
            output_filename=WHOLE_BRAIN_OUT_FILENAME,
            parallel=True,
            output_dir=whole_brain_dir,
            transform_dir=join(output_abs, DERIVATIVES_FOLDER, "transforms"),
            labelling_session=session,
            bids=args.bids,
        )

    is_done = True
    if len(groups) == 1 and not excluded:
        is_done = call(skeleton_src_dir, *next(iter(groups)))
    else:
        for session, graph_path in sorted(groups, key=lambda key: (candidates.index(key[0]), key[1])):
            with tempfile.TemporaryDirectory(prefix="whole_brain_") as staged:
                os.makedirs(join(staged, "F"))
                for subject in groups[(session, graph_path)]:
                    os.symlink(fused[subject], join(staged, "F", os.path.basename(fused[subject])))
                is_done = call(staged, session, graph_path) and is_done

    lost = sorted(set(passed) - list_side_volumes(whole_brain_dir, WHOLE_BRAIN_OUT_FILENAME).keys())
    for subject in lost:
        logger.error(f"whole-brain ventricle removal left no volume for {subject}")
    return is_done and not lost
