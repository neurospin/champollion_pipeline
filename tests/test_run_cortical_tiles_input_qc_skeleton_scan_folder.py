#!/usr/bin/env python3
"""Stage 2 input QC counts the skeleton of a scan only inside that scan's folder (TASK-SCANKEY-BDRABCZUK-82590C0656E7).

User decision 2026-12-07 (option "Align QC to scan folder"), Defect DEF-SCANKEY-BDRABCZUK-D7D443694A8E. The scan folder
of a classic-layout scan is <subject>/t1mri/<acquisition>, the folder the stage 2 pre-check of main.py already reads
(REQ-ARGDISC-BDRABCZUK-06D3F06357C0). A classic scan keyed by the subject alone (default_acquisition) gives the input
QC row whose id equals its subject folder: that row must not read the skeletons of a sibling acquisition folder, nor a
skeleton lying below the subject folder outside t1mri/default_acquisition. Trees are names-only with made-up subject
ids; aims.read is stubbed. The Requirement ids are listed by the red report of the Task. The test that compares the
input QC with the pre-check of main.py lives in tests/test_pipeline_checks_skeleton_scan_folder.py (Orchestration).
"""

from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

from champollion_pipeline import run_cortical_tiles_inputs as inputs
from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer
from champollion_pipeline.run_cortical_tiles_graphs import list_subject_graphs
from tests.classic_acquisition_fixtures import DISCOVERY_GRAPH_FOLDER, SEGMENTATION, _add_scan, _touch
from tests.morphologist_layout_fixtures import CLASSIC_SUBJECTS, build_classic_tree
from tests.stage2_skeletons import (  # noqa: F401 - the fixture overrides the conftest stub in this file
    _stub_stage2_skeletons,
    skeleton_volume,
)
from tests.test_run_cortical_tiles_classic_scan_qc import _crop_key

pytestmark = pytest.mark.unit  # noqa: V107

CLASSIC_SK_FOLDER = "t1mri/default_acquisition/default_analysis/segmentation"
OUTSIDE_SK_FOLDER = "ses-1/run-0/ana-0/segmentation"  # below the subject folder, outside t1mri/default_acquisition
CLI_SK_STEM = "{subject}_ses-1_run-0_hemi-{side}_skeleton.nii.gz"
DEFAULT_SK_FOLDERS = "t1mri/*/default_analysis/segmentation"  # DatasetConfig default of path_sk_with_hull
SUBJECT = "aa01"
DEFAULT_ACQUISITION = "default_acquisition"
SIBLING_ACQUISITION = "3TV0"
CLASSIC_SUBJECT = CLASSIC_SUBJECTS[0]
BOTH_MISSING = "missing_skeleton_L;missing_skeleton_R"
BOTH_UNUSABLE = "unusable_skeleton_L;unusable_skeleton_R"


def _run_qc(
    root: Path, path_sk_with_hull: str, is_empty: Callable[[str], bool] = lambda _path: False
) -> dict[str, tuple[int, str]]:
    """Input QC rows of ``root`` as {participant_id: (qc, reason)}, graphs found by graph discovery.

    A skeleton whose path ``is_empty`` accepts holds no non-zero voxel; any other holds one.
    """

    def read(path: str, *_args, **_kwargs):
        return skeleton_volume(0) if is_empty(path) else skeleton_volume()

    listing = list_subject_graphs(str(root), None, FileIndexStageIndexer("").discover_graphs)
    with patch.object(inputs.aims, "read", side_effect=read):
        rows = inputs.fetch_input_qc_rows(str(root), None, None, False, False, path_sk_with_hull, listing)
    return {row["participant_id"]: (row["qc"], row["reason"]) for row in rows}


def _classic_tree_with_outside_skeleton(root: Path, side: str) -> Path:
    """Classic tree whose CLASSIC_SUBJECT keeps only the classic skeleton of the other hemisphere and gains a cli-named
    ``side`` skeleton below its subject folder, outside its scan folder t1mri/default_acquisition."""
    tree = build_classic_tree(root)
    (tree / CLASSIC_SUBJECT / CLASSIC_SK_FOLDER / f"{side}skeleton_{CLASSIC_SUBJECT}.nii.gz").unlink()
    _touch(tree / CLASSIC_SUBJECT / OUTSIDE_SK_FOLDER / CLI_SK_STEM.format(subject=CLASSIC_SUBJECT, side=side))
    return tree


def _add_sibling_scans(root: Path, *, naming: str = "classic", default_skeletons: str = "") -> tuple[str, str]:
    """Lay SUBJECT's scans t1mri/default_acquisition (skeletons of ``default_skeletons``) and t1mri/3TV0 (both
    skeletons, in the ``naming`` classic or cli); return their row ids (default_acquisition first)."""
    _add_scan(root, SUBJECT, DEFAULT_ACQUISITION, skeletons=default_skeletons)
    _add_scan(root, SUBJECT, SIBLING_ACQUISITION, skeletons="LR" if naming == "classic" else "")
    if naming == "cli":
        for side in "LR":
            folder = root / SUBJECT / "t1mri" / SIBLING_ACQUISITION / SEGMENTATION
            _touch(folder / CLI_SK_STEM.format(subject=SUBJECT, side=side))
    return (
        _crop_key(root, SUBJECT, DEFAULT_ACQUISITION, DISCOVERY_GRAPH_FOLDER),
        _crop_key(root, SUBJECT, SIBLING_ACQUISITION, DISCOVERY_GRAPH_FOLDER),
    )


# ====== missing: a skeleton outside the scan folder never stands in for the scan's own ======


@pytest.mark.parametrize("side", "LR")
def test_cli_skeleton_outside_the_scan_folder_is_missing(tmp_path, side):
    """A cli-named skeleton below the subject folder but outside t1mri/default_acquisition leaves the scan's hemisphere
    skeleton missing, as the pre-check does."""
    tree = _classic_tree_with_outside_skeleton(tmp_path, side)

    rows = _run_qc(tree, CLASSIC_SK_FOLDER)

    assert rows[CLASSIC_SUBJECT] == (0, f"missing_skeleton_{side}")
    assert rows[CLASSIC_SUBJECTS[1]] == (1, "")


@pytest.mark.parametrize("naming", ["classic", "cli"])
def test_skeleton_of_a_sibling_acquisition_is_missing(tmp_path, naming):
    """The default_acquisition scan, keyed by the subject alone, holds no skeleton: the skeletons of the sibling
    acquisition folder 3TV0 count for the 3TV0 scan only."""
    default_row, sibling_row = _add_sibling_scans(tmp_path, naming=naming)

    rows = _run_qc(tmp_path, DEFAULT_SK_FOLDERS)

    assert default_row == SUBJECT
    assert rows == {default_row: (0, BOTH_MISSING), sibling_row: (1, "")}


# ====== unusable: judged on the skeletons inside the scan folder only ======


def test_empty_skeletons_in_the_scan_folder_are_unusable_beside_a_usable_sibling(tmp_path):
    """The default_acquisition scan holds both skeletons with no non-zero voxel; the usable skeletons of the sibling
    acquisition folder 3TV0 do not make them usable."""
    default_row, sibling_row = _add_sibling_scans(tmp_path, default_skeletons="LR")
    default_folder = str(tmp_path / SUBJECT / "t1mri" / DEFAULT_ACQUISITION)

    rows = _run_qc(tmp_path, DEFAULT_SK_FOLDERS, is_empty=lambda path: path.startswith(default_folder))

    assert rows == {default_row: (0, BOTH_UNUSABLE), sibling_row: (1, "")}


# ====== BIDS mode: the same scan-folder rule (design of TASK-SCANKEY-BDRABCZUK-82590C0656E7) ======

BIDS_SUBJECT = "sub-01"
BIDS_SIBLING_ACQUISITION = "ses-2"  # entity-named: under --bids a folder without an entity keys the subject alone
BIDS_CLI_SK_STEM = "{subject}_{acquisition}_hemi-{side}_skeleton.nii.gz"  # its entities: the scan's own, nothing more


def _run_bids_qc(
    root: Path, path_sk_with_hull: str, is_empty: Callable[[str], bool] = lambda _path: False
) -> dict[str, tuple[int, str]]:
    """Input QC rows of ``root`` in BIDS mode as {participant_id: (qc, reason)}, graphs found by BIDS graph discovery.

    A skeleton whose path ``is_empty`` accepts holds no non-zero voxel; any other holds one.
    """

    def read(path: str, *_args, **_kwargs):
        return skeleton_volume(0) if is_empty(path) else skeleton_volume()

    listing = list_subject_graphs(str(root), None, FileIndexStageIndexer("").discover_graphs, bids=True)
    with patch.object(inputs.aims, "read", side_effect=read):
        rows = inputs.fetch_input_qc_rows(str(root), None, None, False, False, path_sk_with_hull, listing, is_bids=True)
    return {row["participant_id"]: (row["qc"], row["reason"]) for row in rows}


def _add_bids_sibling_scans(root: Path, *, naming: str = "classic", default_skeletons: str = "") -> tuple[str, str]:
    """Lay BIDS_SUBJECT's scans t1mri/default_acquisition (skeletons of ``default_skeletons``) and t1mri/ses-2 (both
    skeletons, in the ``naming`` classic or cli); return their BIDS row ids (default_acquisition first)."""
    _add_scan(root, BIDS_SUBJECT, DEFAULT_ACQUISITION, skeletons=default_skeletons)
    _add_scan(root, BIDS_SUBJECT, BIDS_SIBLING_ACQUISITION, skeletons="LR" if naming == "classic" else "")
    if naming == "cli":
        for side in "LR":
            folder = root / BIDS_SUBJECT / "t1mri" / BIDS_SIBLING_ACQUISITION / SEGMENTATION
            name = BIDS_CLI_SK_STEM.format(subject=BIDS_SUBJECT, acquisition=BIDS_SIBLING_ACQUISITION, side=side)
            _touch(folder / name)
    return BIDS_SUBJECT, f"{BIDS_SUBJECT}_{BIDS_SIBLING_ACQUISITION}"


@pytest.mark.parametrize("naming", ["classic", "cli"])
def test_bids_skeleton_of_a_sibling_acquisition_is_missing(tmp_path, naming):
    """REQ-SCANKEY-BDRABCZUK-597646E0D6EB in BIDS mode: the default_acquisition scan, keyed by the subject alone, holds
    no skeleton; the skeletons of the sibling acquisition folder ses-2 count for the ses-2 scan only."""
    default_row, sibling_row = _add_bids_sibling_scans(tmp_path, naming=naming)

    rows = _run_bids_qc(tmp_path, DEFAULT_SK_FOLDERS)

    assert rows == {default_row: (0, BOTH_MISSING), sibling_row: (1, "")}


@pytest.mark.parametrize("side", "LR")
def test_bids_cli_skeleton_outside_the_scan_folder_is_missing(tmp_path, side):
    """REQ-ARGDISC-BDRABCZUK-6F26BB8DEAC0, REQ-SCANKEY-BDRABCZUK-597646E0D6EB in BIDS mode: a cli-named skeleton below
    the subject folder but outside t1mri/default_acquisition leaves the scan's hemisphere skeleton missing."""
    other = "R" if side == "L" else "L"
    _add_scan(tmp_path, BIDS_SUBJECT, DEFAULT_ACQUISITION, skeletons=other)
    _touch(tmp_path / BIDS_SUBJECT / OUTSIDE_SK_FOLDER / CLI_SK_STEM.format(subject=BIDS_SUBJECT, side=side))

    rows = _run_bids_qc(tmp_path, DEFAULT_SK_FOLDERS)

    assert rows == {BIDS_SUBJECT: (0, f"missing_skeleton_{side}")}


def test_bids_empty_skeletons_in_the_scan_folder_are_unusable_beside_a_usable_sibling(tmp_path):
    """REQ-SCANKEY-BDRABCZUK-E6C6E86084E8 in BIDS mode: the default_acquisition scan holds both skeletons with no
    non-zero voxel; the usable skeletons of the sibling acquisition folder ses-2 do not make them usable."""
    default_row, sibling_row = _add_bids_sibling_scans(tmp_path, default_skeletons="LR")
    default_folder = str(tmp_path / BIDS_SUBJECT / "t1mri" / DEFAULT_ACQUISITION)

    rows = _run_bids_qc(tmp_path, DEFAULT_SK_FOLDERS, is_empty=lambda path: path.startswith(default_folder))

    assert rows == {default_row: (0, BOTH_UNUSABLE), sibling_row: (1, "")}
