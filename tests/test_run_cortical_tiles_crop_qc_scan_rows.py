"""Stage 2 crop_qc.tsv holds one row per scan in BIDS mode (TASK-ARGDISC-BDRABCZUK-2360E6CCB5C3).

User answers of 2026-12-02: participant_id equals the cortical_tiles scan key exactly; qc 0 removes that scan; a scan
with no row follows its subject QC; a scan's own row decides, both ways; a folder whose every scan failed is not valid.
cortical_tiles dev 43fb230 (TASK-ARGDISC-BDRABCZUK-D508CE713221) filters per scan key, so the crop_qc.tsv stage 2 hands
to it carries scan rows, no longer subject folder rows.

- REQ-ARGDISC-BDRABCZUK-890D30E22C3C: one crop_qc.tsv row per scan, the cortical_tiles scan key as participant_id.
- REQ-ARGDISC-BDRABCZUK-1A77264EAB51: a crop_qc.tsv row takes the qc of the input_qc.tsv row of the same id.
- REQ-ARGDISC-BDRABCZUK-D0EB51DD87E3: a failed scan beside a passing sibling is not cropped.

User answer of 2026-12-02 16:45 (design question 1, option a): in BIDS mode a scan whose input_qc.tsv row has qc 0
for missing_graph_L or missing_graph_R is dropped on both sides; its present side is not cropped.

- REQ-ARGDISC-BDRABCZUK-9526E7C38399: a qc 0 row of a scan with at least one hemisphere graph makes crop_qc.tsv.
- REQ-ARGDISC-BDRABCZUK-B37B1BA144BB: a subject folder without graph (not a scan) makes no crop_qc.tsv.

Synthetic trees of names only (morphologist-bids layout); the crop subprocess is mocked and aims.read is stubbed, so no
data is read. The crop test applies the QC filter of cortical_tiles generate_crops (qc_removed_subjects) to the
crop_qc.tsv stage 2 wrote, with the scan keys cortical_tiles computes from the graphs (session_key).
"""

from pathlib import Path

import pytest
from cortical_tiles.brainvisa.utils.crop_subjects import qc_removed_subjects

from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.test_run_cortical_tiles_graph_discovery import _output, _parsed, _run
from tests.test_run_cortical_tiles_input_qc_scans import (  # noqa: F401 - _stub_stage2_skeletons is an autouse fixture
    BIDS_OPTION,
    NO_SKELETON_SUBJECT,
    SCAN_1,
    SCAN_2,
    SK_QC_OPTION,
    _add_bids_scan,
    _add_skeletons,
    _cortical_tiles_key,
    _sk_qc_file,
    _stub_stage2_skeletons,
    _two_scan_subject,
)

pytestmark = pytest.mark.unit  # noqa: V107


def _crop_qc_path(output_dir: Path) -> Path:
    """The crop_qc.tsv stage 2 writes below ``output_dir``."""
    return output_dir / DERIVATIVES_FOLDER / "crop_qc.tsv"


def _crop_qc_by_id(output_dir: Path) -> dict[str, int]:
    """participant_id -> qc of the crop_qc.tsv below ``output_dir``."""
    return {str(row["participant_id"]): row["qc"] for row in read_qc_tsv(_crop_qc_path(output_dir))}


def _failed_beside_passing(tmp_path: Path) -> tuple[Path, Path]:
    """sub-01 with SCAN_1 passing and SCAN_2 lacking skeletons (a skeleton reason makes crop_qc.tsv); run stage 2.

    Returns the subjects folder and the output folder of the BIDS run.
    """
    subjects = tmp_path / "subjects"
    _add_bids_scan(subjects, "sub-01", SCAN_1)
    _add_bids_scan(subjects, "sub-01", SCAN_2, skeletons="none")
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION))
    assert _crop_qc_path(output_dir).is_file()
    return subjects, output_dir


def test_crop_qc_has_one_row_per_scan_keyed_by_cortical_tiles_scan_key(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-890D30E22C3C: sub-01 holds two scans, NO_SKELETON_SUBJECT one: three rows, each keyed by
    the session_key cortical_tiles gives the graphs of that scan."""
    subjects = _two_scan_subject(tmp_path)
    _add_bids_scan(subjects, NO_SKELETON_SUBJECT, SCAN_1, skeletons="none")
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION))
    expected = sorted(
        [
            _cortical_tiles_key(subjects, "sub-01", SCAN_1),
            _cortical_tiles_key(subjects, "sub-01", SCAN_2),
            _cortical_tiles_key(subjects, NO_SKELETON_SUBJECT, SCAN_1),
        ]
    )
    ids = [str(row["participant_id"]) for row in read_qc_tsv(_crop_qc_path(output_dir))]
    assert sorted(ids) == expected, ids


def test_crop_qc_row_of_failed_scan_has_qc_0(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-1A77264EAB51: SCAN_2 of sub-01 lacks skeletons, its input_qc.tsv row has qc 0."""
    subjects, output_dir = _failed_beside_passing(tmp_path)
    failed = _cortical_tiles_key(subjects, "sub-01", SCAN_2)
    rows = _crop_qc_by_id(output_dir)
    assert rows.get(failed) == 0, rows


def test_crop_qc_row_of_passing_scan_has_qc_1(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-1A77264EAB51: SCAN_1 of sub-01 passes every check, its input_qc.tsv row has qc 1."""
    subjects, output_dir = _failed_beside_passing(tmp_path)
    passing = _cortical_tiles_key(subjects, "sub-01", SCAN_1)
    rows = _crop_qc_by_id(output_dir)
    assert rows.get(passing) == 1, rows


def test_crop_qc_rows_follow_scan_rows_of_sk_qc_file(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-1A77264EAB51: a --sk_qc_path file excluding one scan of sub-01 and the only scan of
    sub-02: the crop_qc.tsv rows carry the qc of each scan's input_qc.tsv row, sub-03 passing."""
    subjects = _two_scan_subject(tmp_path)
    _add_bids_scan(subjects, "sub-02", SCAN_1)
    _add_bids_scan(subjects, "sub-03", SCAN_1)
    first, second = (_cortical_tiles_key(subjects, "sub-01", scan) for scan in (SCAN_1, SCAN_2))
    sub_02_scan = _cortical_tiles_key(subjects, "sub-02", SCAN_1)
    sub_03_scan = _cortical_tiles_key(subjects, "sub-03", SCAN_1)
    sk_qc = _sk_qc_file(tmp_path, {"sub-01": 1, second: 0, "sub-02": 1, sub_02_scan: 0, "sub-03": 1})
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION, SK_QC_OPTION, str(sk_qc)))
    expected = {first: 1, second: 0, sub_02_scan: 0, sub_03_scan: 1}
    assert _crop_qc_by_id(output_dir) == expected


def test_cortical_tiles_crop_filter_drops_failed_scan_beside_passing_sibling(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-D0EB51DD87E3: the QC filter of cortical_tiles generate_crops, given the crop_qc.tsv of the
    run, removes the failed SCAN_2 of sub-01 and keeps its passing sibling SCAN_1."""
    subjects, output_dir = _failed_beside_passing(tmp_path)
    passing = _cortical_tiles_key(subjects, "sub-01", SCAN_1)
    failed = _cortical_tiles_key(subjects, "sub-01", SCAN_2)
    removed = qc_removed_subjects(str(_crop_qc_path(output_dir)), [passing, failed])
    assert removed == {failed}, removed


def _scan_missing_left_graph(tmp_path: Path) -> tuple[Path, Path]:
    """sub-01 with SCAN_1 passing and SCAN_2 holding its right graph only, skeletons usable; run stage 2.

    No skeleton reason and no --sk_qc_path file: the qc 0 row of SCAN_2 (missing_graph_L) is the only failure.
    Returns the subjects folder and the output folder of the BIDS run.
    """
    subjects = _two_scan_subject(tmp_path)
    for graph in subjects.joinpath("sub-01", *SCAN_2).rglob("*hemi-L*.arg"):
        graph.unlink()
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION))
    return subjects, output_dir


def test_bids_scan_missing_one_graph_makes_crop_qc(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-9526E7C38399: SCAN_2 of sub-01 lacks its left graph (qc 0), no other trigger."""
    _, output_dir = _scan_missing_left_graph(tmp_path)
    assert _crop_qc_path(output_dir).is_file()


def test_cortical_tiles_crop_filter_drops_scan_missing_one_graph(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-D0EB51DD87E3: the QC filter of cortical_tiles generate_crops, given the run's
    crop_qc.tsv, removes SCAN_2 of sub-01 (right graph present, left missing) and keeps its passing sibling SCAN_1."""
    subjects, output_dir = _scan_missing_left_graph(tmp_path)
    passing = _cortical_tiles_key(subjects, "sub-01", SCAN_1)
    failed = _cortical_tiles_key(subjects, "sub-01", SCAN_2)
    assert _crop_qc_path(output_dir).is_file(), "no crop_qc.tsv: the crop step would get no QC file"
    removed = qc_removed_subjects(str(_crop_qc_path(output_dir)), [passing, failed])
    assert removed == {failed}, removed


def test_bids_folder_without_graph_makes_no_crop_qc(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-B37B1BA144BB: sub-03 holds usable skeletons but no graph (qc 0 by missing_graph_L and
    missing_graph_R alone, not a scan), the scans of sub-01 pass, no --sk_qc_path file: no crop_qc.tsv."""
    subjects = _two_scan_subject(tmp_path)
    session, run, _ = SCAN_1
    _add_skeletons(subjects.joinpath("sub-03", *SCAN_1), f"sub-03_{session}_{run}")
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION))
    rows = {str(row["participant_id"]): row for row in read_qc_tsv(output_dir / DERIVATIVES_FOLDER / "input_qc.tsv")}
    assert rows["sub-03"]["reason"] == "missing_graph_L;missing_graph_R", rows
    assert not _crop_qc_path(output_dir).exists()
