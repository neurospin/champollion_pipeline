"""Stage 2 output QC of BIDS scan rows (TASK-ARGDISC-BDRABCZUK-0223919E520E).

User answer of 2026-12-02 12:23: per-scan output QC in this Task. Each scan row is matched to its own scan's crop cell
and skip entries. In BIDS mode a crop Subject cell and a skip-list entry subject hold the cortical_tiles session_key of
the scan, which is the participant_id of the scan's input_qc.tsv row.

- REQ-ARGDISC-BDRABCZUK-125E2B4EC697: a crop subject CSV lists a scan by a Subject cell equal to its participant_id.
- REQ-ARGDISC-BDRABCZUK-9C2FB72F33FA: a scan absent from a crop subject CSV gets a missing_crop reason for it, the
  Subject cell of a sibling scan not counting.
- REQ-ARGDISC-BDRABCZUK-765508B75226: a row named by a subject folder is listed by a scan cell of that folder.
- REQ-ARGDISC-BDRABCZUK-64BF3CD863B4: the skip-list entries of a scan, and only of that scan, replace its missing_crop
  reasons.

These tests run the real RunCorticalTiles._write_output_qc and qc_report (the conftest stub of _write_output_qc is
overridden here) on an input_qc.tsv, crop files and skip lists laid on disk: no crop step, no image read.
"""

from pathlib import Path

import pytest
from cortical_tiles.brainvisa.utils.skip_list import load_skip_entries, record_skip

from champollion_pipeline.derivatives_layout import DEFAULT_MASKS_VERSION
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import (
    fetch_crop_qc_rows,
    read_qc_tsv,
    replace_missing_crop_reasons,
    write_qc_tsv,
)
from tests.stage2_layout import GRAPH_DIR, add_crops

pytestmark = pytest.mark.unit  # noqa: V107

SUBJECT = "sub-01"
SCAN_1 = "sub-01_ses-1_run-0_ana-0"  # session_key of sub-01/ses-1/run-0/ana-0, the scan's input_qc.tsv participant_id
SCAN_2 = "sub-01_ses-2_run-0_ana-0"
REGIONS = ("S.C.-sylv.", "S.T.s.")
INPUT_KINDS = ("skeleton", "foldlabel")
STEP = "generate_foldlabels"
MESSAGE = "no fold graph"
SKIPPED_L = f"skipped:L:{STEP}:ValueError:{MESSAGE}"
MISSING_CROP = "missing_crop"


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage2_output_qc():
    """Run the real output QC: overrides the conftest fixture of the same name."""


def _script(tmp_path: Path) -> tuple[RunCorticalTiles, str]:
    """A BIDS-mode stage 2 script on ``REGIONS``, and its output folder."""
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    script = RunCorticalTiles()
    script.parse_args(
        [
            str(input_dir),
            str(output_dir),
            "--path_to_graph",
            GRAPH_DIR,
            "--path_sk_with_hull",
            "skeleton/path",
            "--regions",
            *REGIONS,
            "--bids",
        ]
    )
    return script, str(output_dir)


def _lay_run(
    tmp_path: Path,
    rows: list[str],
    cells_l: list[str],
    cells_r: list[str],
    skipped_l: tuple[str, ...] = (),
) -> tuple[RunCorticalTiles, str]:
    """Lay input_qc.tsv (``rows`` with qc 1), the crops of each side listing its cells, and side L skip entries."""
    script, output_abs = _script(tmp_path)
    derivatives = Path(output_abs) / DERIVATIVES_FOLDER
    derivatives.mkdir(parents=True, exist_ok=True)
    write_qc_tsv(derivatives / "input_qc.tsv", [{"participant_id": row, "qc": 1, "reason": ""} for row in rows])
    crops_dir = script._compute_crops_dir(output_abs, DEFAULT_MASKS_VERSION)
    add_crops(crops_dir, cells_l, REGIONS, (*INPUT_KINDS, "mask"), sides="L")
    add_crops(crops_dir, cells_r, REGIONS, (*INPUT_KINDS, "mask"), sides="R")
    for subject in skipped_l:
        record_skip(derivatives, "L", STEP, subject, ValueError(MESSAGE))
    return script, output_abs


def _output_rows(script: RunCorticalTiles, output_abs: str) -> dict[str, dict]:
    """Rows of the output_qc.tsv the real _write_output_qc writes, keyed by participant_id."""
    qc_path, _ = script._write_output_qc(output_abs, script._read_skip_lists(output_abs))
    return {str(row["participant_id"]): row for row in read_qc_tsv(qc_path)}


def _reasons(row: dict) -> list[str]:
    """The reasons of a QC row, in cell order."""
    return [reason for reason in str(row["reason"]).split(";") if reason]


def _expected_missing(side: str) -> set[str]:
    """The missing_crop reasons of every input kind and region of ``side``."""
    return {f"{MISSING_CROP}:{kind}:{side}:{region}" for kind in INPUT_KINDS for region in REGIONS}


def test_scans_listed_by_their_own_cells_pass(tmp_path: Path) -> None:
    both = [SCAN_1, SCAN_2]
    script, output_abs = _lay_run(tmp_path, both, both, both)

    rows = _output_rows(script, output_abs)

    assert {key: rows[key]["qc"] for key in both} == {SCAN_1: 1, SCAN_2: 1}


def test_listed_scans_keep_the_crop_status(tmp_path: Path) -> None:
    both = [SCAN_1, SCAN_2]
    script, output_abs = _lay_run(tmp_path, both, both, both)

    assert script._apply_output_qc(output_abs, 0, script._read_skip_lists(output_abs)) == 0


def test_fetch_crop_qc_rows_lists_a_scan_by_its_own_cell(tmp_path: Path) -> None:
    script, output_abs = _lay_run(tmp_path, [SCAN_1], [SCAN_1], [SCAN_1])
    crops_dir = script._compute_crops_dir(output_abs, DEFAULT_MASKS_VERSION)

    (row,) = fetch_crop_qc_rows(crops_dir, REGIONS, INPUT_KINDS, [SCAN_1], True)

    assert (row["participant_id"], row["qc"], row["reason"]) == (SCAN_1, 1, "")


def test_scan_left_out_of_the_crops_fails_beside_a_listed_sibling(tmp_path: Path) -> None:
    script, output_abs = _lay_run(tmp_path, [SCAN_1, SCAN_2], [SCAN_1], [SCAN_1])

    row = _output_rows(script, output_abs)[SCAN_2]

    assert row["qc"] == 0
    assert set(_reasons(row)) == _expected_missing("L") | _expected_missing("R")


def test_fetch_crop_qc_rows_ignores_the_cell_of_a_sibling_scan(tmp_path: Path) -> None:
    script, output_abs = _lay_run(tmp_path, [SCAN_2], [SCAN_1], [SCAN_1])
    crops_dir = script._compute_crops_dir(output_abs, DEFAULT_MASKS_VERSION)

    (row,) = fetch_crop_qc_rows(crops_dir, REGIONS, INPUT_KINDS, [SCAN_2], True)

    assert set(_reasons(row)) == _expected_missing("L") | _expected_missing("R")


def test_subject_folder_row_is_listed_by_a_scan_cell(tmp_path: Path) -> None:
    script, output_abs = _lay_run(tmp_path, [SUBJECT], [SCAN_1], [SCAN_1])

    assert _output_rows(script, output_abs)[SUBJECT]["qc"] == 1


def test_skip_entry_of_a_scan_replaces_its_missing_crop_reasons(tmp_path: Path) -> None:
    both = [SCAN_1, SCAN_2]
    script, output_abs = _lay_run(tmp_path, both, [SCAN_1], both, skipped_l=(SCAN_2,))

    row = _output_rows(script, output_abs)[SCAN_2]

    assert _reasons(row) == [SKIPPED_L]


def test_skip_entry_of_a_sibling_scan_keeps_the_missing_crop_reasons(tmp_path: Path) -> None:
    both = [SCAN_1, SCAN_2]
    script, output_abs = _lay_run(tmp_path, both, [], both, skipped_l=(SCAN_1,))

    reasons = _reasons(_output_rows(script, output_abs)[SCAN_2])

    assert _expected_missing("L") <= set(reasons)
    assert not [reason for reason in reasons if reason.startswith("skipped:")]


def test_replace_missing_crop_reasons_matches_a_scan_entry(tmp_path: Path) -> None:
    record_skip(tmp_path, "L", STEP, SCAN_2, ValueError(MESSAGE))
    row = {"participant_id": SCAN_2, "qc": 0, "reason": f"{MISSING_CROP}:skeleton:L:{REGIONS[0]}"}

    (replaced,) = replace_missing_crop_reasons([row], {"L": load_skip_entries(tmp_path, "L")}, True)

    assert replaced["reason"] == SKIPPED_L
