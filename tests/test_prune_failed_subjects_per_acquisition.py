#!/usr/bin/env python3
"""
Per-acquisition pruning in prune_failed_subjects.py (TASK-INPUTKIND-BDRABCZUK-CE7FCF70325D).

With a stage 1 --bids input_qc.tsv (one row per scan, with an acquisition column) each row maps to
the crop id cortical_tiles gives that scan: the participant_id followed by the first ses-, acq- and
run- entity of the acquisition folder, in that order (cortical_tiles skip_list.session_key), for
example sub-002 and ses-V1 give sub-002_ses-V1, and default_acquisition gives sub-002.

- REQ-INPUTKIND-BDRABCZUK-8970A7B2FE9D: the crop id of a qc 0 row is pruned.
- REQ-INPUTKIND-BDRABCZUK-1E95DDDBF68A: the files of the crop id of a qc 1 row are kept, also when
  a pruned crop id is a delimited token of their names (sub-006 pruned, sub-006_ses-V1 kept).
- REQ-INPUTKIND-BDRABCZUK-6DD7C71362FB: the aggregate rows of the crop id of a qc 1 row are kept.
- REQ-INPUTKIND-BDRABCZUK-2C05DB90D783: a crop id that no row maps to is pruned.
- REQ-SCANKEY-BDRABCZUK-253A8AE570C3 (supersedes REQ-INPUTKIND-BDRABCZUK-36390C8564E1) and its
  siblings: without an acquisition column, a crop id is judged by its own participant_id row, else
  by the row of its subject folder (TestWithoutAcquisitionColumn).
- REQ-SCANKEY-BDRABCZUK-45F5CD4C12A5, REQ-SCANKEY-BDRABCZUK-39CE170A81A2 and
  REQ-SCANKEY-BDRABCZUK-5CF778187D65: without an acquisition column, conflicting rows of one
  participant_id, or disagreeing candidate subject folder rows of a crop id, refuse the --qc file
  before any deletion or listing (TestAmbiguousRowsWithoutAcquisitionColumn).
- DEF-INPUTKIND-BDRABCZUK-0151BA26539C is reproduced by
  TestPassingAcquisitionKept::test_bids_passing_session_crop_is_kept.

All subject IDs are synthetic.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from champollion_pipeline.prune_failed_subjects import PruneFailedSubjects
from champollion_pipeline.utils.qc_report import ACQUISITION_COLUMN, write_qc_tsv
from tests.prune_layout import crop_file, make_aggregate, run_prune, skeleton_file, touch

REGION = "region_a"
SIDE = "R"
FAILED_REASON = "unreadable_nifti"


def _make_scans(base: Path, crop_ids: list[str]) -> None:
    """Create, per crop id, its crop file and its resampled skeleton (real cortical_tiles layout)."""
    for crop_id in crop_ids:
        touch(crop_file(base, REGION, SIDE, crop_id))
        touch(skeleton_file(base, SIDE, crop_id))


def _prune_with_acquisitions(base: Path, rows: list[tuple[str, str, int]]) -> int:
    """Write <base>/input_qc.tsv as stage 1 --bids does from (participant_id, acquisition, qc) rows; run prune."""
    qc_path = base / "input_qc.tsv"
    write_qc_tsv(
        qc_path,
        [
            {
                "participant_id": subject,
                "qc": qc,
                ACQUISITION_COLUMN: acquisition,
                "reason": "" if qc else FAILED_REASON,
            }
            for subject, acquisition, qc in rows
        ],
        extra_columns=(ACQUISITION_COLUMN,),
    )
    script = PruneFailedSubjects()
    script.args = script.parse_args([str(base), "--qc", str(qc_path)])
    return script.run()


def _subject_column(csv_path: Path) -> list[str]:
    return pd.read_csv(csv_path, dtype=str, keep_default_na=False)["Subject"].tolist()


# ---------------------------------------------------------------------------
# REQ-INPUTKIND-BDRABCZUK-8970A7B2FE9D: the crop id of a qc 0 row is pruned
# ---------------------------------------------------------------------------


class TestFailedAcquisitionPruned:
    def test_failed_session_crop_is_deleted(self, tmp_path):
        _make_scans(tmp_path, ["sub-002_ses-V1", "sub-002_ses-V2"])
        _prune_with_acquisitions(tmp_path, [("sub-002", "ses-V1", 0), ("sub-002", "ses-V2", 1)])
        assert not crop_file(tmp_path, REGION, SIDE, "sub-002_ses-V1").exists()

    def test_failed_default_acquisition_crop_is_deleted_beside_passing_session(self, tmp_path):
        _make_scans(tmp_path, ["sub-006", "sub-006_ses-V1"])
        _prune_with_acquisitions(tmp_path, [("sub-006", "default_acquisition", 0), ("sub-006", "ses-V1", 1)])
        assert not crop_file(tmp_path, REGION, SIDE, "sub-006").exists()

    def test_crop_id_orders_entities_ses_acq_run(self, tmp_path):
        """The crop id of acquisition run-1_acq-mp_ses-V1 is sub-004_ses-V1_acq-mp_run-1.

        Checked on the kept side: a crop id no row maps to is pruned anyway, so only a qc 1 row
        tells whether the row maps to the right crop id.
        """
        _make_scans(tmp_path, ["sub-004_ses-V1_acq-mp_run-1", "sub-004_ses-V2"])
        _prune_with_acquisitions(tmp_path, [("sub-004", "run-1_acq-mp_ses-V1", 1), ("sub-004", "ses-V2", 0)])
        assert crop_file(tmp_path, REGION, SIDE, "sub-004_ses-V1_acq-mp_run-1").exists()

    def test_failed_session_aggregate_row_is_removed(self, tmp_path):
        _make_scans(tmp_path, ["sub-002_ses-V1", "sub-002_ses-V2"])
        _, csv, _ = make_aggregate(tmp_path, REGION, "Rskeleton", ["sub-002_ses-V1", "sub-002_ses-V2"])
        _prune_with_acquisitions(tmp_path, [("sub-002", "ses-V1", 0), ("sub-002", "ses-V2", 1)])
        assert "sub-002_ses-V1" not in _subject_column(csv)

    def test_subject_without_passing_acquisition_loses_every_crop(self, tmp_path):
        _make_scans(tmp_path, ["sub-005_ses-V1", "sub-005_ses-V2", "sub-008_ses-V1"])
        _prune_with_acquisitions(
            tmp_path, [("sub-005", "ses-V1", 0), ("sub-005", "ses-V2", 0), ("sub-008", "ses-V1", 1)]
        )
        left = sorted(p.name for p in crop_file(tmp_path, REGION, SIDE, "x").parent.iterdir())
        assert not [name for name in left if name.startswith("sub-005")]


# ---------------------------------------------------------------------------
# REQ-INPUTKIND-BDRABCZUK-1E95DDDBF68A: files of the crop id of a qc 1 row are kept
# REQ-INPUTKIND-BDRABCZUK-6DD7C71362FB: aggregate rows of the crop id of a qc 1 row are kept
# ---------------------------------------------------------------------------


class TestPassingAcquisitionKept:
    def test_bids_passing_session_crop_is_kept(self, tmp_path):
        """DEF-INPUTKIND-BDRABCZUK-0151BA26539C: sub-002_ses-V1 passes, yet was deleted as absent."""
        _make_scans(tmp_path, ["sub-002_ses-V1", "sub-002_ses-V2"])
        _prune_with_acquisitions(tmp_path, [("sub-002", "ses-V1", 1), ("sub-002", "ses-V2", 0)])
        assert crop_file(tmp_path, REGION, SIDE, "sub-002_ses-V1").exists()

    def test_passing_session_files_are_kept_beside_failed_default_acquisition(self, tmp_path):
        """sub-006 is pruned and is a delimited token of the sub-006_ses-V1 names, which pass."""
        _make_scans(tmp_path, ["sub-006", "sub-006_ses-V1"])
        _prune_with_acquisitions(tmp_path, [("sub-006", "default_acquisition", 0), ("sub-006", "ses-V1", 1)])
        kept = [crop_file(tmp_path, REGION, SIDE, "sub-006_ses-V1"), skeleton_file(tmp_path, SIDE, "sub-006_ses-V1")]
        assert [p.exists() for p in kept] == [True, True]

    def test_passing_session_aggregate_row_is_kept(self, tmp_path):
        _make_scans(tmp_path, ["sub-002_ses-V1", "sub-002_ses-V2"])
        npy, csv, arr = make_aggregate(tmp_path, REGION, "Rskeleton", ["sub-002_ses-V1", "sub-002_ses-V2"])
        _prune_with_acquisitions(tmp_path, [("sub-002", "ses-V1", 1), ("sub-002", "ses-V2", 0)])
        assert _subject_column(csv) == ["sub-002_ses-V1"]
        np.testing.assert_array_equal(np.load(npy), arr[[0]])


# ---------------------------------------------------------------------------
# REQ-INPUTKIND-BDRABCZUK-2C05DB90D783: a crop id no row maps to is pruned
# ---------------------------------------------------------------------------


class TestUnmappedCropIdPruned:
    def test_crop_id_no_row_maps_to_is_deleted(self, tmp_path):
        _make_scans(tmp_path, ["sub-007_ses-V1", "sub-007_ses-V9"])
        _prune_with_acquisitions(tmp_path, [("sub-007", "ses-V1", 1)])
        assert not crop_file(tmp_path, REGION, SIDE, "sub-007_ses-V9").exists()


# ---------------------------------------------------------------------------
# Without an acquisition column (TASK-SCANKEY-BDRABCZUK-9DF7A9048350, DEF-SCANKEY-BDRABCZUK-4BE486FB899F).
# A classic scan with a named acquisition has the crop id <s>_<acquisition>, one without the bare
# subject folder <s> (user decision 2026-12-04, Q1). A crop id is judged by its own participant_id
# row, else by the row of its subject folder <s> (Q2, stage 2's compute_sk_qc_reason):
# - REQ-SCANKEY-BDRABCZUK-253A8AE570C3: a crop id whose own row has qc 0 is pruned.
# - REQ-SCANKEY-BDRABCZUK-ACA2706B7487: without own row, a passing subject folder row keeps it.
# - REQ-SCANKEY-BDRABCZUK-3E24BC037AF2: without own row, no passing subject folder row prunes it.
# - REQ-SCANKEY-BDRABCZUK-C3226F66E107: the aggregate rows of each kept crop id are kept.
# ---------------------------------------------------------------------------

SUBJECT_KEYED_SCANS = ["subj01_3TV0", "subj01_3TV1", "subj02_3TV0"]


class TestWithoutAcquisitionColumn:
    def test_crop_of_participant_with_qc_0_is_deleted(self, tmp_path):
        _make_scans(tmp_path, ["sub-01", "sub-02"])
        run_prune(tmp_path, [("sub-01", 0), ("sub-02", 1)])
        assert not crop_file(tmp_path, REGION, SIDE, "sub-01").exists()

    def test_crop_of_passing_participant_is_kept(self, tmp_path):
        _make_scans(tmp_path, ["sub-01", "sub-02"])
        run_prune(tmp_path, [("sub-01", 0), ("sub-02", 1)])
        assert crop_file(tmp_path, REGION, SIDE, "sub-02").exists()

    def test_subject_keyed_qc_keeps_every_crop_of_passing_subject(self, tmp_path):
        """DEF-SCANKEY-BDRABCZUK-4BE486FB899F: subj01 passes, yet its crops were deleted as absent."""
        _make_scans(tmp_path, SUBJECT_KEYED_SCANS)
        run_prune(tmp_path, [("subj01", 1), ("subj02", 0)])
        kept = [crop_file(tmp_path, REGION, SIDE, c) for c in ("subj01_3TV0", "subj01_3TV1")]
        assert [p.exists() for p in kept] == [True, True]

    def test_subject_keyed_qc_0_prunes_every_crop_of_subject(self, tmp_path):
        _make_scans(tmp_path, SUBJECT_KEYED_SCANS)
        run_prune(tmp_path, [("subj01", 1), ("subj02", 0)])
        assert not crop_file(tmp_path, REGION, SIDE, "subj02_3TV0").exists()

    def test_crop_id_without_own_or_subject_row_is_deleted(self, tmp_path):
        _make_scans(tmp_path, SUBJECT_KEYED_SCANS)
        run_prune(tmp_path, [("subj01", 1)])
        assert not crop_file(tmp_path, REGION, SIDE, "subj02_3TV0").exists()

    def test_crop_id_row_wins_over_subject_row(self, tmp_path):
        """subj01_3TV0 has its own qc 0 row; subj01_3TV1 has none and follows the passing subj01 row."""
        _make_scans(tmp_path, SUBJECT_KEYED_SCANS)
        run_prune(tmp_path, [("subj01", 1), ("subj01_3TV0", 0), ("subj02", 1)])
        crops = [crop_file(tmp_path, REGION, SIDE, c) for c in ("subj01_3TV0", "subj01_3TV1")]
        assert [p.exists() for p in crops] == [False, True]

    def test_subject_keyed_qc_keeps_aggregate_rows_of_passing_subject(self, tmp_path):
        _make_scans(tmp_path, SUBJECT_KEYED_SCANS)
        npy, csv, arr = make_aggregate(tmp_path, REGION, "Rskeleton", SUBJECT_KEYED_SCANS)
        run_prune(tmp_path, [("subj01", 1), ("subj02", 0)])
        assert _subject_column(csv) == ["subj01_3TV0", "subj01_3TV1"]
        np.testing.assert_array_equal(np.load(npy), arr[[0, 1]])


# ---------------------------------------------------------------------------
# Ambiguous rows without an acquisition column (user decisions 2026-12-04 17:04, design Q1 and Q2).
# - REQ-SCANKEY-BDRABCZUK-45F5CD4C12A5: a participant_id with a qc 0 row and a row with another qc
#   value refuses the --qc file, naming each such participant_id in sorted order, before any deletion
#   or listing (--dry-run too, as the 2026-11-12 rule for the acquisition column).
# - REQ-SCANKEY-BDRABCZUK-39CE170A81A2: a crop id without own row whose candidate subject folders
#   (participant_ids <p> with the crop id starting with <p>_) disagree on qc is refused, naming each
#   such crop id in sorted order; candidates that agree proceed.
# - REQ-SCANKEY-BDRABCZUK-5CF778187D65: that refusal comes before any deletion or listing.
# ---------------------------------------------------------------------------

PLAIN_SCANS = ["sub-01", "sub-02", "sub-03"]
CONFLICTING_PARTICIPANT_ROWS = [("sub-03", 0), ("sub-03", 1), ("sub-01", 1), ("sub-02", 1), ("sub-02", 0)]
NESTED_SCANS = ["subj_A_3TV0", "subj_A_3TV1", "other_3TV0"]
DISAGREEING_CANDIDATE_ROWS = [("subj", 0), ("subj_A", 1), ("other", 1)]


def _existing_crops(base: Path, crop_ids: list[str]) -> list[bool]:
    return [crop_file(base, REGION, SIDE, c).exists() for c in crop_ids]


def _refused_prune(
    base: Path, scans: list[str], rows: list[tuple[str, int]], *, match: str | None = None, dry_run: bool = False
) -> list[bool]:
    """Create the scans, assert that prune refuses the --qc rows with ValueError; return which crops exist after."""
    _make_scans(base, scans)
    with pytest.raises(ValueError, match=match):
        run_prune(base, rows, dry_run=dry_run)
    return _existing_crops(base, scans)


class TestAmbiguousRowsWithoutAcquisitionColumn:
    def test_conflicting_participant_rows_raise_naming_sorted_ids(self, tmp_path):
        _refused_prune(tmp_path, PLAIN_SCANS, CONFLICTING_PARTICIPANT_ROWS, match=r"(?s)sub-02.*sub-03")

    def test_dry_run_conflicting_participant_rows_raise(self, tmp_path):
        _refused_prune(tmp_path, PLAIN_SCANS, CONFLICTING_PARTICIPANT_ROWS, match="sub-03", dry_run=True)

    def test_conflicting_participant_rows_delete_no_file(self, tmp_path):
        assert _refused_prune(tmp_path, PLAIN_SCANS, CONFLICTING_PARTICIPANT_ROWS) == [True, True, True]

    def test_disagreeing_subject_folder_candidates_raise_naming_sorted_crop_ids(self, tmp_path):
        """Rows subj (qc 0) and subj_A (qc 1) both fit crop ids subj_A_3TV0 and subj_A_3TV1."""
        _refused_prune(tmp_path, NESTED_SCANS, DISAGREEING_CANDIDATE_ROWS, match=r"(?s)subj_A_3TV0.*subj_A_3TV1")

    def test_agreeing_subject_folder_candidates_keep_crop(self, tmp_path):
        """Rows subj and subj_A both pass: no refusal, and the crops of subj_A_3TV0 and subj_A_3TV1 stay."""
        _make_scans(tmp_path, NESTED_SCANS)
        run_prune(tmp_path, [("subj", 1), ("subj_A", 1), ("other", 0)])
        assert _existing_crops(tmp_path, NESTED_SCANS) == [True, True, False]

    def test_dry_run_disagreeing_subject_folder_candidates_raise(self, tmp_path):
        _refused_prune(tmp_path, NESTED_SCANS, DISAGREEING_CANDIDATE_ROWS, match="subj_A_3TV0", dry_run=True)

    def test_disagreeing_subject_folder_candidates_delete_no_file(self, tmp_path):
        assert _refused_prune(tmp_path, NESTED_SCANS, DISAGREEING_CANDIDATE_ROWS) == [True, True, True]
