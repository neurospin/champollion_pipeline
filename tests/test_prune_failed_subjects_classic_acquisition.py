#!/usr/bin/env python3
"""
Classic acquisition crop ids in prune_failed_subjects.py (DEF-SCANKEY-BDRABCZUK-B1038C5FC959).

With an acquisition column, a classic (non-BIDS) scan folder such as 3TV0 gives the crop id
<subject>_<folder> (scan_key, bids=False). A passing classic scan keeps its crops; a failing one
loses them; BIDS rows (ses-V1) keep their behaviour. All subject IDs are synthetic.
"""

from pathlib import Path

import pandas as pd

from champollion_pipeline.prune_failed_subjects import compute_kept_crop_ids
from tests.prune_layout import crop_file
from tests.test_prune_failed_subjects_per_acquisition import REGION, SIDE, _make_scans, _prune_with_acquisitions


def _exists(base: Path, crop_id: str) -> bool:
    return crop_file(base, REGION, SIDE, crop_id).exists()


class TestClassicAcquisitionColumn:
    def test_passing_classic_crop_is_kept(self, tmp_path):
        _make_scans(tmp_path, ["subj01_3TV0", "subj02_3TV0"])
        _prune_with_acquisitions(tmp_path, [("subj01", "3TV0", 1), ("subj02", "3TV0", 0)])
        assert _exists(tmp_path, "subj01_3TV0")

    def test_failing_classic_crop_is_deleted(self, tmp_path):
        _make_scans(tmp_path, ["subj01_3TV0", "subj02_3TV0"])
        _prune_with_acquisitions(tmp_path, [("subj01", "3TV0", 1), ("subj02", "3TV0", 0)])
        assert not _exists(tmp_path, "subj02_3TV0")

    def test_passing_and_failing_classic_acquisitions_of_one_subject_do_not_conflict(self, tmp_path):
        _make_scans(tmp_path, ["subj01_3TV0", "subj01_3TV1"])
        _prune_with_acquisitions(tmp_path, [("subj01", "3TV0", 1), ("subj01", "3TV1", 0)])
        assert _exists(tmp_path, "subj01_3TV0")
        assert not _exists(tmp_path, "subj01_3TV1")

    def test_bids_row_beside_classic_row_keeps_bids_behaviour(self, tmp_path):
        _make_scans(tmp_path, ["sub-002_ses-V1", "subj01_3TV0"])
        _prune_with_acquisitions(tmp_path, [("sub-002", "ses-V1", 0), ("subj01", "3TV0", 1)])
        assert not _exists(tmp_path, "sub-002_ses-V1")
        assert _exists(tmp_path, "subj01_3TV0")

    def test_kept_crop_ids_hold_the_classic_id(self):
        table = pd.DataFrame({"participant_id": ["subj01"], "qc": ["1"], "acquisition": ["3TV0"]})
        assert "subj01_3TV0" in compute_kept_crop_ids(table)
