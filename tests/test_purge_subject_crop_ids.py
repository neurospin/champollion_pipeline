#!/usr/bin/env python3
"""
Unit tests for purge_subject.py: crop-id selection.
"""

import numpy as np
import pandas as pd
import pytest

from champollion_pipeline.derivatives_layout import DEFAULT_MASKS_VERSION
from tests.test_purge_subject import _make_crop_file, _make_script

# ---------------------------------------------------------------------------
# Crop-id selection: crop files, _subject.csv rows and .npy rows alike
# (TASK-SCANKEY-BDRABCZUK-A1CDB8197F34, DEF-SCANKEY-BDRABCZUK-4570DEC9FC4F)
# ---------------------------------------------------------------------------

CROP_SUFFIX = "_cropped_skeleton.nii.gz"


def _crop_id_tree(tmp_path, crop_ids: list[str]):
    """Crop files <id>_cropped_skeleton.nii.gz and one Rskeleton array whose row i holds the value i, per crop id."""
    crops_2mm = tmp_path / "crops" / DEFAULT_MASKS_VERSION / "2mm"
    for crop_id in crop_ids:
        _make_crop_file(crops_2mm, "region_a", "Rcrops", crop_id, ext=CROP_SUFFIX)
    mask_dir = crops_2mm / "region_a" / "mask"
    np.save(str(mask_dir / "Rskeleton.npy"), np.arange(len(crop_ids), dtype=np.float32).reshape(-1, 1))
    pd.DataFrame({"participant_id": crop_ids}).to_csv(str(mask_dir / "Rskeleton_subject.csv"), index=False)
    return mask_dir


def _crop_ids_with_file(mask_dir, crop_ids: list[str]) -> set[str]:
    return {crop_id for crop_id in crop_ids if (mask_dir / "Rcrops" / f"{crop_id}{CROP_SUFFIX}").exists()}


def _row_crop_ids(mask_dir) -> list[str]:
    return pd.read_csv(str(mask_dir / "Rskeleton_subject.csv")).iloc[:, 0].astype(str).tolist()


def _npy_row_values(mask_dir) -> list[float]:
    return np.load(str(mask_dir / "Rskeleton.npy")).ravel().tolist()


def test_subject_folder_purges_rows_of_every_acquisition(tmp_path):
    """REQ-SCANKEY-BDRABCZUK-AC050AAB8F23: --subject <folder> removes files and rows of each crop id of the folder."""
    crop_ids = ["sub-01_3TV1", "sub-01_3TV2", "sub-02"]
    mask_dir = _crop_id_tree(tmp_path, crop_ids)

    assert _make_script(str(tmp_path), "sub-01").run() == 0

    assert _crop_ids_with_file(mask_dir, crop_ids) == {"sub-02"}
    assert _row_crop_ids(mask_dir) == ["sub-02"]
    assert _npy_row_values(mask_dir) == [2.0]


def test_crop_id_purges_only_that_scan(tmp_path):
    """REQ-SCANKEY-BDRABCZUK-B09265619FD0: --subject <folder>_<acquisition> removes that one scan's files and rows."""
    crop_ids = ["sub-01_3TV1", "sub-01_3TV2", "sub-02"]
    mask_dir = _crop_id_tree(tmp_path, crop_ids)

    assert _make_script(str(tmp_path), "sub-01_3TV1").run() == 0

    assert _crop_ids_with_file(mask_dir, crop_ids) == {"sub-01_3TV2", "sub-02"}
    assert _row_crop_ids(mask_dir) == ["sub-01_3TV2", "sub-02"]
    assert _npy_row_values(mask_dir) == [1.0, 2.0]


@pytest.mark.parametrize("subject", ["sub-01", "sub-01_3TV1", "sub-02"])
def test_files_and_rows_select_the_same_crop_ids(tmp_path, subject):
    """REQ-SCANKEY-BDRABCZUK-2B1B6C76EA44: the rows removed are those of the crop ids whose files are removed."""
    crop_ids = ["sub-01", "sub-01_3TV1", "sub-01_3TV2", "sub-02"]
    mask_dir = _crop_id_tree(tmp_path, crop_ids)

    assert _make_script(str(tmp_path), subject).run() == 0

    files_removed = set(crop_ids) - _crop_ids_with_file(mask_dir, crop_ids)
    rows_kept = _row_crop_ids(mask_dir)
    assert files_removed
    assert set(crop_ids) - set(rows_kept) == files_removed
    assert _npy_row_values(mask_dir) == [float(crop_ids.index(crop_id)) for crop_id in rows_kept]
