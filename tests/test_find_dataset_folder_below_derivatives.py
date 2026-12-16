"""find_dataset_folder finds a dataset that sits below a derivatives folder."""

from champollion_pipeline.utils.lib import find_dataset_folder


def test_dataset_directly_below_derivatives():
    assert find_dataset_folder("/data/derivatives/UKB", "UKB") == "/data/derivatives"


def test_reported_layout_with_derivatives_above_and_below_dataset():
    path = (
        "/x/.answers/SENIOR/derivatives/subjects_h/derivatives/cortical_tiles-2026/crops/canonical_corrected_26_1/2mm"
    )
    assert find_dataset_folder(path, "subjects_h") == "/x/.answers/SENIOR/derivatives"


def test_dataset_only_after_derivatives_without_trailing_derivatives():
    assert find_dataset_folder("/x/.answers/SENIOR/derivatives/subjects_h", "subjects_h") == (
        "/x/.answers/SENIOR/derivatives"
    )


def test_last_occurrence_wins_when_name_repeats_after_derivatives():
    assert find_dataset_folder("/a/derivatives/UKB/b/UKB/crops", "UKB") == "/a/derivatives/UKB/b"
