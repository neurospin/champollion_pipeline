"""Docs say scan, not subject, where the scan key (`<subject>_<acquisition>`) is the unit (TASK-SCANKEY C858)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
MODULE_README = (ROOT / "src/champollion_pipeline/README.md").read_text(encoding="utf-8")
SNAPSHOT_README = (ROOT / "src/champollion_pipeline/snapshot_types/README.md").read_text(encoding="utf-8")
USAGE = (ROOT / "docs/usage.md").read_text(encoding="utf-8")


def _row(text: str, needle: str) -> str:
    return next(line for line in text.splitlines() if needle in line)


def test_root_readme_rows_name_scans():
    assert "QC-failing scans" in _row(README, "`prune_failed_subjects.py` |")
    assert "subject folder or one crop id" in _row(README, "`purge_subject.py` |")
    assert "flag scans" in _row(README, "`generate_labelling_qc.py` |")


def test_module_readme_rows_name_scans():
    assert "per scan" in _row(MODULE_README, "`generate_labelling_qc.py`")
    assert "crop ids" in _row(MODULE_README, "`prune_failed_subjects.py`")


def test_snapshot_types_readme_input_qc_per_scan():
    assert "per-scan checks" in _row(SNAPSHOT_README, "`input_qc.py`")


def test_usage_snapshots_scan_selection():
    assert "natural order of the scan keys" in USAGE
    assert "visit" not in _row(USAGE, "| `--acquisition` |").lower()
    assert "the first acquisition found" not in USAGE
