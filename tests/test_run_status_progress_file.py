"""The stage progress file: <stage output folder>/progress.json, the subject counts a running stage reports.

Task TASK-GUI-BDRABCZUK-0AE8F2785444 (user answer Q1 2026-12-01: each stage atomically rewrites a small progress.json
in its output folder; champollion-pipeline reads it while the stage runs and merges the counts into run_status.json).
These tests hold the writer side: the file holds one JSON object with the integer keys total, done, failed and
skipped, and each write replaces the file by renaming onto it a complete temporary file of the same folder.
"""

import json
import os
from pathlib import Path

from champollion_pipeline.run_status import PROGRESS_FILE, write_progress

COUNT_KEYS = ("total", "done", "failed", "skipped")


def test_progress_file_holds_integer_counts(tmp_path):
    """REQ-RUNSTATUS-BDRABCZUK-A5E9CCE3A01D."""
    write_progress(tmp_path, total=12, done=5, failed=1, skipped=2)

    document = json.loads((tmp_path / PROGRESS_FILE).read_text(encoding="utf-8"))
    assert isinstance(document, dict), f"{PROGRESS_FILE} holds {type(document).__name__}, not a JSON object"
    counts = {key: document.get(key) for key in COUNT_KEYS}
    assert counts == {"total": 12, "done": 5, "failed": 1, "skipped": 2}
    assert all(type(value) is int for value in counts.values()), f"non-integer count in {document}"


def test_progress_file_replaced_by_rename_of_complete_temp_file(tmp_path, monkeypatch):
    """REQ-RUNSTATUS-BDRABCZUK-3D6C4CABC9C3."""
    target = tmp_path / PROGRESS_FILE
    real_replace = os.replace
    renames: list[tuple[Path, Path, dict]] = []

    def spy_replace(src, dst, *args, **kwargs):
        source = Path(src)
        renames.append((source, Path(dst), json.loads(source.read_text(encoding="utf-8"))))
        return real_replace(src, dst, *args, **kwargs)

    write_progress(tmp_path, total=4, done=1, failed=0, skipped=0)
    monkeypatch.setattr(os, "replace", spy_replace)

    write_progress(tmp_path, total=4, done=3, failed=1, skipped=0)

    onto_target = [rename for rename in renames if rename[1] == target]
    assert len(onto_target) == 1, f"expected one rename onto {target}, got {renames}"
    source, _, content = onto_target[0]
    assert source.parent == tmp_path and source.name != PROGRESS_FILE, f"temporary file {source} not beside {target}"
    assert {key: content.get(key) for key in COUNT_KEYS} == {"total": 4, "done": 3, "failed": 1, "skipped": 0}
    assert sorted(path.name for path in tmp_path.iterdir()) == [PROGRESS_FILE], "temporary file left in the folder"
