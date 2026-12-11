"""Tests for scripts/bench/make_synthetic_tree.py (TASK-SCALE-BDRABCZUK-8F970DD7371E), on tmp_path with small N."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench" / "make_synthetic_tree.py"
spec = importlib.util.spec_from_file_location("make_synthetic_tree", SCRIPT)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

FILES_PER_SUBJECT = 2 + 2 * len(tool.HEMISPHERES) + len(tool.SEGMENTATION_VOLUMES)


def _listing(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_subject_names_sorted_and_padded():
    names = tool.subject_names(12)
    assert names[0] == "sub-01"
    assert names[-1] == "sub-12"
    assert names == sorted(names)


def test_tree_layout_and_empty_files(tmp_path):
    root = tmp_path / "tree"
    created = tool.build_tree(root, 3)
    assert created == 3 * FILES_PER_SUBJECT
    assert sorted(p.name for p in root.iterdir()) == ["sub-1", "sub-2", "sub-3"]
    folds = root / "sub-2" / "t1mri" / "default_acquisition" / "default_analysis" / "folds" / "3.1"
    assert (folds / "Lsub-2.arg").is_file()
    assert (folds / "Rsub-2.arg").is_file()
    assert (folds / "Lsub-2.data").is_dir()
    assert (folds / "default_session_auto" / "Rsub-2_default_session_auto.arg").is_file()
    assert all(p.stat().st_size == 0 for p in root.rglob("*") if p.is_file())


def test_deterministic(tmp_path):
    tool.build_tree(tmp_path / "a", 4)
    tool.build_tree(tmp_path / "b", 4)
    assert _listing(tmp_path / "a") == _listing(tmp_path / "b")


def test_accepts_existing_empty_root(tmp_path):
    (tmp_path / "empty").mkdir()
    assert tool.build_tree(tmp_path / "empty", 1) == FILES_PER_SUBJECT


def test_refuses_non_empty_root(tmp_path):
    (tmp_path / "x.txt").write_text("data")
    with pytest.raises(ValueError, match="not an empty folder"):
        tool.build_tree(tmp_path, 2)
    assert _listing(tmp_path) == ["x.txt"]


def test_refuses_zero_subjects(tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        tool.build_tree(tmp_path / "t", 0)


def test_main_exit_codes(tmp_path, capsys):
    root = tmp_path / "t"
    assert tool.main(["2", "--root", str(root)]) == 0
    assert "2 subjects" in capsys.readouterr().out
    assert tool.main(["2", "--root", str(root)]) == 2
    assert "refusing" in capsys.readouterr().err


def test_root_is_required(capsys):
    with pytest.raises(SystemExit) as exc:
        tool.main(["2"])
    assert exc.value.code == 2
    assert "--root" in capsys.readouterr().err
    assert not hasattr(tool, "DEFAULT_ROOT")
