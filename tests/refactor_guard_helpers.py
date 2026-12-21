"""
Shared helpers of the refactor guard tests (tests/test_*_refactor_guard.py).

A refactor guard compares the split modules against the source file at a reference commit: it loads that version with
git show as a separate module (load_reference_module fails when git cannot read it, load_reference_or_skip skips the
test), and it counts the lines of the split source file, writing the count to $ALM_MEASURES for the Requirement's
budget.
"""

import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_reference_module(directory: Path, commit: str, source_path: str, module_name: str) -> ModuleType:
    """The file ``source_path`` at ``commit``, read with git show, written into ``directory`` and loaded as a module."""
    shown = subprocess.run(
        ["git", "show", f"{commit}:{source_path}"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    assert shown.returncode == 0, f"reference {commit} not readable: {shown.stderr}"
    path = directory / f"{module_name}.py"
    path.write_text(shown.stdout, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reference_or_skip(
    directory: Path,
    commit: str,
    source_path: str,
    *,
    rewrite: Callable[[str], str] | None = None,
    loading: Callable[[Path], AbstractContextManager] | None = None,
) -> ModuleType:
    """
    The file ``source_path`` at ``commit``, read with git show and loaded as module ``_<stem>_reference_<commit>``; the
    test is skipped when git is missing or the commit is not in this clone.

    The source is written to ``directory/<stem>_<commit>.py``, after ``rewrite`` when given (an edit that keeps an old
    file importable), and executed inside ``loading(directory)`` when given (for instance a stand-in for a module the
    old file imports and the current tree no longer has).
    """
    if shutil.which("git") is None:
        pytest.skip(f"git not available: the reference {source_path} cannot be read")
    shown = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{commit}:{source_path}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if shown.returncode != 0:
        pytest.skip(f"reference commit {commit} not in this clone: {shown.stderr.strip()}")
    stem = Path(source_path).stem
    source = directory / f"{stem}_{commit}.py"
    source.write_text(rewrite(shown.stdout) if rewrite else shown.stdout, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"_{stem}_reference_{commit}", source)
    module = importlib.util.module_from_spec(spec)
    with loading(directory) if loading else contextlib.nullcontext():
        spec.loader.exec_module(module)
    return module


def append_measure(measures_file: str, measure: str, value: int) -> None:
    """
    Append ``{measure: value}`` as one JSON line to ``measures_file``, the file alm verify created and named in
    $ALM_MEASURES.

    The file is opened for appending only when it already exists and is not a symbolic link (no O_CREAT, O_NOFOLLOW),
    so a path from the environment can never create a file or write through a link elsewhere.
    """
    descriptor = os.open(measures_file, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({measure: value}) + "\n")


def measure_source_lines(source_path: str, measure: str) -> int:
    """The line count of ``source_path`` (relative to the repository root), appended to $ALM_MEASURES when set."""
    lines = len((REPO_ROOT / source_path).read_text(encoding="utf-8").splitlines())
    measures = os.environ.get("ALM_MEASURES")
    if measures:
        append_measure(measures, measure, lines)
    return lines
