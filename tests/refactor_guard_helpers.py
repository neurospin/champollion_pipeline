"""
Shared helpers of the refactor guard tests (tests/test_*_refactor_guard.py).

A refactor guard compares the split modules against the source file at a reference commit: it loads that version with
git show as a separate module, and it counts the lines of the split source file, writing the count to $ALM_MEASURES
for the Requirement's budget.
"""

import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import ModuleType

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


def measure_source_lines(source_path: str, measure: str) -> int:
    """The line count of ``source_path`` (relative to the repository root), appended to $ALM_MEASURES when set."""
    lines = len((REPO_ROOT / source_path).read_text(encoding="utf-8").splitlines())
    measures = os.environ.get("ALM_MEASURES")
    if measures:
        with open(measures, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({measure: lines}) + "\n")
    return lines
