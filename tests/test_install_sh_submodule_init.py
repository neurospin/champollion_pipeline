"""install.sh and the install guides fetch the two submodules: TASK-INSTALL-BDRABCZUK-F4AF5B1B08FD.

User decision Q1 (2026-12-21 11:32): pixi 0.80.0 fails every lock, install and run of an
environment whose editable PyPI path has no pyproject.toml or setup.py, so the submodule
checkouts external/champollion_V1 and external/cortical_tiles must exist before pixi reads
the manifest.

- REQ-INSTALL-BDRABCZUK-281E85B29BDD -- install.sh runs ``git submodule update --init`` on
  the two submodules before its first ``pixi install`` or ``pixi run`` command.
- REQ-INSTALL-BDRABCZUK-26AC9AE3F7EF -- each documented ``git clone`` of the pipeline
  repository in README.md and docs/installation.md carries ``--recurse-submodules``.

Static checks of the files' text: no script run, no clone, no network.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = ROOT / "install.sh"
SUBMODULES = ("external/champollion_V1", "external/cortical_tiles")
CLONE_GUIDES = ("README.md", "docs/installation.md")

# A command starts a line or follows ``;``, ``&&``, ``||``, ``then`` or ``else``.
_COMMAND_START = r"(?:^|[;&|]\s*|\bthen\s+|\belse\s+)"
PIXI_INSTALL_OR_RUN = re.compile(_COMMAND_START + r"pixi\s+(?:install|run)\b")
SUBMODULE_INIT = re.compile(_COMMAND_START + r"git\s+submodule\s+update\b(?P<args>[^;&|#]*)")
PIPELINE_CLONE = re.compile(r"\bgit\s+clone\b.*champollion_pipeline")


def _command_lines(path: Path) -> list[str]:
    """Lines of a shell script with full-line comments blanked, so line indexes stay true."""
    return ["" if line.lstrip().startswith("#") else line for line in path.read_text(encoding="utf-8").splitlines()]


def _first_line(lines: list[str], pattern: re.Pattern) -> int | None:
    return next((index for index, line in enumerate(lines) if pattern.search(line.strip())), None)


def test_install_sh_inits_submodules_before_first_pixi_install_or_run():
    """REQ-INSTALL-BDRABCZUK-281E85B29BDD."""
    lines = _command_lines(INSTALL_SH)
    first_pixi = _first_line(lines, PIXI_INSTALL_OR_RUN)
    assert first_pixi is not None, "install.sh runs no pixi install or pixi run command"
    init_lines = [
        index
        for index, line in enumerate(lines[:first_pixi])
        if (match := SUBMODULE_INIT.search(line.strip())) and "--init" in match.group("args")
    ]
    assert init_lines, (
        f"install.sh runs no 'git submodule update --init' before its first pixi install or pixi run "
        f"(line {first_pixi + 1}: {lines[first_pixi].strip()!r})"
    )
    named = " ".join(SUBMODULE_INIT.search(lines[index].strip()).group("args") for index in init_lines)
    pathspecs = [arg for arg in named.split() if not arg.startswith("-")]
    missing = [path for path in SUBMODULES if pathspecs and path not in pathspecs]
    assert not missing, f"install.sh initialises the submodules {pathspecs} before pixi, not {missing}"


@pytest.mark.parametrize("guide", CLONE_GUIDES)
def test_documented_clone_recurses_submodules(guide):
    """REQ-INSTALL-BDRABCZUK-26AC9AE3F7EF."""
    clones = [
        line.strip() for line in (ROOT / guide).read_text(encoding="utf-8").splitlines() if PIPELINE_CLONE.search(line)
    ]
    assert clones, f"{guide} shows no git clone command of the champollion_pipeline repository"
    flat = [clone for clone in clones if "--recurse-submodules" not in clone]
    assert not flat, f"{guide} clones champollion_pipeline without --recurse-submodules: {flat}"
