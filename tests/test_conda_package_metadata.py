"""Conda package metadata of champollion-pipeline (TASK-CONDA-BDRABCZUK-9B0C436CD368, merge of origin/conda_cp).

User decision D1 2026-12-17: the pipeline becomes a conda package (pixi-build) whose run dependencies
include cortical_tiles, champollion_v1 and champollion-utils from the neuro-forge channel.

Requirement ids are in each test's docstring.

Offline: reads ``pixi.toml``, ``pyproject.toml`` and ``scripts/e2e/e2e.env``; the wheel and sdist file
selection comes from hatchling's own builders (no build, no pixi call, no network, no download).
"""

import re
import shlex
from pathlib import Path

import pytest
import tomllib
from hatchling.builders.sdist import SdistBuilder
from hatchling.builders.wheel import WheelBuilder
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

pytestmark = pytest.mark.unit  # noqa: V107

ROOT = Path(__file__).resolve().parent.parent
PIXI_TOML = ROOT / "pixi.toml"
PYPROJECT = ROOT / "pyproject.toml"
E2E_ENV = ROOT / "scripts" / "e2e" / "e2e.env"

CHAMPOLLION_PACKAGES = ("cortical_tiles", "champollion_v1", "champollion-utils")
_OPERATOR = re.compile(r"^\s*(==|!=|<=|>=|<|>|~=)")


def _pixi() -> dict:
    return tomllib.loads(PIXI_TOML.read_text(encoding="utf-8"))


def _package_table() -> dict:
    return _pixi().get("package", {})


def _run_dependencies() -> dict[str, object]:
    """[package.run-dependencies] keyed by PEP 503 normalised name."""
    deps = _package_table().get("run-dependencies", {})
    return {canonicalize_name(name): spec for name, spec in deps.items()}


def _conda_spec_to_specifier(spec: object) -> SpecifierSet:
    """A conda version spec (``">=0.5.0,<0.6"``, ``"0.5.*"``, or a table with ``version``) as a SpecifierSet."""
    text = spec.get("version", "") if isinstance(spec, dict) else str(spec)
    parts = [part.strip() for part in text.split(",") if part.strip()]
    return SpecifierSet(",".join(part if _OPERATOR.match(part) else f"=={part}" for part in parts))


def _banned_patterns() -> list[str]:
    for line in E2E_ENV.read_text(encoding="utf-8").splitlines():
        if line.startswith("E2E_BANNED_DATA_PATTERNS="):
            return shlex.split(line.split("=", 1)[1])[0].split()
    raise AssertionError(f"E2E_BANNED_DATA_PATTERNS missing from {E2E_ENV}")


def test_run_dependencies_declare_champollion_packages():
    """REQ-CONDA-BDRABCZUK-9B9E29AFF7A6."""
    declared = _run_dependencies()

    missing = [name for name in CHAMPOLLION_PACKAGES if canonicalize_name(name) not in declared]

    assert missing == [], f"[package.run-dependencies] of pixi.toml lacks {missing}"


@pytest.mark.parametrize(
    ("version", "admitted"),
    [("0.4.3", False), ("0.4.99", False), ("0.5.0", True), ("0.5.7", True), ("0.6.0", False), ("1.0.0", False)],
)
def test_utils_run_dependency_admits_0_5_only(version, admitted):
    """REQ-CONDA-BDRABCZUK-D6B0E7474119: exactly the versions >= 0.5.0 and < 0.6 (user decision 2026-12-17)."""
    declared = _run_dependencies()
    assert canonicalize_name("champollion-utils") in declared, "[package.run-dependencies] lacks champollion-utils"

    specifier = _conda_spec_to_specifier(declared[canonicalize_name("champollion-utils")])

    assert specifier.contains(Version(version)) is admitted, f"champollion-utils {specifier!s} vs {version}"


def test_pyproject_declares_no_champollion_utils_dependency():
    """REQ-CONDA-BDRABCZUK-F8752F9924C6 (supersedes REQ-DEPS-BDRABCZUK-3CDB8C323174, REQ-RUNLOG-BDRABCZUK-98E27E38EFEB
    and REQ-INSTALL-BDRABCZUK-734FA6BCB781): the champollion-utils pin lives in [package.run-dependencies] only."""
    dependencies = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"].get("dependencies", [])
    names = [canonicalize_name(re.split(r"[\s\[<>=!~;@(]", entry.strip(), maxsplit=1)[0]) for entry in dependencies]

    assert "champollion-utils" not in names, f"[project].dependencies declares champollion-utils: {dependencies}"


def test_package_name_is_champollion_pipeline():
    """REQ-CONDA-BDRABCZUK-6DC17BE3E04B."""
    assert _package_table().get("name") == "champollion-pipeline"


def test_package_version_equals_project_version():
    """REQ-CONDA-BDRABCZUK-50F71708871C."""
    project_version = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]

    assert _package_table().get("version") == project_version


def test_wheel_and_sdist_hold_no_banned_data_path():
    """REQ-CONDA-BDRABCZUK-7146EB8ECB40: files selected by the hatchling build backend of pyproject.toml."""
    backend = tomllib.loads(PYPROJECT.read_text(encoding="utf-8")).get("build-system", {}).get("build-backend")
    assert backend == "hatchling.build", f"build backend {backend!r}: its file selection is not checkable offline"
    patterns = _banned_patterns()

    selected = [
        included.distribution_path
        for builder in (WheelBuilder(str(ROOT)), SdistBuilder(str(ROOT)))
        for included in builder.recurse_included_files()
    ]
    banned = sorted({path for path in selected if any(re.search(p, path, re.IGNORECASE) for p in patterns)})

    assert selected, "the wheel and sdist targets select no file"
    assert banned == [], f"built files match E2E_BANNED_DATA_PATTERNS: {banned[:10]}"
