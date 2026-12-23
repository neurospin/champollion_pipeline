"""A v1.0.0 install upgraded with its own (frozen) ``pixi run update`` keeps its four packages.

TASK-INSTALL-BDRABCZUK-F3F4A921FA38, Defect DEF-INSTALL-BDRABCZUK-3EB49A40DA04. On rosette
(2026-12-22) the v1.0.0 update task merged the later commit and re-ran ``pip install -e`` for
cortical_tiles, champollion_V1, champollion_utils and the pipeline; the next ``pixi run`` synced
the environment with the merged ``pixi.lock``, which lists none of them, and removed all four.
champollion_utils also stayed at v0.4.3: the task pulls ``master``, where v0.5.0 is not.

The upgrade is simulated locally, without network or a real pixi environment
(tests/upgrade_simulation.py, tests/upgrade_fakes.py); scripts/e2e/upgrade_test.sh on rosette is
the real demonstration. The update task run is the one of the real ``v1.0.0`` tag, never this
tree's: users already on v1.0.0 run that frozen task.

- REQ-INSTALL-BDRABCZUK-B301EF5B7528: champollion_pipeline from the install's src, at the later version.
- REQ-INSTALL-BDRABCZUK-81B2CBB08785: champollion_utils at a version the later specifier admits.
- REQ-INSTALL-BDRABCZUK-E8FDD16FFAF8: champollion from external/champollion_V1 at the later gitlink.
- REQ-INSTALL-BDRABCZUK-2DDA2DF3E04F: cortical_tiles from external/cortical_tiles at the later gitlink.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import tomllib
from packaging.specifiers import SpecifierSet

from tests.upgrade_simulation import PROJECT_ROOT, RELEASE_TAG, UpgradedInstall, build_upgraded_install

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git executable not available")  # noqa: V107


@pytest.fixture(scope="module")
def upgraded(tmp_path_factory: pytest.TempPathFactory) -> UpgradedInstall:
    tagged = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{RELEASE_TAG}^{{commit}}"], cwd=PROJECT_ROOT)
    assert tagged.returncode == 0, f"the {RELEASE_TAG} tag is missing from this clone: git fetch --tags"
    return build_upgraded_install(tmp_path_factory.mktemp("upgrade"))


def _later_pixi_toml() -> dict:
    return tomllib.loads((PROJECT_ROOT / "pixi.toml").read_text())


def _origin_under(origin: str | None, directory: Path) -> bool:
    return origin is not None and Path(origin).resolve().is_relative_to(directory.resolve())


def _submodule_head(install: Path, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(install / path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def test_pipeline_imported_from_src_at_later_version(upgraded: UpgradedInstall) -> None:
    """REQ-INSTALL-BDRABCZUK-B301EF5B7528."""
    later_version = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())["project"]["version"]
    origin = upgraded.modules["champollion_pipeline"]
    assert _origin_under(origin, upgraded.install / "src"), (
        f"champollion_pipeline is not importable from the install's src after the v1.0.0 update (found: {origin})"
    )
    assert upgraded.dists["champollion-pipeline"] == later_version, (
        f"champollion-pipeline distribution {upgraded.dists['champollion-pipeline']}, expected {later_version}"
    )


def test_utils_imported_at_admitted_version(upgraded: UpgradedInstall) -> None:
    """REQ-INSTALL-BDRABCZUK-81B2CBB08785."""
    specifier = SpecifierSet(_later_pixi_toml()["package"]["run-dependencies"]["champollion-utils"])
    assert upgraded.modules["champollion_utils"] is not None, (
        "champollion_utils is not importable after the v1.0.0 update"
    )
    version = upgraded.dists["champollion-utils"]
    assert version is not None, "no champollion-utils distribution after the v1.0.0 update"
    assert version in specifier, f"champollion-utils {version} is not admitted by the later specifier {specifier}"


def _check_submodule_import(upgraded: UpgradedInstall, module: str, repo: str, path: str) -> None:
    origin = upgraded.modules[module]
    assert _origin_under(origin, upgraded.install / path), (
        f"{module} is not importable from the install's {path} after the v1.0.0 update (found: {origin})"
    )
    assert _submodule_head(upgraded.install, path) == upgraded.later_gitlinks[repo], (
        f"{path} is not checked out at the later commit's gitlink"
    )


def test_champollion_v1_imported_from_later_gitlink(upgraded: UpgradedInstall) -> None:
    """REQ-INSTALL-BDRABCZUK-E8FDD16FFAF8."""
    _check_submodule_import(upgraded, "champollion", "champollion", "external/champollion_V1")


def test_cortical_tiles_imported_from_later_gitlink(upgraded: UpgradedInstall) -> None:
    """REQ-INSTALL-BDRABCZUK-2DDA2DF3E04F."""
    _check_submodule_import(upgraded, "cortical_tiles", "cortical_tiles", "external/cortical_tiles")
