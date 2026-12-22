"""pixi tracks the packages beside the pipeline: TASK-INSTALL-BDRABCZUK-F4AF5B1B08FD.

Part B (TASK-INSTALL-BDRABCZUK-E3E15ECFA917) was merged into F4AF on 2026-12-21
(user decision 11:00). Per the 09:55 decision these Requirements name only
champollion_V1, cortical_tiles and champollion_utils; champollion_pipeline itself
is covered by tests/test_pixi_editable_packages.py. Without these packages,
``champollion-pipeline --help`` fails after ``pixi install -e default`` with
ModuleNotFoundError champollion_utils (REVIEW-INSTALL-BDRABCZUK-68F4C753EC23).

- REQ-INSTALL-BDRABCZUK-8C0A24C8972D -- the default environment declares
  champollion_V1 and cortical_tiles as editable PyPI dependencies with a local
  path source.
- REQ-INSTALL-BDRABCZUK-4AAA5377A6C8 -- the default environment declares
  champollion_utils as a PyPI dependency.
- REQ-INSTALL-BDRABCZUK-EE4C60703ADD -- pixi.lock lists the three as PyPI
  packages of the default environment on each locked platform.
- REQ-INSTALL-BDRABCZUK-6ED5057DF604 -- the embeddings and training
  environments declare champollion_V1 and champollion_utils as PyPI dependencies.
- REQ-INSTALL-BDRABCZUK-07D386E4174D -- pixi.lock lists those two as PyPI
  packages of the embeddings and training environments on each locked platform.

Names are compared after PEP 503 normalisation. Offline: parses ``pixi.toml``
and ``pixi.lock``; no pixi call, no network, no environment touched.
"""

import pytest

from tests.pixi_manifest_reader import assert_env_declares, assert_env_locks

IN_REPO_PACKAGES = ("champollion_V1", "cortical_tiles")
UTILS = "champollion_utils"
DEFAULT_PACKAGES = (*IN_REPO_PACKAGES, UTILS)
EMBEDDINGS_ENVS = ("embeddings", "training")
EMBEDDINGS_PACKAGES = ("champollion_V1", UTILS)


@pytest.mark.parametrize("name", IN_REPO_PACKAGES)
def test_default_env_declares_editable_path_dependency(name):
    """REQ-INSTALL-BDRABCZUK-8C0A24C8972D."""
    spec = assert_env_declares("default", name)
    assert isinstance(spec, dict) and spec.get("path"), f"{name} has no local path source in pixi.toml: {spec!r}"
    assert spec.get("editable") is True, f"{name} is not declared editable in pixi.toml: {spec!r}"


def test_default_env_declares_utils_dependency():
    """REQ-INSTALL-BDRABCZUK-4AAA5377A6C8."""
    assert_env_declares("default", UTILS)


@pytest.mark.parametrize("name", DEFAULT_PACKAGES)
def test_default_env_locks_package(name):
    """REQ-INSTALL-BDRABCZUK-EE4C60703ADD."""
    assert_env_locks("default", name)


@pytest.mark.parametrize("env_name", EMBEDDINGS_ENVS)
@pytest.mark.parametrize("name", EMBEDDINGS_PACKAGES)
def test_embeddings_envs_declare_dependency(env_name, name):
    """REQ-INSTALL-BDRABCZUK-6ED5057DF604."""
    assert_env_declares(env_name, name)


@pytest.mark.parametrize("env_name", EMBEDDINGS_ENVS)
@pytest.mark.parametrize("name", EMBEDDINGS_PACKAGES)
def test_embeddings_envs_lock_package(env_name, name):
    """REQ-INSTALL-BDRABCZUK-07D386E4174D."""
    assert_env_locks(env_name, name)
