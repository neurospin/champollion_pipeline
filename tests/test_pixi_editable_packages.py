"""pixi tracks champollion_pipeline itself, so pixi install keeps it.

Task TASK-INSTALL-BDRABCZUK-F4AF5B1B08FD (part A), for DEF-INSTALL-BDRABCZUK-418B96147FA6:
a package installed only by a ``pip install -e`` pixi task is removed by any
``pixi install`` (or the automatic one after a pixi.lock change). Declared and
locked as an editable PyPI path dependency, pixi installs it itself. User
decision Q7 (2026-12-21): this Task covers champollion_pipeline only;
champollion_V1, cortical_tiles and champollion_utils are part B
(TASK-INSTALL-BDRABCZUK-E3E15ECFA917, tests/test_pixi_editable_packages_part_b.py).

- REQ-INSTALL-BDRABCZUK-8A0102AE45FB -- the default environment declares
  champollion_pipeline as an editable PyPI dependency with path source ".".
- REQ-INSTALL-BDRABCZUK-A04410834907 -- pixi.lock lists champollion_pipeline as
  a PyPI package of the default environment on each locked platform.
- REQ-INSTALL-BDRABCZUK-6BC64CC52D53 -- the embeddings and training environments
  declare champollion_pipeline as an editable PyPI dependency with path source ".".
- REQ-INSTALL-BDRABCZUK-BCADF53FA826 -- pixi.lock lists champollion_pipeline as
  a PyPI package of the embeddings and training environments on each locked platform.

Names are compared after PEP 503 normalisation. Offline: parses ``pixi.toml``
and ``pixi.lock``; no pixi call, no network, no environment touched.
"""

import pytest

from tests.pixi_manifest_reader import assert_env_declares, assert_env_locks

PIPELINE = "champollion_pipeline"
PIPELINE_PATH = "."
EMBEDDINGS_ENVS = ("embeddings", "training")


def _assert_declares_editable_path(env_name):
    spec = assert_env_declares(env_name, PIPELINE)
    assert isinstance(spec, dict) and spec.get("path") == PIPELINE_PATH, (
        f"{PIPELINE} has no path source {PIPELINE_PATH!r} in the {env_name} environment of pixi.toml: {spec!r}"
    )
    assert spec.get("editable") is True, (
        f"{PIPELINE} is not declared editable in the {env_name} environment of pixi.toml: {spec!r}"
    )


def test_default_env_declares_pipeline_editable_path():
    """REQ-INSTALL-BDRABCZUK-8A0102AE45FB."""
    _assert_declares_editable_path("default")


def test_default_env_locks_pipeline():
    """REQ-INSTALL-BDRABCZUK-A04410834907."""
    assert_env_locks("default", PIPELINE)


@pytest.mark.parametrize("env_name", EMBEDDINGS_ENVS)
def test_embeddings_envs_declare_pipeline_editable_path(env_name):
    """REQ-INSTALL-BDRABCZUK-6BC64CC52D53."""
    _assert_declares_editable_path(env_name)


@pytest.mark.parametrize("env_name", EMBEDDINGS_ENVS)
def test_embeddings_envs_lock_pipeline(env_name):
    """REQ-INSTALL-BDRABCZUK-BCADF53FA826."""
    assert_env_locks(env_name, PIPELINE)
