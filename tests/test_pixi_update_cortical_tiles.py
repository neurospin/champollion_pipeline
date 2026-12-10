"""Tests for DEF-UPDATE-BDRABCZUK-F09DC3ADD63F: ``pixi run update`` also updates cortical_tiles.

In the default environment pixi resolves ``update`` from ``[feature.embeddings.tasks]``,
which overrides the shared ``[tasks] update``. That task must, after the merge of the
upstream pipeline commit, check out both submodules at their recorded gitlinks and
reinstall cortical_tiles editable.
"""

from pathlib import Path

import pytest
import tomllib

PIXI_TOML = Path(__file__).resolve().parents[1] / "pixi.toml"

CHAMPOLLION_SUBMODULE = "external/champollion_V1"
CORTICAL_TILES_SUBMODULE = "external/cortical_tiles"


@pytest.fixture(scope="module")
def pixi_config() -> dict:
    with PIXI_TOML.open("rb") as handle:
        return tomllib.load(handle)


def _resolved_update(config: dict, environment: str) -> str:
    """The shell text of ``update`` as pixi resolves it for an environment.

    A feature of the environment that defines ``update`` wins over the shared ``[tasks]``.
    A task made only of ``depends-on`` is flattened, dependencies first.
    """
    env = config["environments"][environment]
    features = list(env["features"])
    if not env.get("no-default-feature", False):
        features.insert(0, "default")

    def lookup(name: str):
        for feature in reversed(features):
            tasks = config.get("feature", {}).get(feature, {}).get("tasks", {})
            if name in tasks:
                return tasks[name]
        return config["tasks"][name]

    def flatten(name: str) -> str:
        task = lookup(name)
        if isinstance(task, str):
            return task
        deps = [dep["task"] if isinstance(dep, dict) else dep for dep in task.get("depends-on", [])]
        return "\n".join([*(flatten(dep) for dep in deps), task.get("cmd", "")])

    return flatten("update")


def _position(text: str, needle: str) -> int:
    assert needle in text, f"the default environment's 'update' never runs {needle!r}"
    return text.index(needle)


@pytest.mark.parametrize("environment", ["default", "embeddings"])
class TestUpdateRefreshesCorticalTiles:
    def test_both_submodules_update_after_the_merge(self, pixi_config, environment):
        text = _resolved_update(pixi_config, environment)
        merge = _position(text, "git merge")
        champollion = _position(text, f"git submodule update --init --force {CHAMPOLLION_SUBMODULE}")
        cortical = _position(text, f"git submodule update --init --force {CORTICAL_TILES_SUBMODULE}")
        assert merge < champollion, "champollion_V1 is updated before the merge: it would get the old gitlink"
        assert merge < cortical, "cortical_tiles is updated before the merge: it would get the old gitlink"

    def test_cortical_tiles_is_reinstalled_editable_after_its_update(self, pixi_config, environment):
        text = _resolved_update(pixi_config, environment)
        cortical = _position(text, f"git submodule update --init --force {CORTICAL_TILES_SUBMODULE}")
        install = _position(text, f"pip install -e {CORTICAL_TILES_SUBMODULE}")
        assert cortical < install, "cortical_tiles is reinstalled before it is checked out at its gitlink"
