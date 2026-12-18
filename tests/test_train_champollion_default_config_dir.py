#!/usr/bin/env python3
"""
Omitted --config-dir of train_champollion.py (TASK-CONDA-BDRABCZUK-9B0C436CD368).

User decision 2026-12-18 12:27: train_champollion has no hard-coded data directory default (WIP read
``<P>/data/<dataset>/derivatives/champollion_V1/configs``, origin/conda_cp ``/tmp/data/...``). Without
--config-dir, dataset configs come from the champollion_V1 configs directory alone; configs anywhere else
need the --config-dir value. This supersedes REQ-CFGLOC-BDRABCZUK-A889B01D6E42 (the <P>/data default).

Nothing is written under ``<P>/data`` or ``/tmp/data``: the dataset name is unique to this module,
``exists`` / ``chdir`` / ``execute_command`` are patched, and the built-in champollion_V1 config dir is
redirected to an empty tmp_path.
"""

import os
from unittest.mock import patch

import pytest

from champollion_pipeline import train_champollion
from champollion_pipeline.train_champollion import TrainChampollion

DATASET = "CONDA_NO_DATA_DEFAULT_TEST"
REGION = "cingulate_left"
PIPELINE_ROOT = os.path.abspath(os.path.join(os.path.dirname(train_champollion.__file__), "..", ".."))
# The two data directory defaults train_champollion has had: <P>/data (WIP) and /tmp/data (origin/conda_cp).
FORMER_DATA_DEFAULTS = {"pipeline-data": os.path.join(PIPELINE_ROOT, "data"), "tmp-data": "/tmp/data"}


def _make_script(*extra):
    script = TrainChampollion()
    script.parse_args(["--dataset", DATASET, "--region", REGION, *extra])
    return script


@pytest.mark.unit
class TestOmittedConfigDir:
    """REQ-CONDA-BDRABCZUK-AD637F16325F: omitted --config-dir reads the champollion_V1 configs directory alone."""

    @pytest.mark.parametrize("data_dir", list(FORMER_DATA_DEFAULTS.values()), ids=list(FORMER_DATA_DEFAULTS))
    def test_validation_ignores_configs_under_pipeline_data(self, tmp_path, monkeypatch, data_dir):
        monkeypatch.setattr(train_champollion, "_CONTRASTIVE_DIR", str(tmp_path / "builtin_missing"))
        configs_root = os.path.join(data_dir, DATASET, "derivatives", "champollion_V1", "configs")
        default_yaml = os.path.join(configs_root, "dataset", DATASET, f"{REGION}.yaml")
        monkeypatch.setattr(train_champollion, "exists", lambda p: os.path.abspath(p) == default_yaml)

        with pytest.raises(FileNotFoundError, match="--config-dir"):
            _make_script()._validate_inputs()

    def test_train_command_adds_no_config_search_path(self, tmp_path):
        captured = {}

        def fake_execute(cmd, shell=False):
            captured["cmd"] = cmd
            return 0

        script = _make_script("--output_dir", str(tmp_path / "models"))
        script.execute_command = fake_execute
        with patch.object(train_champollion.os, "chdir"):
            script._run_training(str(tmp_path))

        cmd = captured["cmd"]
        assert not [part for part in cmd if str(part).startswith("hydra.searchpath=")], cmd
        assert "--config-path" not in cmd, cmd
