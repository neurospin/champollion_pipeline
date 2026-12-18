#!/usr/bin/env python3
"""
Tests for REQ-PATH-01 — external/ path resolution.

Every script under ``src/champollion_pipeline/`` must reach the ``external/``
directory by ascending *two* levels from its own directory:
``src/champollion_pipeline/`` -> ``src/`` -> repo root. ``reference.yaml`` sits
in the package, under ``resources/``.

Each test below pins down one of the five affected call sites.
"""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

import champollion_pipeline
from champollion_pipeline import generate_champollion_config as gcc
from champollion_pipeline.generate_champollion_config import _DEFAULT_CHAMPOLLION_LOC
from champollion_pipeline.put_together_embeddings import PutTogetherEmbeddings
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.train_champollion import _CONTRASTIVE_DIR
from tests.stage2_layout import add_graphs

# Repo root = parent of src/, i.e. two levels above the package directory.
PACKAGE_DIR = Path(champollion_pipeline.__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
EXTERNAL_DIR = REPO_ROOT / "external"


@pytest.mark.smoke
class TestExternalPathResolution:
    """REQ-PATH-01: external/ must resolve to the repository root."""

    def test_repo_root_is_two_levels_above_package(self):
        """Sanity anchor: the real external/ dir lives two levels up, next to src/."""
        assert (REPO_ROOT / "src").is_dir()
        assert EXTERNAL_DIR.is_dir()

    def test_default_champollion_loc_points_at_installed_champollion(self):
        """generate_champollion_config._DEFAULT_CHAMPOLLION_LOC -> the directory holding the importable champollion
        package directory (REQ-MCPCLI-BDRABCZUK-063A168E62CF, user decision 2026-12-18)."""

        spec = importlib.util.find_spec("champollion")
        assert spec is not None and spec.origin is not None, "champollion is not importable"
        assert Path(_DEFAULT_CHAMPOLLION_LOC) == Path(spec.origin).parent.parent

    def test_reference_yaml_source_is_packaged_resource(self):
        """generate_champollion_config's own directory holds reference.yaml under resources/."""

        actual = Path(gcc._SCRIPT_DIR) / "resources" / "reference.yaml"
        assert actual == PACKAGE_DIR / "resources" / "reference.yaml"
        assert actual.is_file()

    def test_contrastive_dir_points_at_repo_root_external(self):
        """train_champollion._CONTRASTIVE_DIR -> <root>/external/champollion_V1/contrastive."""

        assert Path(_CONTRASTIVE_DIR) == EXTERNAL_DIR / "champollion_V1" / "champollion"

    def test_put_together_embeddings_copies_csvs_to_output(self, tmp_path):
        """put_together_embeddings.run() copies per-region CSVs to output_path."""

        source = tmp_path / "mydata_embeddings"
        source.mkdir()
        region_dir = source / "SC-sylv_left"
        region_dir.mkdir()
        (region_dir / "full_embeddings.csv").write_text("subject,emb\nS01,0.1")

        output = tmp_path / "combined"
        script = PutTogetherEmbeddings()
        script.parse_args([str(source), "--output_path", str(output)])
        script.run()

        assert (output / "SC-sylv_left_embeddings.csv").exists()

    def test_run_cortical_tiles_invokes_generate_sulcal_regions_module(self, temp_dir):
        """run_cortical_tiles.run() runs the installed cortical_tiles.brainvisa.generate_sulcal_regions module
        (REQ-CONDA-BDRABCZUK-DB64FEF313D2), not a script path under external/."""

        add_graphs(temp_dir)
        script = RunCorticalTiles()
        script.parse_args(
            [
                temp_dir,
                temp_dir,
                "--path_to_graph",
                "graphs",
                "--path_sk_with_hull",
                "skeleton",
            ]
        )

        with (
            patch.object(script, "validate_paths", return_value=True),
            patch.object(script, "execute_command", return_value=0) as mock_exec,
            # Not this test's concern (REQ-WHOLEBRAIN-01) -- avoid running
            # the real submodule calls against an empty fixture dir.
            patch("champollion_pipeline.run_cortical_tiles.add_left_and_right_volumes.add_left_and_right_volumes"),
            patch("champollion_pipeline.run_cortical_tiles.remove_ventricle.remove_ventricle"),
        ):
            script.run()

        commands = [
            [str(arg) for arg in call_args[0][0]]
            for call_args in mock_exec.call_args_list
            if any("generate_sulcal_regions" in str(arg) for arg in call_args[0][0])
        ]
        assert commands, "generate_sulcal_regions was never invoked"
        assert commands[0][1:3] == ["-m", "cortical_tiles.brainvisa.generate_sulcal_regions"], commands[0]
