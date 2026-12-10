#!/usr/bin/env python3
"""
Unit tests for the rendering helpers and run-step dispatch of
generate_snapshots.py.

Anatomist, PyAIMS and deep_folding are patched as module attributes of snapshot_types.brainvisa_imports,
so no BrainVISA install, X display or GPU is needed.  The UMAP plots are
rendered for real through matplotlib's Agg backend using tiny synthetic
coordinate arrays and a stubbed UMAP model.

Messages are asserted as champollion_pipeline log records through pipeline_caplog
(TASK-LOGGING-BDRABCZUK-C116B9DAE13C, REQ-LOGGING-BDRABCZUK-* named per test).
"""

import json
import logging
import os
import os.path as osp
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from champollion_pipeline import generate_snapshots as gs
from champollion_pipeline.generate_snapshots import (
    GenerateSnapshots,
    find_completed_regions,
    find_sulcal_graphs,
    find_white_mesh,
    generate_sulcal_graph_snapshot,
    generate_tiles_snapshot,
    generate_umap_snapshot,
    list_acquisitions,
)
from champollion_pipeline.snapshot_types import brainvisa_imports
from champollion_pipeline.snapshot_types import tiles as tiles_module
from champollion_pipeline.snapshot_types.umap import _parse_embedding_csv_name
from tests.log_assertions import LOG, OUTPUT
from tests.test_generate_snapshots import _morphologist_subject

_MODULE_ATTRS = {"anatomist.headless": "ana", "cortical_tiles.config": "config", "soma.aims": "aims"}


def _as_module_attrs(modules):
    """generate_snapshots attribute -> mock, for the guarded BrainVISA modules present in ``modules``."""
    return {attr: modules[key] for key, attr in _MODULE_ATTRS.items() if key in modules}


def anatomist_modules(anatomist_instance):
    """sys.modules entries providing a mocked anatomist.headless."""
    headless = MagicMock()
    headless.Anatomist.return_value = anatomist_instance
    package = MagicMock()
    package.headless = headless
    return {"anatomist": package, "anatomist.headless": headless}


def _records_at(capture, level, text):
    """Captured champollion_pipeline records at ``level`` whose message contains ``text``."""
    return [r for r in capture.records if r.levelno == level and text in r.getMessage()]


def make_script(argv):
    """Return a GenerateSnapshots with parsed arguments."""
    script = GenerateSnapshots()
    script.parse_args(argv)
    return script


class TestListAcquisitions:
    """Test list_acquisitions."""

    def test_returns_empty_when_no_t1mri_dir(self, tmp_path):
        assert list_acquisitions(str(tmp_path)) == []

    def test_lists_acquisitions_containing_graphs(self, tmp_path):
        for acq in ("wk30", "wk40"):
            d = tmp_path / "t1mri" / acq / "default_analysis" / "folds"
            d.mkdir(parents=True)
            (d / "Lsulci_sub01.arg").touch()
        assert list_acquisitions(str(tmp_path)) == ["wk30", "wk40"]

    def test_acquisitions_without_graphs_are_excluded(self, tmp_path):
        good = tmp_path / "t1mri" / "wk30" / "folds"
        good.mkdir(parents=True)
        (good / "Lsulci_sub01.arg").touch()
        (tmp_path / "t1mri" / "wk40").mkdir(parents=True)
        assert list_acquisitions(str(tmp_path)) == ["wk30"]

    def test_unrelated_arg_files_do_not_count(self, tmp_path):
        # The acquisition only counts when a graph file is named for a sulcal
        # or folds graph; any other .arg product must be ignored.
        d = tmp_path / "t1mri" / "wk30"
        d.mkdir(parents=True)
        (d / "other.arg").touch()
        assert list_acquisitions(str(tmp_path)) == []

    def test_files_directly_under_t1mri_are_skipped(self, tmp_path):
        (tmp_path / "t1mri").mkdir()
        (tmp_path / "t1mri" / "stray.txt").write_text("x")
        assert list_acquisitions(str(tmp_path)) == []

    def test_result_is_sorted(self, tmp_path):
        for acq in ("zz", "aa"):
            d = tmp_path / "t1mri" / acq
            d.mkdir(parents=True)
            (d / "Lfolds.arg").touch()
        assert list_acquisitions(str(tmp_path)) == ["aa", "zz"]


class TestFindSulcalGraphsSubjectLookup:
    """Test the subject / acquisition filtering branches of find_sulcal_graphs."""

    def test_subject_found_via_recursive_search(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-BA8FC0099CBC: the folder found by search is logged at LOG on the sulcal logger."""
        nested = tmp_path / "cohort" / "sub_0001" / "folds"
        nested.mkdir(parents=True)
        (nested / "Lsulci.arg").touch()
        graphs = find_sulcal_graphs(str(tmp_path), subject="sub_0001")
        assert len(graphs) == 1
        record = pipeline_caplog.assert_logged(LOG, str(tmp_path / "cohort" / "sub_0001"))
        assert record.name == "champollion_pipeline.snapshot_types.sulcal"

    def test_missing_subject_returns_empty_list(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-5BA7E108B378: a subject with no folder is logged at WARNING on the sulcal logger."""
        graphs = find_sulcal_graphs(str(tmp_path), subject="sub_9999")
        assert graphs == []
        record = pipeline_caplog.assert_logged(logging.WARNING, "sub_9999")
        assert record.name == "champollion_pipeline.snapshot_types.sulcal"

    def test_acquisition_filter_keeps_only_matching_graphs(self, tmp_path):
        for acq in ("wk30", "wk40"):
            d = tmp_path / "sub_0001" / "t1mri" / acq / "folds"
            d.mkdir(parents=True)
            (d / "Lsulci.arg").touch()
        graphs = find_sulcal_graphs(str(tmp_path), subject="sub_0001", acquisition="wk30")
        assert len(graphs) == 1
        assert "/wk30/" in graphs[0]


LEFT = {"hemisphere": "L", "subject": "sub01"}
RIGHT = {"hemisphere": "R", "subject": "sub01"}


def _graph_beside_meshes(analysis, mesh_names, graph_name):
    """Create the mesh files of ``analysis``/segmentation/mesh and the graph ``analysis``/folds/<graph_name>."""
    mesh_dir = analysis / "segmentation" / "mesh"
    mesh_dir.mkdir(parents=True)
    for name in mesh_names:
        (mesh_dir / name).touch()
    graph = analysis / "folds" / graph_name
    graph.parent.mkdir(parents=True)
    graph.touch()
    return str(graph)


class TestFindWhiteMesh:
    """Test find_white_mesh: nearest folder above the graph holding a mesh, within the subject folder."""

    def test_returns_none_without_any_mesh(self, tmp_path):
        assert find_white_mesh(str(tmp_path / "sub01" / "b" / "Lsulci.arg"), LEFT) is None

    def test_mesh_beside_the_folds_folder_is_found(self, tmp_path):
        analysis = tmp_path / "sub01" / "t1mri" / "default_acquisition" / "0"
        graph = _graph_beside_meshes(analysis, ["sub01_Lwhite.gii"], "Lsulci.arg")
        assert find_white_mesh(graph, LEFT).endswith("sub01_Lwhite.gii")

    def test_right_hemisphere_mesh_is_selected(self, tmp_path):
        analysis = tmp_path / "sub01" / "default_analysis"
        graph = _graph_beside_meshes(analysis, ["sub01_Lwhite.gii", "sub01_Rwhite.gii"], "Rsulci.arg")
        assert find_white_mesh(graph, RIGHT).endswith("_Rwhite.gii")

    def test_returns_none_when_no_matching_mesh_file(self, tmp_path):
        graph = _graph_beside_meshes(tmp_path / "sub01" / "default_analysis", [], "Lsulci.arg")
        assert find_white_mesh(graph, LEFT) is None


class TestFindCompletedRegions:
    """Test find_completed_regions."""

    def test_non_directory_entries_are_skipped(self, tmp_path):
        (tmp_path / "stray.txt").write_text("x")
        assert find_completed_regions(str(tmp_path)) == {"left": [], "right": []}

    def test_region_without_mask_dir_is_skipped(self, tmp_path):
        (tmp_path / "S.Or.").mkdir()
        assert find_completed_regions(str(tmp_path)) == {"left": [], "right": []}

    def test_both_hemispheres_are_detected(self, tmp_path):
        mask = tmp_path / "S.Or." / "mask"
        mask.mkdir(parents=True)
        (mask / "Lmask_skeleton.nii.gz").touch()
        (mask / "Rmask_skeleton.nii.gz").touch()
        assert find_completed_regions(str(tmp_path)) == {"left": ["S.Or."], "right": ["S.Or."]}


class TestParseEmbeddingCsvName:
    """Test _parse_embedding_csv_name."""

    def test_non_embedding_filename_is_rejected(self):
        assert _parse_embedding_csv_name("results.csv") == (None, None)

    def test_old_naming_convention(self):
        assert _parse_embedding_csv_name("SOr_left_123_embeddings.csv") == ("SOr", "left")

    def test_new_naming_convention(self):
        region, hemi = _parse_embedding_csv_name("_FColl--right--modelA_embeddings.csv")
        assert (region, hemi) == ("FColl", "right")

    def test_unparseable_name_returns_none(self):
        assert _parse_embedding_csv_name("weird_embeddings.csv") == (None, None)


class TestGenerateSulcalGraphSnapshot:
    """Test generate_sulcal_graph_snapshot with a mocked Anatomist."""

    def _anatomist(self):
        a = MagicMock()
        a.createWindow.return_value = MagicMock()
        return a

    def test_returns_output_path_and_saves_image(self, tmp_path):
        a = self._anatomist()
        out = tmp_path / "snap.png"
        with patch.multiple(brainvisa_imports, **_as_module_attrs(anatomist_modules(a))):
            result = generate_sulcal_graph_snapshot("/graph.arg", str(out))
        assert result == str(out)
        a.createWindow.return_value.snapshotImage.return_value.save.assert_called_once_with(str(out))

    def test_default_quaternion_is_the_left_side_view(self, tmp_path):
        a = self._anatomist()
        with patch.multiple(brainvisa_imports, **_as_module_attrs(anatomist_modules(a))):
            generate_sulcal_graph_snapshot("/graph.arg", str(tmp_path / "s.png"))
        win = a.createWindow.return_value
        assert win.camera.call_args.kwargs["view_quaternion"] == (0.5, 0.5, 0.5, 0.5)

    def test_explicit_quaternion_is_used(self, tmp_path):
        a = self._anatomist()
        with patch.multiple(brainvisa_imports, **_as_module_attrs(anatomist_modules(a))):
            generate_sulcal_graph_snapshot("/graph.arg", str(tmp_path / "s.png"), view_quaternion=(1, 0, 0, 0))
        assert a.createWindow.return_value.camera.call_args.kwargs["view_quaternion"] == (1, 0, 0, 0)

    def test_existing_mesh_is_added_as_transparent_surface(self, tmp_path):
        a = self._anatomist()
        mesh = tmp_path / "Lwhite.gii"
        mesh.touch()
        with patch.multiple(brainvisa_imports, **_as_module_attrs(anatomist_modules(a))):
            generate_sulcal_graph_snapshot("/graph.arg", str(tmp_path / "s.png"), mesh_path=str(mesh))
        assert a.loadObject.call_count == 2
        a.loadObject.return_value.setMaterial.assert_called_with(diffuse=[0.8, 0.8, 0.8, 0.37])

    def test_missing_mesh_is_ignored(self, tmp_path):
        a = self._anatomist()
        with patch.multiple(brainvisa_imports, **_as_module_attrs(anatomist_modules(a))):
            generate_sulcal_graph_snapshot("/graph.arg", str(tmp_path / "s.png"), mesh_path=str(tmp_path / "nope.gii"))
        assert a.loadObject.call_count == 1

    def test_existing_anatomist_instance_is_reused(self, tmp_path):
        a = self._anatomist()
        modules = anatomist_modules(MagicMock())
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            generate_sulcal_graph_snapshot("/graph.arg", str(tmp_path / "s.png"), a=a)
        modules["anatomist.headless"].Anatomist.assert_not_called()
        a.createWindow.assert_called_once()

    def test_saved_image_is_logged_at_output(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-E613DEDBD610: the saved sulcal snapshot path is logged at OUTPUT."""
        a = self._anatomist()
        out = tmp_path / "snap.png"
        with patch.multiple(brainvisa_imports, **_as_module_attrs(anatomist_modules(a))):
            generate_sulcal_graph_snapshot("/graph.arg", str(out))
        record = pipeline_caplog.assert_logged(OUTPUT, str(out))
        assert record.name == "champollion_pipeline.snapshot_types.sulcal"

    def test_objects_and_windows_are_released(self, tmp_path):
        a = self._anatomist()
        with patch.multiple(brainvisa_imports, **_as_module_attrs(anatomist_modules(a))):
            generate_sulcal_graph_snapshot("/graph.arg", str(tmp_path / "s.png"))
        a.removeObjects.assert_called_once()
        a.closeWindows.assert_called_once()
        a.deleteObjects.assert_called_once()


class TestGenerateTilesSnapshot:
    """Test generate_tiles_snapshot with mocked Anatomist / PyAIMS / deep_folding."""

    @pytest.fixture
    def env(self, tmp_path):
        """Return (modules, anatomist_mock, data_root) with graphs and meshes on disk."""
        a = MagicMock()
        a.createWindow.return_value = MagicMock()

        data_root = tmp_path / "champollion_data"
        meshes = data_root / "mask" / "2mm" / "regions" / "meshes"
        meshes.mkdir(parents=True)
        (meshes / "Lregions_model_1.arg").touch()
        (meshes / "Rregions_model_1.arg").touch()

        icbm = tmp_path / "icbm"
        icbm.mkdir()
        (icbm / "mni_icbm152_nlin_asym_09c_Lhemi.gii").touch()
        (icbm / "mni_icbm152_nlin_asym_09c_Rhemi.gii").touch()

        aims = MagicMock()
        aims.carto.Paths.findResourceFile.side_effect = lambda *args, **kwargs: (  # noqa: V101
            str(icbm) if "icbm152" in args[0] else "/nomenclature.hie"
        )

        config_mod = MagicMock()
        config_mod.config.return_value.get_champollion_data_root_dir.return_value = str(data_root)
        cortical_tiles = MagicMock()
        cortical_tiles.config = config_mod

        modules = anatomist_modules(a)
        modules.update(
            {
                "cortical_tiles": cortical_tiles,
                "cortical_tiles.config": config_mod,
                "soma": MagicMock(aims=aims),
                "soma.aims": aims,
            }
        )
        return modules, a, data_root, icbm

    def _crops(self, tmp_path, hemis=("L", "R"), region="S.Or."):
        crops = tmp_path / "crops"
        mask = crops / region / "mask"
        mask.mkdir(parents=True)
        for prefix in hemis:
            (mask / f"{prefix}mask_skeleton.nii.gz").touch()
        return crops

    def test_no_completed_regions_returns_empty(self, tmp_path, env, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-E9FFBED8BA55: an empty crops directory is logged at WARNING on the tiles logger."""
        modules, _, _, _ = env
        crops = tmp_path / "empty_crops"
        crops.mkdir()
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            assert generate_tiles_snapshot(str(crops), str(tmp_path / "t.png")) == []
        record = pipeline_caplog.assert_logged(logging.WARNING, "No completed regions found")
        assert record.name == "champollion_pipeline.snapshot_types.tiles"

    def test_saved_images_are_logged_at_output(self, tmp_path, env, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-E613DEDBD610: each saved tiles snapshot path is logged at OUTPUT."""
        modules, _, data_root, _ = env
        crops = self._crops(tmp_path)
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(
                str(crops), str(tmp_path / "tiles.png"), champollion_data_root=str(data_root)
            )
        assert len(snaps) == 2
        for snap in snaps:
            record = pipeline_caplog.assert_logged(OUTPUT, snap)
            assert record.name == "champollion_pipeline.snapshot_types.tiles"

    def test_hemisphere_region_count_is_logged_at_log(self, tmp_path, env, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-F5BB3D5DAA66: the hemisphere name and its completed region count are logged at LOG."""
        modules, _, data_root, _ = env
        crops = self._crops(tmp_path, hemis=("L",))
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            generate_tiles_snapshot(str(crops), str(tmp_path / "tiles.png"), champollion_data_root=str(data_root))
        record = pipeline_caplog.assert_logged(LOG, "left: 1 region(s)")
        assert record.name == "champollion_pipeline.snapshot_types.tiles"

    def test_one_snapshot_per_hemisphere(self, tmp_path, env):
        modules, _, data_root, _ = env
        crops = self._crops(tmp_path)
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(
                str(crops), str(tmp_path / "tiles.png"), champollion_data_root=str(data_root)
            )
        assert snaps == [str(tmp_path / "tiles_left.png"), str(tmp_path / "tiles_right.png")]

    def test_single_hemisphere_produces_one_snapshot(self, tmp_path, env):
        modules, _, data_root, _ = env
        crops = self._crops(tmp_path, hemis=("L",))
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(
                str(crops), str(tmp_path / "tiles.png"), champollion_data_root=str(data_root)
            )
        assert snaps == [str(tmp_path / "tiles_left.png")]

    def test_data_root_falls_back_to_cortical_tiles_config(self, tmp_path, env):
        modules, _, _, _ = env
        crops = self._crops(tmp_path)
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(str(crops), str(tmp_path / "tiles.png"))
        assert len(snaps) == 2
        modules["cortical_tiles.config"].config.assert_called()

    def test_explicit_data_root_overrides_cortical_tiles_config(self, tmp_path, env):
        """REQ-CLEANUP-BOILERPLATE-01 — pins the truthy branch of the `root` if/else.

        Every other test passing `champollion_data_root` passes the same path the
        mocked cortical_tiles config returns, so a rewrite that ignored the explicit
        argument would go unnoticed. Here the config points at an empty directory
        with no region graphs; only the explicit root has them.
        """
        modules, _, data_root, _ = env
        decoy_root = tmp_path / "decoy_config_root"
        decoy_root.mkdir()
        cfg = modules["cortical_tiles.config"].config.return_value
        cfg.get_champollion_data_root_dir.return_value = str(decoy_root)
        crops = self._crops(tmp_path)
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(
                str(crops), str(tmp_path / "tiles.png"), champollion_data_root=str(data_root)
            )
        assert snaps == [str(tmp_path / "tiles_left.png"), str(tmp_path / "tiles_right.png")]
        cfg.get_champollion_data_root_dir.assert_not_called()

    def test_missing_region_graph_is_reported_and_skipped(self, tmp_path, env, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-047543C19136: one WARNING record per missing graph holds its path and the hint."""
        modules, _, data_root, _ = env
        crops = self._crops(tmp_path, hemis=("L",))
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(
                str(crops), str(tmp_path / "tiles.png"), level=3, champollion_data_root=str(data_root)
            )
        assert snaps == []
        graph = str(data_root / "mask" / "2mm" / "regions" / "meshes" / "Lregions_model_3.arg")
        naming = _records_at(pipeline_caplog, logging.WARNING, graph)
        assert len(naming) == 1
        assert "--champollion-data-root" in naming[0].getMessage()
        assert naming[0].name == "champollion_pipeline.snapshot_types.tiles"

    def test_missing_icbm_mesh_is_reported_and_skipped(self, tmp_path, env, pipeline_caplog):
        modules, _, data_root, icbm = env
        for gii in icbm.glob("*.gii"):
            gii.unlink()
        crops = self._crops(tmp_path)
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(
                str(crops), str(tmp_path / "tiles.png"), champollion_data_root=str(data_root)
            )
        assert snaps == []
        mesh = str(icbm / "mni_icbm152_nlin_asym_09c_Lhemi.gii")
        record = pipeline_caplog.assert_logged(logging.WARNING, mesh)
        assert record.name == "champollion_pipeline.snapshot_types.tiles"

    @staticmethod
    def _fail_icbm_lookup(modules):
        """Make the BrainVISA resource lookup return None for the ICBM152 mesh dir."""
        modules["soma.aims"].carto.Paths.findResourceFile.side_effect = (  # noqa: V101
            lambda *args, **kwargs: None if "icbm152" in args[0] else "/nomenclature.hie"
        )

    def test_fallback_meshes_loaded_when_resource_lookup_fails(self, tmp_path, env, monkeypatch):
        """REQ-MESHFALLBACK-01 — fallback dir is used, independent of the host filesystem.

        ICBM_MESH_DIR_FALLBACK is redirected to a tmp_path directory holding both
        hemisphere meshes, so the outcome no longer depends on /neurospin being mounted.
        """
        modules, a, data_root, _ = env
        self._fail_icbm_lookup(modules)
        fallback = tmp_path / "fallback_mesh"
        fallback.mkdir()
        for side in ("L", "R"):
            (fallback / f"mni_icbm152_nlin_asym_09c_{side}hemi.gii").touch()
        monkeypatch.setattr(tiles_module, "ICBM_MESH_DIR_FALLBACK", str(fallback))
        crops = self._crops(tmp_path)
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(
                str(crops), str(tmp_path / "tiles.png"), champollion_data_root=str(data_root)
            )
        assert snaps == [str(tmp_path / "tiles_left.png"), str(tmp_path / "tiles_right.png")]
        loaded = [c.args[0] for c in a.loadObject.call_args_list]
        for side in ("L", "R"):
            assert osp.join(str(fallback), f"mni_icbm152_nlin_asym_09c_{side}hemi.gii") in loaded

    def test_missing_fallback_mesh_reported_with_fallback_path(self, tmp_path, env, monkeypatch, pipeline_caplog):
        """REQ-MESHFALLBACK-02 — absent fallback mesh is reported with its path and skipped.

        ICBM_MESH_DIR_FALLBACK is redirected to a tmp_path directory that does not
        exist, so the outcome no longer depends on /neurospin being unmounted.
        """
        modules, _, data_root, _ = env
        self._fail_icbm_lookup(modules)
        fallback = tmp_path / "absent_fallback_mesh"
        monkeypatch.setattr(tiles_module, "ICBM_MESH_DIR_FALLBACK", str(fallback))
        crops = self._crops(tmp_path, hemis=("L",))
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(
                str(crops), str(tmp_path / "tiles.png"), champollion_data_root=str(data_root)
            )
        assert snaps == []
        expected = osp.join(str(fallback), "mni_icbm152_nlin_asym_09c_Lhemi.gii")
        pipeline_caplog.assert_logged(logging.WARNING, f"ICBM mesh not found: {expected}")

    def test_extension_defaults_to_png(self, tmp_path, env):
        modules, _, data_root, _ = env
        crops = self._crops(tmp_path, hemis=("L",))
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            snaps = generate_tiles_snapshot(str(crops), str(tmp_path / "tiles"), champollion_data_root=str(data_root))
        assert snaps == [str(tmp_path / "tiles_left.png")]

    def test_nomenclature_object_is_released(self, tmp_path, env):
        modules, a, data_root, _ = env
        crops = self._crops(tmp_path, hemis=("L",))
        with patch.multiple(brainvisa_imports, **_as_module_attrs(modules)):
            generate_tiles_snapshot(str(crops), str(tmp_path / "tiles.png"), champollion_data_root=str(data_root))
        assert a.deleteObjects.call_args.args[0] == [a.toAObject.return_value]


@pytest.fixture
def umap_inputs(tmp_path):
    """Build an embeddings CSV plus matching UMAP model/coords artefacts."""
    embeddings = tmp_path / "embeddings"
    embeddings.mkdir()
    (embeddings / "SOr_left_001_embeddings.csv").write_text("ID,f0,f1\nsub01,0.1,0.2\n")

    reference = tmp_path / "reference_data"
    reference.mkdir()
    (reference / "umap_SOr_left.pkl").touch()
    np.save(reference / "umap_SOr_left_coords.npy", np.zeros((5, 2), dtype=np.float32))
    return embeddings, reference


class TestGenerateUmapSnapshot:
    """Test generate_umap_snapshot (rendered through matplotlib's Agg backend)."""

    def _model(self):
        model = MagicMock()
        model.transform.return_value = np.array([[0.5, 0.5]], dtype=np.float32)
        return model

    def test_no_pairs_returns_empty(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-9A5ED04F7B36: no embeddings CSV is logged at WARNING with the directory."""
        embeddings = tmp_path / "embeddings"
        embeddings.mkdir()
        result = generate_umap_snapshot(str(embeddings), str(tmp_path), str(tmp_path / "u.png"))
        assert result == []
        record = pipeline_caplog.assert_logged(logging.WARNING, str(embeddings))
        assert record.name == "champollion_pipeline.snapshot_types.umap"

    def test_csv_count_is_logged_at_log(self, tmp_path, umap_inputs, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-759009D611AA: the number of embeddings CSV files found is logged at LOG."""
        embeddings, reference = umap_inputs
        with patch("joblib.load", return_value=self._model()):
            generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "umap.png"))
        record = pipeline_caplog.assert_logged(LOG, "Found 1 embedding CSV file(s)")
        assert record.name == "champollion_pipeline.snapshot_types.umap"

    def test_reference_point_count_is_logged_at_log(self, tmp_path, umap_inputs, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-0140144B35E1: the number of loaded reference points is logged at LOG."""
        embeddings, reference = umap_inputs
        with patch("joblib.load", return_value=self._model()):
            generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "umap.png"))
        record = pipeline_caplog.assert_logged(LOG, "Loaded 5 reference points")
        assert record.name == "champollion_pipeline.snapshot_types.umap"

    def test_region_without_kept_subject_is_logged_at_log(self, tmp_path, umap_inputs, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-146AEFAEDA2B: a region with no kept subject is logged at LOG with its name."""
        embeddings, reference = umap_inputs
        with patch("joblib.load", return_value=self._model()):
            snaps = generate_umap_snapshot(
                str(embeddings), str(reference), str(tmp_path / "umap.png"), exclude_ids=frozenset({"sub01"})
            )
        assert snaps == []
        record = pipeline_caplog.assert_logged(LOG, "[SOr left] No kept subject")
        assert record.name == "champollion_pipeline.snapshot_types.umap"

    def test_projected_subject_count_is_logged_at_log(self, tmp_path, umap_inputs, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-35CF9D87AC02: the number of projected subjects is logged at LOG."""
        embeddings, reference = umap_inputs
        with patch("joblib.load", return_value=self._model()):
            generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "umap.png"))
        record = pipeline_caplog.assert_logged(LOG, "Projected 1 new subject(s)")
        assert record.name == "champollion_pipeline.snapshot_types.umap"

    def test_saved_plot_is_logged_at_output(self, tmp_path, umap_inputs, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-E613DEDBD610: the saved UMAP plot path is logged at OUTPUT."""
        embeddings, reference = umap_inputs
        with patch("joblib.load", return_value=self._model()):
            snaps = generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "umap.png"))
        record = pipeline_caplog.assert_logged(OUTPUT, snaps[0])
        assert record.name == "champollion_pipeline.snapshot_types.umap"

    def test_plot_is_written_per_region(self, tmp_path, umap_inputs):
        embeddings, reference = umap_inputs
        with patch("joblib.load", return_value=self._model()):
            snaps = generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "umap.png"))
        assert snaps == [str(tmp_path / "umap_SOr_left.png")]
        assert osp.exists(snaps[0])

    def test_extension_defaults_to_png(self, tmp_path, umap_inputs):
        embeddings, reference = umap_inputs
        with patch("joblib.load", return_value=self._model()):
            snaps = generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "umap"))
        assert snaps == [str(tmp_path / "umap_SOr_left.png")]

    def test_id_column_is_dropped_before_projection(self, tmp_path, umap_inputs):
        embeddings, reference = umap_inputs
        model = self._model()
        with patch("joblib.load", return_value=model):
            generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "umap.png"))
        assert model.transform.call_args.args[0].shape == (1, 2)

    @staticmethod
    def _unmatched_inputs(tmp_path):
        """Embeddings dir with one SOr left CSV and an empty reference dir."""
        embeddings = tmp_path / "embeddings"
        embeddings.mkdir()
        (embeddings / "SOr_left_001_embeddings.csv").write_text("ID,f0\nsub01,0.1\n")
        reference = tmp_path / "reference_data"
        reference.mkdir()
        return embeddings, reference

    def test_unmatched_pairs_are_reported(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-18FBC90E0370: a CSV without UMAP model is logged at LOG (the input QC warns)."""
        embeddings, reference = self._unmatched_inputs(tmp_path)
        assert generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "u.png")) == []
        record = pipeline_caplog.assert_logged(LOG, "UMAP model not found for SOr left")
        assert record.name == "champollion_pipeline.snapshot_types.umap"

    def test_no_matching_pair_is_logged_at_warning(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-3E5F3DA565EA: no (CSV, model) pair is logged at WARNING."""
        embeddings, reference = self._unmatched_inputs(tmp_path)
        assert generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "u.png")) == []
        record = pipeline_caplog.assert_logged(logging.WARNING, "No matching (embedding CSV, UMAP model) pairs found")
        assert record.name == "champollion_pipeline.snapshot_types.umap"

    def test_region_filter_excludes_other_regions(self, tmp_path, umap_inputs):
        embeddings, reference = umap_inputs
        with patch("joblib.load", return_value=self._model()):
            snaps = generate_umap_snapshot(str(embeddings), str(reference), str(tmp_path / "u.png"), regions=["Other"])
        assert snaps == []

    def test_unrecognized_filename_is_reported(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-184B32F80D61: a CSV name with no region and hemisphere is logged at WARNING."""
        embeddings = tmp_path / "embeddings"
        embeddings.mkdir()
        (embeddings / "weird_embeddings.csv").write_text("ID\n")
        generate_umap_snapshot(str(embeddings), str(tmp_path), str(tmp_path / "u.png"))
        record = pipeline_caplog.assert_logged(logging.WARNING, "weird_embeddings.csv")
        assert record.name == "champollion_pipeline.snapshot_types.umap"


class TestRunSulcalStep:
    """Test GenerateSnapshots._run_sulcal."""

    def _script(self, tmp_path, extra=None):
        return make_script(["--output_dir", str(tmp_path / "out")] + (extra or []))

    def test_no_morphologist_dir_returns_empty(self, tmp_path):
        assert self._script(tmp_path)._run_sulcal((800, 600)) == []

    def test_missing_morphologist_dir_is_reported(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-811484BFA9BB: an absent --morphologist_dir is logged at WARNING with its path."""
        script = self._script(tmp_path, ["--morphologist_dir", str(tmp_path / "nope")])
        assert script._run_sulcal((800, 600)) == []
        record = pipeline_caplog.assert_logged(logging.WARNING, str(tmp_path / "nope"))
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_snapshot_is_generated_per_hemisphere(self, tmp_path):
        morpho = tmp_path / "morphologist"
        folds = morpho / "sub_0001" / "t1mri" / "wk30" / "default_analysis" / "folds"
        folds.mkdir(parents=True)
        (folds / "Lsulci_sub_0001.arg").touch()
        (folds / "Rsulci_sub_0001.arg").touch()

        script = self._script(tmp_path, ["--morphologist_dir", str(morpho)])
        with patch.object(gs, "generate_sulcal_graph_snapshot", side_effect=lambda *a, **k: a[1]):
            snaps = script._run_sulcal((800, 600))
        assert len(snaps) == 2
        assert any(s.endswith("sulcal_graph_left.png") for s in snaps)

    def test_acquisition_tag_is_added_to_filename(self, tmp_path):
        morpho = tmp_path / "morphologist"
        folds = morpho / "sub_0001" / "t1mri" / "wk30" / "default_analysis" / "folds"
        folds.mkdir(parents=True)
        (folds / "Lsulci_sub_0001.arg").touch()

        script = self._script(
            tmp_path,
            ["--morphologist_dir", str(morpho), "--acquisition", "wk30"],
        )
        with patch.object(gs, "generate_sulcal_graph_snapshot", side_effect=lambda *a, **k: a[1]):
            snaps = script._run_sulcal((800, 600))
        assert snaps[0].endswith("sulcal_graph_wk30_left.png")

    def test_multiple_acquisitions_render_the_first_and_log_the_others_at_info(self, tmp_path, pipeline_caplog):
        """REQ-ARGDISC-BDRABCZUK-3A36B34AB8C8 (supersedes REQ-PATTERNS BE886184ADEA): the other graph is logged
        at INFO and no ERROR is logged. Both left graphs sit in one scan (two analyses of acquisition wk30): each
        acquisition is its own scan (TASK-SCANKEY-BDRABCZUK-76F87A66BBC2, user decisions Q1 and Q3)."""
        morpho = tmp_path / "morphologist"
        for analysis in ("default_analysis", "other_analysis"):
            folds = morpho / "t1mri" / "wk30" / analysis / "folds"
            folds.mkdir(parents=True)
            (folds / "Lsulci.arg").touch()

        script = self._script(tmp_path, ["--morphologist_dir", str(morpho)])
        with patch.object(gs, "generate_sulcal_graph_snapshot", side_effect=lambda *a, **k: a[1]) as render:
            script._run_sulcal((800, 600))
        left_out = str(morpho / "t1mri" / "wk30" / "other_analysis" / "folds" / "Lsulci.arg")
        naming = _records_at(pipeline_caplog, logging.INFO, left_out)
        assert (render.call_count, len(naming), naming[0].name) == (1, 1, "champollion_pipeline.generate_snapshots")
        assert not _records_at(pipeline_caplog, logging.ERROR, "")

    def test_sulcal_graph_count_is_logged_at_log(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-509809CB8A89: the number of sulcal graphs found is logged at LOG."""
        morpho = tmp_path / "morphologist"
        folds = morpho / "sub_0001" / "t1mri" / "wk30" / "default_analysis" / "folds"
        folds.mkdir(parents=True)
        (folds / "Lsulci_sub_0001.arg").touch()
        (folds / "Rsulci_sub_0001.arg").touch()

        script = self._script(tmp_path, ["--morphologist_dir", str(morpho)])
        with patch.object(gs, "generate_sulcal_graph_snapshot", side_effect=lambda *a, **k: a[1]):
            script._run_sulcal((800, 600))
        record = pipeline_caplog.assert_logged(LOG, "Found 2 sulcal graph(s)")
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_white_mesh_is_reported_when_found(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-F861502D0EA1: the white mesh path is logged at LOG."""
        morpho = tmp_path / "morphologist"
        analysis = morpho / "sub_0001" / "t1mri" / "wk30" / "default_analysis"
        folds = analysis / "folds"
        folds.mkdir(parents=True)
        (folds / "Lsulci.arg").touch()
        mesh_dir = analysis / "segmentation" / "mesh"
        mesh_dir.mkdir(parents=True)
        (mesh_dir / "sub_0001_Lwhite.gii").touch()

        script = self._script(tmp_path, ["--morphologist_dir", str(morpho)])
        with patch.object(gs, "generate_sulcal_graph_snapshot", side_effect=lambda *a, **k: a[1]):
            script._run_sulcal((800, 600))
        record = pipeline_caplog.assert_logged(LOG, str(mesh_dir / "sub_0001_Lwhite.gii"))
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_rendering_error_is_caught(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-671F0AF0577D: a sulcal render exception is logged at ERROR with its message."""
        morpho = tmp_path / "morphologist"
        folds = morpho / "sub_0001" / "folds"
        folds.mkdir(parents=True)
        (folds / "Lsulci.arg").touch()

        script = self._script(tmp_path, ["--morphologist_dir", str(morpho)])
        with patch.object(gs, "generate_sulcal_graph_snapshot", side_effect=RuntimeError("no display")):
            assert script._run_sulcal((800, 600)) == []
        record = pipeline_caplog.assert_logged(logging.ERROR, "no display")
        assert record.name == "champollion_pipeline.generate_snapshots"


class TestRunTilesStep:
    """Test GenerateSnapshots._run_tiles."""

    def _script(self, tmp_path, extra=None):
        return make_script(["--output_dir", str(tmp_path / "out")] + (extra or []))

    def test_no_tiles_dir_returns_empty(self, tmp_path):
        assert self._script(tmp_path)._run_tiles((800, 600)) == []

    def test_missing_tiles_dir_is_reported(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-811484BFA9BB: an absent --cortical_tiles_dir is logged at WARNING with its path."""
        script = self._script(tmp_path, ["--cortical_tiles_dir", str(tmp_path / "nope")])
        assert script._run_tiles((800, 600)) == []
        record = pipeline_caplog.assert_logged(logging.WARNING, str(tmp_path / "nope"))
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_crops_2mm_subdirectory_is_auto_detected(self, tmp_path):
        root = tmp_path / "cortical_tiles"
        (root / "crops" / "2mm").mkdir(parents=True)
        script = self._script(tmp_path, ["--cortical_tiles_dir", str(root)])
        with patch.object(gs, "generate_tiles_snapshot", return_value=["/snap.png"]) as tiles:
            assert script._run_tiles((800, 600)) == ["/snap.png"]
        assert tiles.call_args.args[0] == str(root / "crops" / "2mm")

    def test_direct_crops_path_is_used_as_is(self, tmp_path):
        crops = tmp_path / "crops2mm"
        crops.mkdir()
        script = self._script(tmp_path, ["--cortical_tiles_dir", str(crops)])
        with patch.object(gs, "generate_tiles_snapshot", return_value=[]) as tiles:
            script._run_tiles((800, 600))
        assert tiles.call_args.args[0] == str(crops)

    def test_tiles_level_and_data_root_are_forwarded(self, tmp_path):
        crops = tmp_path / "crops2mm"
        crops.mkdir()
        script = self._script(
            tmp_path,
            [
                "--cortical_tiles_dir",
                str(crops),
                "--tiles_level",
                "3",
                "--champollion_data_root",
                "/my/data",
            ],
        )
        with patch.object(gs, "generate_tiles_snapshot", return_value=[]) as tiles:
            script._run_tiles((800, 600))
        assert tiles.call_args.kwargs["level"] == 3
        assert tiles.call_args.kwargs["champollion_data_root"] == "/my/data"

    def test_missing_anatomist_is_reported(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-671F0AF0577D: a tiles render ImportError is logged at ERROR with its message."""
        crops = tmp_path / "crops2mm"
        crops.mkdir()
        script = self._script(tmp_path, ["--cortical_tiles_dir", str(crops)])
        with patch.object(gs, "generate_tiles_snapshot", side_effect=ImportError("no anatomist")):
            assert script._run_tiles((800, 600)) == []
        record = pipeline_caplog.assert_logged(logging.ERROR, "no anatomist")
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_other_errors_are_caught(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-671F0AF0577D: a tiles render exception is logged at ERROR with its message."""
        crops = tmp_path / "crops2mm"
        crops.mkdir()
        script = self._script(tmp_path, ["--cortical_tiles_dir", str(crops)])
        with patch.object(gs, "generate_tiles_snapshot", side_effect=RuntimeError("boom")):
            assert script._run_tiles((800, 600)) == []
        record = pipeline_caplog.assert_logged(logging.ERROR, "boom")
        assert record.name == "champollion_pipeline.generate_snapshots"


class TestRunUmapStep:
    """Test GenerateSnapshots._run_umap."""

    def _script(self, tmp_path, extra=None):
        return make_script(["--output_dir", str(tmp_path / "out")] + (extra or []))

    def test_no_embeddings_dir_returns_empty(self, tmp_path):
        assert self._script(tmp_path)._run_umap((800, 600)) == []

    def test_missing_embeddings_dir_is_reported(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-811484BFA9BB: an absent --embeddings_dir is logged at WARNING with its path."""
        script = self._script(tmp_path, ["--embeddings_dir", str(tmp_path / "nope")])
        assert script._run_umap((800, 600)) == []
        record = pipeline_caplog.assert_logged(logging.WARNING, str(tmp_path / "nope"))
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_no_reference_data_dir_returns_empty(self, tmp_path):
        embeddings = tmp_path / "embeddings"
        embeddings.mkdir()
        script = self._script(tmp_path, ["--embeddings_dir", str(embeddings)])
        assert script._run_umap((800, 600)) == []

    def test_missing_reference_data_dir_is_reported(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-811484BFA9BB: an absent --reference_data_dir is logged at WARNING with its path."""
        embeddings = tmp_path / "embeddings"
        embeddings.mkdir()
        script = self._script(
            tmp_path,
            ["--embeddings_dir", str(embeddings), "--reference_data_dir", str(tmp_path / "nope")],
        )
        assert script._run_umap((800, 600)) == []
        record = pipeline_caplog.assert_logged(logging.WARNING, str(tmp_path / "nope"))
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_snapshots_are_returned(self, tmp_path):
        embeddings = tmp_path / "embeddings"
        embeddings.mkdir()
        reference = tmp_path / "reference"
        reference.mkdir()
        script = self._script(
            tmp_path,
            ["--embeddings_dir", str(embeddings), "--reference_data_dir", str(reference)],
        )
        with patch.object(gs, "generate_umap_snapshot", return_value=["/u.png"]):
            assert script._run_umap((800, 600)) == ["/u.png"]

    def test_region_filter_is_parsed_and_forwarded(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-3F24A3A89F5A: the parsed --umap_region names are logged at LOG."""
        embeddings = tmp_path / "embeddings"
        embeddings.mkdir()
        reference = tmp_path / "reference"
        reference.mkdir()
        script = self._script(
            tmp_path,
            [
                "--embeddings_dir",
                str(embeddings),
                "--reference_data_dir",
                str(reference),
                "--umap_region",
                "FColl-SRh, S.Or.",
            ],
        )
        with patch.object(gs, "generate_umap_snapshot", return_value=[]) as umap:
            script._run_umap((800, 600))
        assert umap.call_args.kwargs["regions"] == ["FColl-SRh", "S.Or."]
        record = pipeline_caplog.assert_logged(LOG, "FColl-SRh, S.Or.")
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_errors_are_caught(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-671F0AF0577D: a UMAP render exception is logged at ERROR with its message."""
        embeddings = tmp_path / "embeddings"
        embeddings.mkdir()
        reference = tmp_path / "reference"
        reference.mkdir()
        script = self._script(
            tmp_path,
            ["--embeddings_dir", str(embeddings), "--reference_data_dir", str(reference)],
        )
        with patch.object(gs, "generate_umap_snapshot", side_effect=RuntimeError("boom")):
            assert script._run_umap((800, 600)) == []
        record = pipeline_caplog.assert_logged(logging.ERROR, "boom")
        assert record.name == "champollion_pipeline.generate_snapshots"


class TestRunDispatch:
    """Test GenerateSnapshots.run() step selection and manifest."""

    def _script(self, tmp_path, extra=None):
        return make_script(["--output_dir", str(tmp_path / "out")] + (extra or []))

    def _patched(self, script):
        return (
            patch.object(script, "_run_sulcal", return_value=["s.png"]),
            patch.object(script, "_run_tiles", return_value=["t.png"]),
            patch.object(script, "_run_umap", return_value=["u.png"]),
        )

    def test_all_steps_run_by_default(self, tmp_path):
        _morphologist_subject(tmp_path / "morphologist", "sub-01")
        script = self._script(tmp_path, ["--morphologist_dir", str(tmp_path / "morphologist")])

        def render_sulcal(*args, **kwargs):
            for hemi in ("left", "right"):
                (tmp_path / "out" / f"sulcal_graph_{hemi}.png").write_bytes(b"png")
            return ["s.png"]

        sulcal, tiles, umap = self._patched(script)
        with sulcal as s, tiles as t, umap as u:
            s.side_effect = render_sulcal  # noqa: V101
            assert script.run() == 0
        s.assert_called_once()
        t.assert_called_once()
        u.assert_called_once()

    @pytest.mark.parametrize(
        "flag,expected",
        [("--sulcal-only", "sulcal"), ("--tiles-only", "tiles"), ("--umap-only", "umap")],
    )
    def test_only_flags_restrict_the_steps(self, tmp_path, flag, expected):
        script = self._script(tmp_path, [flag])
        sulcal, tiles, umap = self._patched(script)
        with sulcal as s, tiles as t, umap as u:
            script.run()
        called = {"sulcal": s.called, "tiles": t.called, "umap": u.called}
        assert called[expected] is True
        assert sum(called.values()) == 1

    def test_output_directory_is_created(self, tmp_path):
        script = self._script(tmp_path)
        sulcal, tiles, umap = self._patched(script)
        with sulcal, tiles, umap:
            script.run()
        assert (tmp_path / "out").is_dir()

    def test_manifest_lists_every_snapshot(self, tmp_path):

        script = self._script(tmp_path)
        sulcal, tiles, umap = self._patched(script)
        with sulcal, tiles, umap:
            script.run()
        manifest = json.loads((tmp_path / "out" / "snapshots_manifest.json").read_text())
        assert manifest == {"snapshots": ["s.png", "t.png", "u.png"]}

    def test_snapshot_count_is_reported(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-9A4319CAB8FA: the snapshot count is logged at OUTPUT."""
        script = self._script(tmp_path)
        sulcal, tiles, umap = self._patched(script)
        with sulcal, tiles, umap:
            script.run()
        record = pipeline_caplog.assert_logged(OUTPUT, "Generated 3 snapshot(s)")
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_manifest_path_is_logged_at_output(self, tmp_path, pipeline_caplog):
        """REQ-LOGGING-BDRABCZUK-370FE7DB3537: the snapshots_manifest.json path is logged at OUTPUT."""
        script = self._script(tmp_path)
        sulcal, tiles, umap = self._patched(script)
        with sulcal, tiles, umap:
            script.run()
        record = pipeline_caplog.assert_logged(OUTPUT, str(tmp_path / "out" / "snapshots_manifest.json"))
        assert record.name == "champollion_pipeline.generate_snapshots"

    def test_custom_size_is_forwarded_to_each_step(self, tmp_path):
        script = self._script(tmp_path, ["--width", "1024", "--height", "768"])
        sulcal, tiles, umap = self._patched(script)
        with sulcal as s, tiles, umap:
            script.run()
        assert s.call_args.args[0] == (1024, 768)


def test_module_exposes_icbm_fallback_path():
    """The hard-coded ICBM mesh fallback must stay an absolute neurospin path."""
    assert os.path.isabs(gs.ICBM_MESH_DIR_FALLBACK)
    assert gs.ICBM_MESH_DIR_FALLBACK.endswith("segmentation/mesh")
