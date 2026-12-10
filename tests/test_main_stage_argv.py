#!/usr/bin/env python3
"""
Tests that main.py's orchestrator stages hand their target script an argument
list that script's own parser accepts (REQ-STAGEARGV-01 .. REQ-STAGEARGV-07), and that
main.py's stages create those script classes (REQ-STAGEARGV-BDRABCZUK-1A3BDA3560E1), with
no import warning on load (REQ-LAZYIMPORT-BDRABCZUK-49AEF8F4299B).

Each stage builds an argv list and calls ``<Script>().parse_args(argv)``. Here
the script class is replaced in its own module by a MagicMock to capture
that argv without running anything, then the argv is parsed with the *real*
script class's parser. An argparse rejection surfaces as ``SystemExit``.

main.py lives at the repo root (not inside the installed package), so it is
loaded by file path under a private module name, as in
test_main_morphologist_stage.py.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from champollion_pipeline.derivatives_layout import DEFAULT_MASKS_VERSION
from champollion_pipeline.generate_champollion_config import GenerateChampollionConfig
from champollion_pipeline.generate_embeddings import GenerateEmbeddings
from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from champollion_pipeline.generate_snapshots import GenerateSnapshots
from champollion_pipeline.put_together_embeddings import PutTogetherEmbeddings
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from tests.main_stage_helpers import CLI_PY, REPO_ROOT, capture_stage_argv, load_main_module, stage_paths_config

_STAGE_SCRIPT_CLASSES = {
    "GenerateMorphologistGraphs": "champollion_pipeline.generate_morphologist_graphs.GenerateMorphologistGraphs",
    "RunCorticalTiles": "champollion_pipeline.run_cortical_tiles.RunCorticalTiles",
    "GenerateChampollionConfig": "champollion_pipeline.generate_champollion_config.GenerateChampollionConfig",
    "GenerateEmbeddings": "champollion_pipeline.generate_embeddings.GenerateEmbeddings",
    "PutTogetherEmbeddings": "champollion_pipeline.put_together_embeddings.PutTogetherEmbeddings",
    "GenerateSnapshots": "champollion_pipeline.generate_snapshots.GenerateSnapshots",
}


def _load_main_module():
    return load_main_module("_champollion_main_stage_argv_under_test")


@pytest.fixture(scope="module")
def main_module():
    return _load_main_module()


def _base_config(main_module):
    """PipelineConfig with every path the six stages read set to a distinct value."""
    return stage_paths_config(main_module)


def _captured_argv(main_module, stage_class_name, script_attr, config):
    """Run ``main_module.<stage_class_name>.execute()`` with ``script_attr`` mocked; return its argv."""
    return capture_stage_argv(
        getattr(main_module, stage_class_name),
        _STAGE_SCRIPT_CLASSES[script_attr],
        stage_class_name,
        config,
        "test_main_stage_argv",
    )


def _parse_with_real_parser(script_cls, argv):
    """Parse ``argv`` with ``script_cls``'s real parser; fail (not error) on an argparse rejection."""
    try:
        return script_cls().parse_args(argv)
    except SystemExit as exc:
        pytest.fail(f"{script_cls.__name__} parser rejected the stage argv {argv!r} (SystemExit {exc.code})")


def _embeddings_namespace(main_module, config):
    argv = _captured_argv(main_module, "GenerateEmbeddingsStage", "GenerateEmbeddings", config)
    return _parse_with_real_parser(GenerateEmbeddings, argv)


@pytest.mark.unit
class TestGenerateEmbeddingsStageArgv:
    """GenerateEmbeddingsStage argv vs GenerateEmbeddings' real parser."""

    def test_local_models_argv_parses_with_models_and_datasets_root(self, main_module):
        """REQ-STAGEARGV-01: hf disabled -> parses; models_path/datasets_root carry the config values."""
        config = _base_config(main_module)
        config.dataset.hf_enabled = False  # noqa: V101
        namespace = _embeddings_namespace(main_module, config)
        assert namespace.models_path == "/models"
        assert namespace.datasets_root == "/data/MYDATASET"

    def test_hf_enabled_argv_parses_with_repo_id_as_models_path(self, main_module):
        """REQ-STAGEARGV-02: hf enabled -> parses; models_path is config.dataset.hf_repo_id."""
        config = _base_config(main_module)
        config.dataset.hf_enabled = True  # noqa: V101
        config.dataset.hf_repo_id = "neurospin/champollion-models"  # noqa: V101
        namespace = _embeddings_namespace(main_module, config)
        assert namespace.models_path == "neurospin/champollion-models"

    def test_embeddings_path_argv_parses_as_output(self, main_module):
        """REQ-STAGEARGV-03: non-empty embeddings_path -> parses; output is config.dataset.embeddings_path."""
        config = _base_config(main_module)
        config.dataset.embeddings_path = "/data/MYDATASETembeddings"  # noqa: V101
        namespace = _embeddings_namespace(main_module, config)
        assert namespace.output == "/data/MYDATASETembeddings"

    def test_boolean_toggles_argv_parses_with_overwrite_and_cpu(self, main_module):
        """REQ-STAGEARGV-09: verbose/overwrite/cpu/embeddings_only true -> parses; overwrite, cpu set."""
        config = _base_config(main_module)
        config.verbose = True  # noqa: V101
        config.dataset.overwrite = True
        config.dataset.cpu = True
        config.dataset.embeddings_only = True  # noqa: V101
        namespace = _embeddings_namespace(main_module, config)
        assert namespace.overwrite is True
        assert namespace.cpu is True

    def test_optional_fields_argv_parses(self, main_module):
        """REQ-STAGEARGV-05: hf_enabled with hf_token/splits_basedir/idx_region_evaluation/config_path set -> parses."""
        config = _base_config(main_module)
        config.dataset.hf_enabled = True  # noqa: V101
        config.dataset.hf_repo_id = "neurospin/champollion-models"  # noqa: V101
        config.dataset.hf_token = "hf_dummy_token"  # noqa: V101
        config.dataset.splits_basedir = "/splits"  # noqa: V101
        config.dataset.idx_region_evaluation = 3  # noqa: V101
        config.dataset.config_path = "/configs"  # noqa: V101
        _embeddings_namespace(main_module, config)


@pytest.mark.unit
class TestEmbeddingsRegionsArgv:
    """REQ-EMBREGIONS-01: dataset.regions (cortical_tiles names) reach GenerateEmbeddings as model names."""

    def test_regions_forwarded_as_model_names_both_hemispheres(self, main_module):
        """REQ-EMBREGIONS-01: each region -> dots removed + _left and + _right, exactly, in --regions."""
        config = _base_config(main_module)
        config.dataset.regions = ["S.C.-sylv.", "F.I.P.-F.I.P.Po.C.inf.", "Lobule_parietal_sup."]  # noqa: V101
        namespace = _embeddings_namespace(main_module, config)
        assert namespace.regions is not None, "GenerateEmbeddingsStage passed no --regions"
        assert sorted(namespace.regions) == sorted(
            [
                "SC-sylv_left",
                "SC-sylv_right",
                "FIP-FIPPoCinf_left",
                "FIP-FIPPoCinf_right",
                "Lobule_parietal_sup_left",
                "Lobule_parietal_sup_right",
            ]
        )


@pytest.mark.unit
class TestPutTogetherEmbeddingsStageArgv:
    """PutTogetherEmbeddingsStage argv vs PutTogetherEmbeddings' real parser."""

    def test_argv_parses_with_embeddings_path_as_source(self, main_module):
        """REQ-STAGEARGV-06: parses; embeddings_source is config.dataset.embeddings_path."""
        config = _base_config(main_module)
        config.dataset.embeddings_path = "/data/MYDATASETembeddings"  # noqa: V101
        argv = _captured_argv(main_module, "PutTogetherEmbeddingsStage", "PutTogetherEmbeddings", config)
        namespace = _parse_with_real_parser(PutTogetherEmbeddings, argv)
        assert namespace.embeddings_source == "/data/MYDATASETembeddings"


_COMBINED_EMBEDDINGS_SUBDIR = Path("derivatives") / "champollion_V1" / DEFAULT_MASKS_VERSION / "embeddings"


@pytest.mark.unit
class TestCombinedEmbeddingsLocationArgv:
    """REQ-EMBVER-BDRABCZUK-EB2EF83C785C / -F0EE5542FAB9 (supersede REQ-COMBOUT-01/02): combine writes, and snapshots
    reads, <datasets_root>/derivatives/champollion_V1/<masks_version>/embeddings."""

    def test_combine_output_path_is_datasets_root_derivatives_embeddings(self, main_module):
        """REQ-EMBVER-BDRABCZUK-EB2EF83C785C: combine --output_path is <root>/.../champollion_V1/<masks>/embeddings."""
        config = _base_config(main_module)
        config.dataset.embeddings_path = "/data/MYDATASETembeddings"  # noqa: V101
        argv = _captured_argv(main_module, "PutTogetherEmbeddingsStage", "PutTogetherEmbeddings", config)
        namespace = _parse_with_real_parser(PutTogetherEmbeddings, argv)
        assert Path(namespace.output_path) == Path("/data/MYDATASET") / _COMBINED_EMBEDDINGS_SUBDIR

    def test_snapshots_embeddings_dir_is_datasets_root_derivatives_embeddings(self, main_module):
        """REQ-EMBVER-BDRABCZUK-F0EE5542FAB9: snapshots --embeddings_dir is <root>/.../<masks>/embeddings."""
        config = _base_config(main_module)
        config.dataset.embeddings_path = "/data/MYDATASETembeddings"  # noqa: V101
        argv = _captured_argv(main_module, "GenerateSnapshotsStage", "GenerateSnapshots", config)
        namespace = _parse_with_real_parser(GenerateSnapshots, argv)
        assert namespace.embeddings_dir is not None, f"no --embeddings_dir in {argv!r}"
        assert Path(namespace.embeddings_dir) == Path("/data/MYDATASET") / _COMBINED_EMBEDDINGS_SUBDIR


@pytest.mark.unit
class TestOtherStagesArgv:
    """REQ-STAGEARGV-07: the four remaining stages' argv parses with the receiving script's parser."""

    @pytest.mark.parametrize(
        ("stage_class_name", "script_cls"),
        [
            ("GenerateMorphologistGraphsStage", GenerateMorphologistGraphs),
            ("RunCorticalTilesStage", RunCorticalTiles),
            ("GenerateChampollionConfigStage", GenerateChampollionConfig),
            ("GenerateSnapshotsStage", GenerateSnapshots),
        ],
    )
    def test_stage_argv_parses_with_target_parser(self, main_module, stage_class_name, script_cls):
        """REQ-STAGEARGV-07: stage argv is accepted by the receiving script's real parser."""
        config = _base_config(main_module)
        argv = _captured_argv(main_module, stage_class_name, script_cls.__name__, config)
        _parse_with_real_parser(script_cls, argv)


# Loads main.py exactly as `python main.py` would see it (no conftest sys.path tweaks, no soma stubs),
# without running main(), and reports the class each stage's create_script returns.
_LOAD_MAIN_SNIPPET = """
import importlib.util, json, logging, sys
spec = importlib.util.spec_from_file_location("champollion_main_import_probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
names = sys.argv[2:]
resolved = {}
for name in names:
    stage = getattr(module, name + "Stage")(name, None, logging.getLogger("champollion_main_import_probe"))
    script_cls = type(stage.create_script())
    resolved[name] = script_cls.__module__ + "." + script_cls.__qualname__
print("RESOLVED=" + json.dumps(resolved))
"""


@pytest.fixture(scope="module")
def loaded_main_report():
    """Load main.py in a fresh interpreter from the repo root; return (resolved names, combined output)."""
    completed = subprocess.run(
        [sys.executable, "-c", _LOAD_MAIN_SNIPPET, str(CLI_PY), *_STAGE_SCRIPT_CLASSES],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, f"loading main.py failed:\n{output}"
    resolved_lines = [line for line in completed.stdout.splitlines() if line.startswith("RESOLVED=")]
    assert len(resolved_lines) == 1, f"probe printed no RESOLVED line:\n{output}"
    return json.loads(resolved_lines[0][len("RESOLVED=") :]), output


@pytest.mark.unit
class TestMainImportsStageScripts:
    """REQ-STAGEARGV-BDRABCZUK-1A3BDA3560E1, REQ-LAZYIMPORT-BDRABCZUK-49AEF8F4299B."""

    @pytest.mark.parametrize("name", list(_STAGE_SCRIPT_CLASSES))
    def test_stage_create_script_returns_package_class(self, loaded_main_report, name):
        """REQ-STAGEARGV-BDRABCZUK-1A3BDA3560E1: <name>Stage creates champollion_pipeline.<module>.<name>."""
        resolved, output = loaded_main_report
        assert resolved[name] == _STAGE_SCRIPT_CLASSES[name], f"{name}Stage -> {resolved[name]!r}\n{output}"

    def test_no_could_not_import_warning(self, loaded_main_report):
        """REQ-LAZYIMPORT-BDRABCZUK-49AEF8F4299B: no 'Could not import pipeline scripts' warning."""
        _, output = loaded_main_report
        assert "Could not import pipeline scripts" not in output


@pytest.mark.unit
class TestSnapshotsChampollionDataRootArgv:
    """REQ-TILESROOT-02: dataset.champollion_data_root in the config file reaches --champollion_data_root."""

    def test_config_file_champollion_data_root_forwarded(self, main_module, tmp_path):
        """REQ-TILESROOT-02: YAML dataset.champollion_data_root -> snapshots --champollion_data_root."""
        config_file = tmp_path / "pipeline.yaml"
        config_file.write_text(
            "models_path: /models\n"
            "outputs_path: /outputs\n"
            "dataset:\n"
            "  datasets_root: /data/MYDATASET\n"
            "  crops_path: /crops\n"
            "  snapshots_path: /snapshots\n"
            "  champollion_data_root: /data/champollion_root\n"
        )
        config = main_module.ConfigLoader.load_from_yaml(str(config_file))
        argv = _captured_argv(main_module, "GenerateSnapshotsStage", "GenerateSnapshots", config)
        namespace = _parse_with_real_parser(GenerateSnapshots, argv)
        assert namespace.champollion_data_root == "/data/champollion_root", f"argv was {argv!r}"


@pytest.mark.unit
class TestSnapshotsLabellingSessionArgv:
    """dataset.labelling_session reaches generate_snapshots as --labelling_session only when it is set."""

    def test_non_empty_labelling_session_forwarded(self, main_module):
        """REQ-SNAPSULC-BDRABCZUK-152484836413: a non-empty setting S gives --labelling_session=S."""
        config = _base_config(main_module)
        config.dataset.labelling_session = "deepcnn_session_auto"
        argv = _captured_argv(main_module, "GenerateSnapshotsStage", "GenerateSnapshots", config)
        assert "--labelling-session=deepcnn_session_auto" in argv, f"argv was {argv!r}"

    def test_empty_labelling_session_not_forwarded(self, main_module):
        """REQ-SNAPSULC-BDRABCZUK-5519EC9678DB: the empty setting gives no --labelling_session option."""
        config = _base_config(main_module)
        config.dataset.labelling_session = ""
        argv = _captured_argv(main_module, "GenerateSnapshotsStage", "GenerateSnapshots", config)
        assert not [arg for arg in argv if arg.startswith("--labelling-session")], f"argv was {argv!r}"


@pytest.mark.unit
class TestSnapshotsScanSelectionArgv:
    """The snapshots stage forwards the stage 2 selection options (TASK-SCANKEY-BDRABCZUK-76F87A66BBC2).

    Moved from test_generate_snapshots_scan_key.py, so that the AnalysisSnapshots tests import no Orchestration module.
    """

    def test_snapshots_stage_args_carry_stage_2_selection(self, main_module):
        """REQ-SCANKEY-BDRABCZUK-6F26BFCEF17F: the batch snapshots stage passes the scan choices, session and graph
        labels of stage 2."""
        config = _base_config(main_module)
        config.dataset.scan_choices = "/logs/scan_choices.tsv"  # noqa: V101
        config.dataset.session = "3TV1"  # noqa: V101
        config.dataset.graph_label = ["manual", "auto"]  # noqa: V101

        args = _captured_argv(main_module, "GenerateSnapshotsStage", "GenerateSnapshots", config)

        assert "--scan-choices=/logs/scan_choices.tsv" in args
        assert "--session=3TV1" in args
        assert [arg for arg in args if arg.startswith("--graph-label=")] == [
            "--graph-label=manual",
            "--graph-label=auto",
        ]

    def test_snapshots_stage_args_carry_bids_run_and_analysis(self, main_module):
        """REQ-SCANKEY-BDRABCZUK-6F26BFCEF17F, user decision Q2: the batch snapshots stage passes --bids, --run and
        --analysis of stage 2."""
        config = _base_config(main_module)
        config.dataset.bids = True  # noqa: V101
        config.dataset.run = "run-1"  # noqa: V101
        config.dataset.analysis = "ana-0"  # noqa: V101

        args = _captured_argv(main_module, "GenerateSnapshotsStage", "GenerateSnapshots", config)

        assert ("--bids" in args, "--run=run-1" in args, "--analysis=ana-0" in args) == (True, True, True)
