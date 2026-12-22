"""
Split of src/champollion_pipeline/cli.py: the six PipelineStage classes and their _compute_* path helpers move to
src/champollion_pipeline/pipeline_stages.py (TASK-CODE-BDRABCZUK-D457E2861B14, refactor, pure move).

The reference is cli.py at WIP commit 5911c7a (merge-scope run RUN-CLICMD-BDRABCZUK-FBF1AE9F06A1 at that tree).
The differential tests read that file with ``git show``, load it under a private module name and compare each moved
stage class with the reference class of the same name on Hypothesis-generated PipelineConfig values; a raised
exception counts as its type.

Requirements:
REQ-CLISPLIT-BDRABCZUK-1BEA41BADEF3 (cli defines no PipelineStage subclass),
REQ-CLISPLIT-BDRABCZUK-2A9646866292 (cli.py and pipeline_stages.py at most 1000 lines; budget cli_split_file_lines_max),
REQ-CLISPLIT-BDRABCZUK-38095C750F40 (importing pipeline_stages adds no toolchain module),
REQ-CLISPLIT-BDRABCZUK-7ED02864B6B7 (build_args equals the 5911c7a class's when dataset.hf_enabled is true or
  models_path is non-empty; supersedes A6FA35DCCAA2, narrowed by TASK-MODELSRC-BDRABCZUK-EFFEE1006BFE; the
  generate_snapshots argv is compared without the stage 2 selection arguments of REQ-SCANKEY-BDRABCZUK-8FB3B826B148,
  TASK-SCANKEY-BDRABCZUK-76F87A66BBC2; the stage 1 and 2 argv without the --overwrite of REQ-OVERWRITE-BDRABCZUK-
  C7407129E8AA and -CC323610F4A5, TASK-OVERWRITE-BDRABCZUK-483718D21D07; superseded by
  REQ-CLISPLIT-BDRABCZUK-B3A14E3B263D: the stage 1 argv gains a last --njobs=<dataset.njobs>,
  TASK-NTUI-BDRABCZUK-716A6391875C),
REQ-CLISPLIT-BDRABCZUK-795D691CF5B9 (output_dir equals the 5911c7a class's for every stage class other than
  GenerateMorphologistGraphsStage; supersedes AFFE25E4DDE2, user decision 2026-12-03),
REQ-RUNSTATUS-BDRABCZUK-3874CB78D44D (stage 1 output folder is <datasets_root>/derivatives/morphologist-6.0;
  moved here from tests/test_morphologist_subject_progress.py, TASK-GUI-BDRABCZUK-1B4ABEEE0014),
REQ-NTUI-BDRABCZUK-2E28B5218487 (stage 1 build_args includes --njobs=<dataset.njobs>; moved here from
  tests/test_generate_morphologist_graphs_input_qc_parallel.py, TASK-NTUI-BDRABCZUK-716A6391875C).
"""

import copy
import importlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from champollion_pipeline._stage_base import PipelineStage
from champollion_pipeline.config import DatasetConfig, PipelineConfig
from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from champollion_pipeline.pipeline_stages import GenerateMorphologistGraphsStage
from tests.refactor_guard_helpers import load_reference_or_skip
from tests.test_lazy_import_checkpoint_epoch import _toolchain_modules_added_by_import
from tests.test_run_cortical_tiles_refactor_guard import removed_module_stub

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = REPO_ROOT / "src" / "champollion_pipeline"
CLI_MODULE = "champollion_pipeline.cli"
NEW_MODULE = "champollion_pipeline.pipeline_stages"
SPLIT_FILES = (PACKAGE_DIR / "cli.py", PACKAGE_DIR / "pipeline_stages.py")
MAX_FILE_LINES = 1000
MEASURE = "cli_split_file_lines_max"
REFERENCE_COMMIT = "5911c7a"
REFERENCE_PATH = "src/champollion_pipeline/cli.py"
STAGE_COUNT = 6
LOGGER_NAME = "test_pipeline_stages_split"
LOGGER = logging.getLogger(LOGGER_NAME)

# Path values chosen so find_dataset_folder sometimes finds the dataset name ("DS") and sometimes does not.
_PATHS = st.sampled_from(
    [
        "",
        "/data",
        "/data/DS",
        "/data/DS/derivatives/cortical_tiles/crops/2mm",
        "/data/DS/runs/DS/derivatives/x",
        "/models",
        "relative/DS/crops",
    ]
)
_NAMES = st.sampled_from(["", "DS", "other"])
_MASKS = st.sampled_from(["canonical_25", "canonical_corrected_26_1"])
_WORDS = st.text(alphabet="abc._-0", max_size=6)
_REGIONS = st.lists(st.sampled_from(["S.C.-sylv.", "F.I.P.-F.I.P.Po.C.inf.", "Lobule_parietal_sup."]), max_size=3)


@st.composite
def pipeline_configs(draw):
    """PipelineConfig values over every field the six stages' build_args and output_dir read."""
    dataset = DatasetConfig(
        name=draw(_NAMES),
        datasets_root=draw(_PATHS),
        input_path=draw(_PATHS),
        morphologist_graphs=draw(_PATHS),
        cortical_tiles_output=draw(_PATHS),
        crops_path=draw(_PATHS),
        embeddings_path=draw(_PATHS),
        njobs=draw(st.integers(min_value=1, max_value=64)),
        path_to_graph=draw(_WORDS),
        sk_qc_path=draw(_PATHS),
        masks_version=draw(_MASKS),
        skel_seed=draw(st.one_of(st.none(), st.integers(min_value=0, max_value=9))),
        labelling_session=draw(_WORDS),
        model=draw(_WORDS),
        regions=draw(_REGIONS),
        overwrite=draw(st.booleans()),
        checkpoint_epoch=draw(st.integers(min_value=0, max_value=200)),
        checkpoint_epochs=draw(st.lists(_WORDS, max_size=2)),
        per_model_folders=draw(st.booleans()),
        models_cache=draw(st.one_of(st.none(), _PATHS)),
        hf_enabled=draw(st.booleans()),
        hf_repo_id=draw(st.one_of(st.none(), _WORDS)),
        cpu=draw(st.booleans()),
        bids=draw(st.booleans()),
        allow_prefix_ids=draw(st.booleans()),
        snapshots_path=draw(_PATHS),
        reference_data_path=draw(_PATHS),
        champollion_data_root=draw(st.one_of(st.none(), _PATHS)),
    )
    # The 5911c7a stage 2 class reads dataset.path_sk_with_hull, a field removed since TASK-HULLDROP-BDRABCZUK-
    # B017A142A143: set as a plain attribute for the reference, its --path_sk_with_hull argument left out of the
    # comparison (_without_removed_args).
    setattr(dataset, _REMOVED_FIELD, draw(_WORDS))
    return PipelineConfig(
        models_path=draw(_PATHS),
        outputs_path=draw(_PATHS),
        parallel=draw(st.booleans()),
        dataset=dataset,
    )


@pytest.fixture(scope="module")
def reference_cli(tmp_path_factory):
    """cli.py of commit 5911c7a, loaded under a private module name."""
    return load_reference_or_skip(
        tmp_path_factory.mktemp("reference"),
        REFERENCE_COMMIT,
        REFERENCE_PATH,
        # 5911c7a imports AmbiguousGraphFolders, removed with the graph-folder rule
        # (TASK-ARGDISC-BDRABCZUK-1601F53514C5); no stage class compared here uses it.
        rewrite=lambda text: text.replace("AmbiguousGraphFolders, DatasetRootNotInferable", "DatasetRootNotInferable"),
        # 5911c7a imports utils/skeleton_qc.py, removed by TASK-HULLDROP-BDRABCZUK-D7C19452BBC0 (USER DECISION
        # 2026-12-21 13:00): the 5911c7a version of that module stands in for it during this load only.
        loading=lambda directory: removed_module_stub(directory, REFERENCE_COMMIT),
    )


def _stage_pairs(reference, new_module):
    """(stage name, reference class, moved class) for each stage of the reference STAGE_REGISTRY."""
    registry = reference.PipelineOrchestrator.STAGE_REGISTRY
    assert len(registry) == STAGE_COUNT, sorted(registry)
    return [(name, cls, getattr(new_module, cls.__name__)) for name, cls in sorted(registry.items())]


def _outcome(stage_cls, name, config, method):
    """What ``method`` of a fresh stage returns, or the type of the exception it raises."""
    stage = stage_cls(name, copy.deepcopy(config), LOGGER)
    try:
        return ("returned", getattr(stage, method)())
    except Exception as error:
        return ("raised", type(error).__module__, type(error).__qualname__)


def _explicit_models_source(config):
    """True when the stage 4 models source is explicit: Hugging Face enabled, or a non-empty models_path.

    Otherwise the source follows the fallback cascade of REQ-MODELSRC-BDRABCZUK-74BDF84B5789, which 5911c7a lacks.
    """
    return bool(config.dataset.hf_enabled or config.models_path)


# Arguments the snapshots stage passes since TASK-SCANKEY-BDRABCZUK-76F87A66BBC2 (REQ-SCANKEY-BDRABCZUK-8FB3B826B148):
# the stage 2 graph selection values and --bids, which 5911c7a lacks.
_SNAPSHOTS_SELECTION_PREFIXES = ("--graph-label=", "--session=", "--run=", "--analysis=", "--scan-choices=")


# Stages that pass --overwrite since TASK-OVERWRITE-BDRABCZUK-483718D21D07 (REQ-OVERWRITE-BDRABCZUK-C7407129E8AA,
# stage 1; REQ-OVERWRITE-BDRABCZUK-CC323610F4A5, stage 2), which 5911c7a lacks. Stage 4 passed it already in 5911c7a.
_OVERWRITE_ADDED_STAGES = ("generate_morphologist_graphs", "run_cortical_tiles")
_OVERWRITE = "--overwrite"

# The stage that passes --njobs=<dataset.njobs> last since TASK-NTUI-BDRABCZUK-716A6391875C
# (REQ-NTUI-BDRABCZUK-2E28B5218487), which 5911c7a lacks.
_NJOBS_ADDED_STAGE = "generate_morphologist_graphs"


# The stage 2 option removed since TASK-HULLDROP-BDRABCZUK-B017A142A143 (REQ-HULLDROP-BDRABCZUK-5B17026FF627), which
# 5911c7a passes; its dataset field.
_REMOVED_FIELD = "path_sk_with_hull"
_REMOVED_STAGE2_PREFIXES = ("--path_sk_with_hull=", "--path-sk-with-hull=")


def _without_removed_args(name, outcome):
    """The reference stage 2 argv without the removed --path_sk_with_hull argument; any other outcome unchanged."""
    if outcome[0] != "returned" or name != "run_cortical_tiles":
        return outcome
    return ("returned", [arg for arg in outcome[1] if not arg.startswith(_REMOVED_STAGE2_PREFIXES)])


def _without_later_args(name, outcome):
    """The argv without the arguments added after 5911c7a; any other outcome unchanged.

    The generate_snapshots argv loses --bids and the stage 2 selection arguments, the stage 1 and 2 argv lose
    --overwrite; every other stage's argv, and every other argument, is compared in full.
    """
    if outcome[0] != "returned":
        return outcome
    if name == "generate_snapshots":
        return (
            "returned",
            [arg for arg in outcome[1] if arg != "--bids" and not arg.startswith(_SNAPSHOTS_SELECTION_PREFIXES)],
        )
    if name in _OVERWRITE_ADDED_STAGES:
        return ("returned", [arg for arg in outcome[1] if arg != _OVERWRITE])
    return outcome


def _unchanged(name, moved, reference, config):
    """The (moved, reference) outcomes as returned: no normalisation."""
    return moved, reference


def _with_stage1_njobs(name, outcome, config):
    """The reference outcome, with a last --njobs=<dataset.njobs> in the stage 1 argv.

    Stage 1 passes --njobs since TASK-NTUI-BDRABCZUK-716A6391875C (REQ-NTUI-BDRABCZUK-2E28B5218487), which 5911c7a
    lacks; any other outcome unchanged.
    """
    if name != _NJOBS_ADDED_STAGE or outcome[0] != "returned":
        return outcome
    return ("returned", [*outcome[1], f"--njobs={config.dataset.njobs}"])


# The underscore option names the 5911c7a stage argvs carry; each is written in kebab-case since
# TASK-KEBAB-BDRABCZUK-581EC778C98D. A drawn value (dataset.model "--_", a word "--a_b") is never one of them.
_REFERENCE_UNDERSCORE_OPTIONS = frozenset(
    {
        "--champollion_data_root",
        "--cortical_tiles_dir",
        "--embeddings_dir",
        "--labelling_session",
        "--morphologist_dir",
        "--output_dir",
        "--output_path",
        "--path_to_graph",
        "--reference_data_dir",
        "--sk_qc_path",
    }
)


def _kebab_option(arg):
    """``arg`` with its option name in kebab-case when the name is one of ``_REFERENCE_UNDERSCORE_OPTIONS``; any
    other argument, an option value included, is returned unchanged."""
    if not isinstance(arg, str):
        return arg
    option, separator, value = arg.partition("=")
    if option not in _REFERENCE_UNDERSCORE_OPTIONS:
        return arg
    return option.replace("_", "-") + separator + value


def _with_kebab_options(outcome):
    """The reference outcome with every option name in kebab-case (REQ-CLISPLIT-BDRABCZUK-7ED5D0DA2E04, which
    supersedes -40BEAA29BFF1 since TASK-KEBAB-BDRABCZUK-581EC778C98D); any other outcome unchanged."""
    if outcome[0] != "returned":
        return outcome
    return ("returned", [_kebab_option(arg) for arg in outcome[1]])


def _build_args_compared(name, moved, reference, config):
    """The moved argv without the arguments added after 5911c7a, and the reference argv without the removed stage 2
    --path_sk_with_hull, with stage 1's --njobs and kebab-case option names."""
    reference = _without_removed_args(name, reference)
    return _without_later_args(name, moved), _with_kebab_options(_with_stage1_njobs(name, reference, config))


def _assert_same_as_reference(reference, method, configs=None, skip_classes=(), normalise=_unchanged):
    new_module = importlib.import_module(NEW_MODULE)
    pairs = [pair for pair in _stage_pairs(reference, new_module) if pair[1].__name__ not in skip_classes]

    @settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(config=configs if configs is not None else pipeline_configs())
    def check(config):
        for name, reference_cls, moved_cls in pairs:
            moved, expected = normalise(
                name, _outcome(moved_cls, name, config, method), _outcome(reference_cls, name, config, method), config
            )
            assert moved == expected, (name, method)

    check()


def test_cli_defines_no_pipeline_stage_subclass():
    """REQ-CLISPLIT-BDRABCZUK-1BEA41BADEF3: no class whose __module__ is cli subclasses PipelineStage."""
    cli = importlib.import_module(CLI_MODULE)
    defined = sorted(
        name
        for name, value in vars(cli).items()
        if isinstance(value, type)
        and issubclass(value, PipelineStage)
        and value is not PipelineStage
        and value.__module__ == CLI_MODULE
    )
    assert defined == []


def test_cli_split_files_at_most_1000_lines():
    """REQ-CLISPLIT-BDRABCZUK-2A9646866292: each of the two files exists and holds at most 1000 lines."""
    counts = {path.name: len(path.read_text(encoding="utf-8").splitlines()) for path in SPLIT_FILES if path.exists()}
    measures = os.environ.get("ALM_MEASURES")
    if measures and counts:
        with open(measures, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({MEASURE: max(counts.values())}) + "\n")
    assert sorted(counts) == sorted(path.name for path in SPLIT_FILES), f"missing file(s); found {sorted(counts)}"
    assert max(counts.values()) <= MAX_FILE_LINES, counts


def test_pipeline_stages_import_adds_no_toolchain_module():
    """REQ-CLISPLIT-BDRABCZUK-38095C750F40: importing pipeline_stages alone adds no soma/cortical_tiles/champollion."""
    assert _toolchain_modules_added_by_import(NEW_MODULE) == []


def test_stage_build_args_equal_reference(reference_cli):
    """REQ-CLISPLIT-BDRABCZUK-B3A14E3B263D: each moved stage class builds the argv of its 5911c7a class.

    Only configs whose models source is explicit (hf_enabled true or models_path non-empty) are compared
    (REQ-MODELSRC-BDRABCZUK-74BDF84B5789). The generate_snapshots argv is compared without --bids and the stage 2
    graph selection arguments that REQ-SCANKEY-BDRABCZUK-8FB3B826B148 adds, the stage 1 and 2 argv without the
    --overwrite that REQ-OVERWRITE-BDRABCZUK-C7407129E8AA and -CC323610F4A5 add; the stage 1 argv against the
    reference list plus a last --njobs=<dataset.njobs> (REQ-NTUI-BDRABCZUK-2E28B5218487); every other stage's argv
    in full.
    """
    _assert_same_as_reference(
        reference_cli,
        "build_args",
        pipeline_configs().filter(_explicit_models_source),
        normalise=_build_args_compared,
    )


def test_stage_output_dir_equal_reference(reference_cli):
    """REQ-CLISPLIT-BDRABCZUK-795D691CF5B9: each moved stage class other than stage 1 reports its 5911c7a output folder.

    GenerateMorphologistGraphsStage is left out: its output_dir follows REQ-RUNSTATUS-BDRABCZUK-3874CB78D44D.
    """
    _assert_same_as_reference(reference_cli, "output_dir", skip_classes=("GenerateMorphologistGraphsStage",))


def test_stage1_output_folder_is_morphologist_subjects_folder(tmp_path):
    """REQ-RUNSTATUS-BDRABCZUK-3874CB78D44D: ProgressPoll and the post-stage index read stage 1's output_dir()."""
    root = tmp_path / "datasets_root"
    config = SimpleNamespace(dataset=SimpleNamespace(datasets_root=str(root), morphologist_graphs=""))
    stage = GenerateMorphologistGraphsStage("generate_morphologist_graphs", config, None)

    assert stage.output_dir() == str(root / "derivatives" / "morphologist-6.0")


@pytest.mark.unit
def test_pipeline_forwards_njobs_to_stage1(tmp_path):
    """REQ-NTUI-BDRABCZUK-2E28B5218487: dataset.njobs 7 gives --njobs=7, which the stage 1 parser reads as 7."""
    config = PipelineConfig(
        root_path=str(tmp_path),
        data_path=str(tmp_path / "data"),
        models_path=str(tmp_path / "models"),
        outputs_path=str(tmp_path / "outputs"),
    )
    config.dataset.input_path = str(tmp_path / "raw")  # noqa: V101
    config.dataset.datasets_root = str(tmp_path / "data" / "DS")  # noqa: V101
    config.dataset.njobs = 7  # noqa: V101
    stage = GenerateMorphologistGraphsStage("generate_morphologist_graphs", config, logging.getLogger(LOGGER_NAME))

    args = stage.build_args()

    assert "--njobs=7" in args
    script = GenerateMorphologistGraphs()
    script.parse_args(args)
    assert script.args.njobs == 7
