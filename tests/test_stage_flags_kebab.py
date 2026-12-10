"""Kebab-case options of the six stage scripts, the underscore spelling kept as a deprecated alias
(TASK-KEBAB-BDRABCZUK-581EC778C98D).

Requirements:
- REQ-KEBAB-BDRABCZUK-B82A21831538 stage 2 (run_cortical_tiles.py), -5E1B62C0CD0A stage 3
  (generate_champollion_config.py), -88669EC8C5C4 stage 4 (generate_embeddings.py), -B1245336755E stage 5
  (put_together_embeddings.py), -FA58B23FB063 stage 6 (generate_snapshots.py): each listed flag is declared with a
  deprecated underscore alias, as REQ-KEBAB-BDRABCZUK-2C01B875CA76 (same value), -948D74FFC3A9 (one WARNING for the
  underscore spelling) and -AA978ED3248C (no WARNING for the kebab spelling) define it.
- REQ-KEBAB-BDRABCZUK-D7B1462EBCA5: champollion-pipeline writes the options of a stage command line in kebab-case
  (batch build_args, streaming tiles and combine).
- REQ-KEBAB-BDRABCZUK-3AC73E6E747F: stage messages name no underscore spelling of an aliased flag (the behavioural
  cases; the static check is in tests/test_flags_kebab_only.py).
- REQ-KEBAB-BDRABCZUK-16E9DAE221FE: the refusal of two or more labelling sets names --graph-label
  (DEF-ARGDISC-BDRABCZUK-13E0B38F2670).

The flags run_cortical_tiles forwards to cortical_tiles' own scripts keep cortical_tiles' spelling: not tested here.
"""

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from champollion_pipeline.derivatives_layout import DEFAULT_MASKS_VERSION, compute_region_model_name
from champollion_pipeline.generate_champollion_config import GenerateChampollionConfig
from champollion_pipeline.generate_embeddings import GenerateEmbeddings
from champollion_pipeline.generate_snapshots import GenerateSnapshots
from champollion_pipeline.put_together_embeddings import PutTogetherEmbeddings
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.run_cortical_tiles_graphs import compute_several_sets_message
from champollion_pipeline.run_cortical_tiles_whole_brain import EXCLUDED_NO_GRAPH_FOLDER, exclusion_warning
from champollion_pipeline.snapshot_types.tiles import REGION_GRAPH_ROOT_HINT
from champollion_pipeline.streaming import combine, stages
from tests.log_assertions import PIPELINE_LOGGER_NAME
from tests.main_stage_helpers import capture_stage_argv, load_main_module, stage_paths_config
from tests.streaming_fixtures import make_dataset, make_settings

pytestmark = pytest.mark.unit  # noqa: V107

FLAG_PREFIX = "--"
USAGE_ERROR_STATUS = 2


@dataclass(frozen=True)
class StageFlag:
    """One kebab flag of a stage script, the command line it is parsed on, and the value given to it."""

    script_cls: type
    positionals: tuple[str, ...]
    required: tuple[tuple[str, str], ...]  # the required options of the script, kebab spelling and value
    flag: str
    value: str | None  # None for a store_true flag


def _flags(script_cls, positionals, required, flag_values):
    return [StageFlag(script_cls, positionals, required, flag, value) for flag, value in flag_values]


STAGE2_FLAGS = _flags(
    RunCorticalTiles,
    ("/synthetic/input", "/synthetic/output"),
    (("--path-sk-with-hull", "t1mri/*/default_analysis/segmentation"),),
    [
        ("--path-to-graph", "t1mri/*/default_analysis/folds/3.3/base"),
        ("--graph-label", "auto"),
        ("--path-sk-with-hull", "t1mri/*/default_analysis/segmentation"),
        ("--sk-qc-path", "/synthetic/qc.tsv"),
        ("--sk-qc-input-only", None),
        ("--labelling-session", "deepcnn_session_auto"),
    ],
)
STAGE3_FLAGS = _flags(
    GenerateChampollionConfig,
    ("/synthetic/crops",),
    (("--dataset", "SYNTHETIC"),),
    [("--champollion-loc", "/synthetic/champollion_V1"), ("--external-crops", None)],
)
STAGE4_FLAGS = _flags(
    GenerateEmbeddings,
    ("/synthetic/models", "/synthetic/datasets_root"),
    (),
    [("--cortical-version", "cortical_tiles-2025")],
)
STAGE5_FLAGS = _flags(
    PutTogetherEmbeddings,
    ("/synthetic/embeddings",),
    (("--output-path", "/synthetic/combined"),),
    [("--output-path", "/synthetic/combined_other")],
)
STAGE6_FLAGS = _flags(
    GenerateSnapshots,
    (),
    (("--output-dir", "/synthetic/snapshots"),),
    [
        ("--morphologist-dir", "/synthetic/morphologist"),
        ("--embeddings-dir", "/synthetic/embeddings"),
        ("--cortical-tiles-dir", "/synthetic/crops"),
        ("--output-dir", "/synthetic/snapshots_other"),
        ("--reference-data-dir", "/synthetic/reference"),
        ("--umap-region", "S.C.-sylv."),
        ("--tiles-level", "2"),
        ("--champollion-data-root", "/synthetic/champollion_data"),
        ("--labelling-session", "deepcnn_session_auto"),
        ("--graph-label", "auto"),
    ],
)


def _underscore(flag: str) -> str:
    """The underscore spelling of a kebab flag: --output-path gives --output_path."""
    return FLAG_PREFIX + flag[len(FLAG_PREFIX) :].replace("-", "_")


def _argv(case: StageFlag, spelling: str) -> list[str]:
    """The command line giving the flag under ``spelling``, plus the positionals and the other required options."""
    argv = list(case.positionals)
    for option, value in case.required:
        if option != case.flag:
            argv += [option, value]
    argv.append(spelling)
    if case.value is not None:
        argv.append(case.value)
    return argv


def _parse(case: StageFlag, argv: list[str]):
    """Parse argv with the stage script's own argparse parser; fail (not error) on an argparse rejection."""
    try:
        return case.script_cls().parser.parse_args(argv)
    except SystemExit as stop:
        pytest.fail(f"{case.script_cls.__name__} rejects {argv!r} (SystemExit {stop.code})")


def _alias_warnings(caplog: pytest.LogCaptureFixture, flag: str) -> list[logging.LogRecord]:
    """WARNING records of a champollion_pipeline logger whose message names flag."""
    return [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and (record.name == PIPELINE_LOGGER_NAME or record.name.startswith(PIPELINE_LOGGER_NAME + "."))
        and flag in record.getMessage()
    ]


def _assert_declared_with_alias(case: StageFlag) -> None:
    """Both spellings reach one argparse Action, which shows the kebab spelling only."""
    actions = case.script_cls().parser._option_string_actions
    underscore = _underscore(case.flag)
    assert case.flag in actions, f"{case.script_cls.__name__} declares no {case.flag}"
    assert actions.get(underscore) is actions[case.flag], f"{underscore} is not an alias of {case.flag}"
    assert actions[case.flag].option_strings == [case.flag], actions[case.flag].option_strings


def _assert_same_value(case: StageFlag) -> None:
    kebab = _parse(case, _argv(case, case.flag))
    underscore = _parse(case, _argv(case, _underscore(case.flag)))
    assert vars(underscore) == vars(kebab)


def _assert_warning_only_for_underscore(case: StageFlag, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        _parse(case, _argv(case, _underscore(case.flag)))
    assert len(_alias_warnings(caplog, case.flag)) == 1, [r.getMessage() for r in caplog.records]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _parse(case, _argv(case, case.flag))
    assert _alias_warnings(caplog, case.flag) == []


# stage number -> its flags; the Requirement of each stage's aliases is named beside it
_STAGE_FLAGS = {
    2: STAGE2_FLAGS,  # REQ-KEBAB-BDRABCZUK-B82A21831538
    3: STAGE3_FLAGS,  # REQ-KEBAB-BDRABCZUK-5E1B62C0CD0A
    4: STAGE4_FLAGS,  # REQ-KEBAB-BDRABCZUK-88669EC8C5C4
    5: STAGE5_FLAGS,  # REQ-KEBAB-BDRABCZUK-B1245336755E
    6: STAGE6_FLAGS,  # REQ-KEBAB-BDRABCZUK-FA58B23FB063
}

# One case per stage flag, with the id stage<N>:<kebab flag> (stage2:--path-to-graph).
ALIAS_CASES = [
    pytest.param(case, id=f"stage{stage}:{case.flag}") for stage, flags in _STAGE_FLAGS.items() for case in flags
]


@pytest.mark.parametrize("case", ALIAS_CASES)
def test_flag_declared_with_underscore_alias(case):
    _assert_declared_with_alias(case)


@pytest.mark.parametrize("case", ALIAS_CASES)
def test_underscore_spelling_parses_to_kebab_value(case):
    _assert_same_value(case)


@pytest.mark.parametrize("case", ALIAS_CASES)
def test_alias_warning_only_for_underscore_spelling(case, caplog):
    _assert_warning_only_for_underscore(case, caplog)


# ------------------------------------------- champollion-pipeline forwarding: REQ-KEBAB-BDRABCZUK-D7B1462EBCA5


def _underscore_options(argv: list[str]) -> list[str]:
    """The option names of argv (the text before '=' of each --token) that hold an underscore."""
    names = [token.split("=", 1)[0] for token in argv if token.startswith(FLAG_PREFIX)]
    return [name for name in names if "_" in name]


# stage class in pipeline_stages -> (stage name, script class path patched while the stage runs)
_PIPELINE_STAGES = {
    "RunCorticalTilesStage": ("run_cortical_tiles", "champollion_pipeline.run_cortical_tiles.RunCorticalTiles"),
    "GenerateChampollionConfigStage": (
        "generate_champollion_config",
        "champollion_pipeline.generate_champollion_config.GenerateChampollionConfig",
    ),
    "GenerateEmbeddingsStage": ("generate_embeddings", "champollion_pipeline.generate_embeddings.GenerateEmbeddings"),
    "PutTogetherEmbeddingsStage": (
        "put_together_embeddings",
        "champollion_pipeline.put_together_embeddings.PutTogetherEmbeddings",
    ),
    "GenerateSnapshotsStage": ("generate_snapshots", "champollion_pipeline.generate_snapshots.GenerateSnapshots"),
}


@pytest.fixture(scope="module")
def main_module():
    return load_main_module("_champollion_main_stage_flags_kebab_under_test")


def _forwarding_config(main_module):
    """A config setting every dataset field that champollion-pipeline forwards as a stage option."""
    config = stage_paths_config(main_module)
    dataset = config.dataset
    dataset.hf_enabled = False  # noqa: V101
    dataset.path_to_graph = "t1mri/*/default_analysis/folds/3.3/base"  # noqa: V101
    dataset.labelling_session = "deepcnn_session_auto"  # noqa: V101
    dataset.sk_qc_path = "/synthetic/qc.tsv"  # noqa: V101
    dataset.graph_label = ["manual", "auto"]  # noqa: V101
    dataset.reference_data_path = "/synthetic/reference"  # noqa: V101
    dataset.champollion_data_root = "/synthetic/champollion_data"  # noqa: V101
    return config


@pytest.mark.parametrize("stage_class_name", sorted(_PIPELINE_STAGES))
def test_pipeline_stage_argv_options_are_kebab(main_module, stage_class_name):
    stage_name, script_path = _PIPELINE_STAGES[stage_class_name]
    argv = capture_stage_argv(
        getattr(main_module, stage_class_name),
        script_path,
        stage_name,
        _forwarding_config(main_module),
        "test_stage_flags_kebab",
    )
    assert _underscore_options(argv) == [], f"argv was {argv!r}"


def test_streaming_tiles_argv_options_are_kebab(tmp_path):
    settings = make_settings(tmp_path, tmp_path / "subjects")
    dataset = make_dataset(
        tmp_path,
        path_to_graph="t1mri/*/default_analysis/folds/3.3/base",
        path_sk_with_hull="t1mri/*/default_analysis/segmentation",
        masks_version="synthetic_masks",
        sk_qc_path="/synthetic/qc.tsv",
        graph_label=["auto"],
    )
    argv = stages._cortical_tiles_argv("/synthetic/input", "/synthetic/output", settings, dataset)
    assert _underscore_options(argv) == [], f"argv was {argv!r}"


def test_streaming_combine_argv_options_are_kebab(tmp_path, monkeypatch):
    source = tmp_path / "region_embeddings"
    source.mkdir()
    script_cls = MagicMock()
    script_cls.return_value.run.return_value = 0
    monkeypatch.setattr(combine, "PutTogetherEmbeddings", script_cls)
    dataset = make_dataset(tmp_path, embeddings_path=str(source), datasets_root=str(tmp_path / "datasets_root"))

    combine.run_combine(make_settings(tmp_path, tmp_path / "subjects"), dataset)

    argv = list(script_cls.return_value.parse_args.call_args[0][0])
    assert _underscore_options(argv) == [], f"argv was {argv!r}"


# ----------------------------------------------------------- stage messages: REQ-KEBAB-BDRABCZUK-3AC73E6E747F


def test_whole_brain_exclusion_warning_names_kebab_flag():
    message = exclusion_warning(
        {EXCLUDED_NO_GRAPH_FOLDER: ["sub-01"]}, "t1mri/*/default_analysis/folds/3.3/base", ("deepcnn_session_auto",)
    )
    assert "--path-to-graph" in message, message
    assert "--path_to_graph" not in message, message


def test_external_crops_refusal_names_kebab_flag(capsys):
    region_masks = [f"{compute_region_model_name('S.C.-sylv.', side)}={DEFAULT_MASKS_VERSION}" for side in ("left",)]
    argv = ["/synthetic/crops", "--dataset", "SYNTHETIC", "--external_crops", "--region-masks", *region_masks]

    with pytest.raises(SystemExit) as stop:
        GenerateChampollionConfig().parse_args(argv)

    message = capsys.readouterr().err
    assert stop.value.code == USAGE_ERROR_STATUS, message
    assert "--external-crops cannot be given together with --region-masks" in message, message
    assert "--external_crops" not in message, message


def test_region_graph_root_hint_names_kebab_flag():
    assert "--champollion-data-root" in REGION_GRAPH_ROOT_HINT
    assert "--champollion_data_root" not in REGION_GRAPH_ROOT_HINT


# --------------------------------------- labelling sets refusal: REQ-KEBAB-BDRABCZUK-16E9DAE221FE (DEF 13E0B38F2670)


def test_several_labelling_sets_message_names_graph_label_kebab():
    listing = SimpleNamespace(several_sets={"sub-01": ("default_session_auto", "long_session_auto")})

    message = compute_several_sets_message(listing)

    assert "--graph-label" in message, message
    assert "--graph_label" not in message, message
