"""Test helper: the PipelineConfig main.py builds, its checkout, outputs and models cache moved under tmp_path."""

from pathlib import Path

from champollion_pipeline import cli
from champollion_pipeline.config import PipelineConfig
from tests.test_models_source_resolver import MASKS, make_checkout


def cli_config(tmp_path: Path, *argv: str) -> PipelineConfig:
    """The PipelineConfig main.py builds for argv, its checkout moved to tmp_path/checkout, its cache under tmp_path."""
    args = cli.ChampollionPipeline().parse_args(list(argv))
    config = cli._load_config(args)
    cli._apply_cli_overrides(config, args, from_default=not args.config)
    config.root_path = str(make_checkout(tmp_path))  # noqa: V101
    config.outputs_path = str(tmp_path / "outputs")  # noqa: V101
    dataset = config.dataset
    dataset.datasets_root = str(tmp_path / "data" / "DS")  # noqa: V101
    dataset.models_cache = str(tmp_path / "models_cache")  # noqa: V101
    dataset.masks_version = MASKS  # noqa: V101
    dataset.hf_enabled = False  # noqa: V101
    return config
