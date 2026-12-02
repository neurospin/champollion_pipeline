#!/usr/bin/env python3
"""
Tests for the dataset.graph_label setting of the main.py pipeline config
(ARGDISC epic: the labelling sets, in priority order, that run_cortical_tiles --graph_label prefers when a subject
folder holds the graphs of several labelling sets; an empty list passes no --graph_label, so the default behaviour is
unchanged).

TASK-ARGDISC-BDRABCZUK-62ACD28D4BFD, user answer 2026-12-02 12:25 (Q1): "dataset.graph_label becomes a list[str],
default []. Each --graph-label value is appended in command-line order. Stage 2 (run_cortical_tiles --graph_label, now
repeatable) and each streaming scan command get one --graph_label per value, in order. An older replay config holding a
plain string is read as a 1-item list." User answer 2026-12-02 13:30: "An old replay config with graph_label: \"\" is
read as []." A value is a label, the text after the last underscore of a graph folder name (default_session_auto ->
auto), not a folder name; --labelling_session keeps its own setting.

These Requirements supersede the str-typed ones. Ids below are the roots (the old ids), then the head this Task
recorded:
- REQ-ARGDISC-BDRABCZUK-4F5CD3E73EA0 (head 1B5E8536A750): DatasetConfig declares graph_label: list[str], default [].
- REQ-ARGDISC-BDRABCZUK-E5A932661721 (head 51A580F0FE33): repeated --graph-label values fill the list in order.
- REQ-ARGDISC-BDRABCZUK-A8F9900D8C55 (head 7039E8C18CF5): RunCorticalTilesStage passes one --graph_label per value.
- REQ-ARGDISC-BDRABCZUK-D817C6245667 (head E0A9877D66FD): no --graph_label while the list is empty.
- REQ-ARGDISC-BDRABCZUK-962837743648 (head FC5A6234DFED): each streaming scan command gets one --graph_label per
  value.
- REQ-ARGDISC-BDRABCZUK-BA2D95E6FF2D (head 8A84F3071EAC): no --graph_label in streaming scan commands while empty.
- REQ-ARGDISC-BDRABCZUK-4F01E82919BB (head 2BC7F9F5207A): a YAML list is loaded as that list.
- REQ-ARGDISC-BDRABCZUK-7BA3CF1847B4 (head C19C50E1EB5F): save_to_yaml writes the list.
New roots beside them: REQ-ARGDISC-BDRABCZUK-F69C7B457E4C (an old non-empty string is a one-item list) and
REQ-ARGDISC-BDRABCZUK-1137BDB30C21 (an old empty string is an empty list).

The stage 2 argv is parsed with the real RunCorticalTiles parser.
main.py lives at the repo root (not inside the installed package): cli.py is loaded by file path under a private name.
"""

import argparse
import dataclasses
import typing

import pytest
import yaml

from champollion_pipeline.cli_options import add_config_arguments, apply_config_arguments
from champollion_pipeline.config import DatasetConfig
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.streaming.settings import StreamingSettings
from champollion_pipeline.streaming.stages import _cortical_tiles_argv
from tests.main_stage_helpers import load_main_module, option_values, tiles_config, tiles_stage_argv

GRAPH_LABEL_OPTION = "--graph_label"
MAIN_GRAPH_LABEL_OPTION = "--graph-label"
CONFIGURED_LABELS = ["v2", "auto"]  # priority order; "auto" sorts before "v2", so order is checked
OLD_STRING_LABEL = "auto"

REQ_FIELD = "REQ-ARGDISC-BDRABCZUK-4F5CD3E73EA0"
REQ_CLI = "REQ-ARGDISC-BDRABCZUK-E5A932661721"
REQ_FORWARD = "REQ-ARGDISC-BDRABCZUK-A8F9900D8C55"
REQ_NO_FORWARD = "REQ-ARGDISC-BDRABCZUK-D817C6245667"
REQ_STREAM = "REQ-ARGDISC-BDRABCZUK-962837743648"
REQ_STREAM_EMPTY = "REQ-ARGDISC-BDRABCZUK-BA2D95E6FF2D"
REQ_LOAD_LIST = "REQ-ARGDISC-BDRABCZUK-4F01E82919BB"
REQ_LOAD_OLD_STRING = "REQ-ARGDISC-BDRABCZUK-F69C7B457E4C"
REQ_LOAD_OLD_EMPTY = "REQ-ARGDISC-BDRABCZUK-1137BDB30C21"
REQ_SAVE = "REQ-ARGDISC-BDRABCZUK-7BA3CF1847B4"


@pytest.fixture
def main_module():
    return load_main_module("_champollion_main_graph_label_config_under_test")


def _loaded_graph_label(main_module, tmp_path, dataset_mapping):
    """dataset.graph_label that load_from_yaml returns for a YAML file holding dataset_mapping."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump({"dataset": dataset_mapping}))
    dataset = main_module.ConfigLoader.load_from_yaml(str(config_file)).dataset
    return getattr(dataset, "graph_label", "<no attribute>")


def _saved_dataset(main_module, tmp_path, config):
    """The dataset mapping that save_to_yaml writes for config."""
    output = tmp_path / "saved.yaml"
    main_module.ConfigLoader.save_to_yaml(config, str(output))
    return yaml.safe_load(output.read_text())["dataset"]


@pytest.mark.unit
class TestDatasetConfigGraphLabelDefault:
    def test_graph_label_field_defaults_to_empty_list(self):
        """The DatasetConfig dataclass declares graph_label: list[str], an empty list by default."""
        fields = {f.name: f for f in dataclasses.fields(DatasetConfig)}
        assert "graph_label" in fields, f"{REQ_FIELD}: DatasetConfig declares no graph_label field"
        assert typing.get_type_hints(DatasetConfig)["graph_label"] == list[str], REQ_FIELD
        assert DatasetConfig().graph_label == [], f"{REQ_FIELD}: default is {DatasetConfig().graph_label!r}"


@pytest.mark.unit
class TestYamlGraphLabel:
    def test_graph_label_list_is_loaded(self, main_module, tmp_path):
        loaded = _loaded_graph_label(main_module, tmp_path, {"graph_label": CONFIGURED_LABELS})

        assert loaded == CONFIGURED_LABELS, f"{REQ_LOAD_LIST}: loaded {loaded!r}"

    def test_old_string_graph_label_is_a_one_item_list(self, main_module, tmp_path):
        loaded = _loaded_graph_label(main_module, tmp_path, {"graph_label": OLD_STRING_LABEL})

        assert loaded == [OLD_STRING_LABEL], f"{REQ_LOAD_OLD_STRING}: loaded {loaded!r}"

    def test_old_empty_string_graph_label_is_an_empty_list(self, main_module, tmp_path):
        loaded = _loaded_graph_label(main_module, tmp_path, {"graph_label": ""})

        assert loaded == [], f"{REQ_LOAD_OLD_EMPTY}: loaded {loaded!r}"

    def test_graph_label_list_is_written_under_dataset(self, main_module, tmp_path):
        config = main_module.PipelineConfig()
        config.dataset.graph_label = list(CONFIGURED_LABELS)

        saved = _saved_dataset(main_module, tmp_path, config).get("graph_label", "<no key>")

        assert saved == CONFIGURED_LABELS, f"{REQ_SAVE}: wrote {saved!r}"

    def test_default_config_writes_empty_graph_label_list(self, main_module, tmp_path):
        saved = _saved_dataset(main_module, tmp_path, main_module.PipelineConfig()).get("graph_label", "<no key>")

        assert saved == [], f"{REQ_SAVE}: wrote {saved!r}"


@pytest.mark.unit
class TestGraphLabelArgument:
    """The --graph-label argument of main.py fills dataset.graph_label (CLI first; the YAML is for replay)."""

    @staticmethod
    def _apply(main_module, argv):
        parser = argparse.ArgumentParser(add_help=False)
        add_config_arguments(parser)
        config = main_module.PipelineConfig()
        apply_config_arguments(config, parser.parse_args(argv))
        return config

    def test_repeated_argument_fills_the_list_in_order(self, main_module):
        argv = [token for label in CONFIGURED_LABELS for token in (MAIN_GRAPH_LABEL_OPTION, label)]

        config = self._apply(main_module, argv)

        assert getattr(config.dataset, "graph_label", "<no attribute>") == CONFIGURED_LABELS, REQ_CLI

    def test_absent_argument_keeps_the_empty_list(self, main_module):
        config = self._apply(main_module, [])

        assert getattr(config.dataset, "graph_label", "<no attribute>") == [], REQ_CLI


def _graph_label_parsed(argv):
    """graph_label of the real RunCorticalTiles parser for argv; a rejected argv is a failure, not an error."""
    try:
        return RunCorticalTiles().parse_args(argv).graph_label
    except SystemExit as exc:
        pytest.fail(f"RunCorticalTiles parser rejected {argv!r} (SystemExit {exc.code})")


@pytest.mark.unit
class TestRunCorticalTilesStageGraphLabelArgv:
    def test_one_graph_label_option_per_value_in_order(self, main_module):
        config = tiles_config(main_module)
        config.dataset.graph_label = list(CONFIGURED_LABELS)  # noqa: V101

        argv = [str(t) for t in tiles_stage_argv(main_module, config, "test_main_graph_label_config")]

        assert option_values(argv, GRAPH_LABEL_OPTION) == CONFIGURED_LABELS, f"{REQ_FORWARD}: argv was {argv!r}"
        assert _graph_label_parsed(argv) == CONFIGURED_LABELS, REQ_FORWARD

    def test_empty_graph_label_passes_no_option(self, main_module):
        config = tiles_config(main_module)
        config.dataset.graph_label = []  # noqa: V101

        argv = [str(t) for t in tiles_stage_argv(main_module, config, "test_main_graph_label_config")]

        assert option_values(argv, GRAPH_LABEL_OPTION) == [], f"{REQ_NO_FORWARD}: argv was {argv!r}"
        assert not _graph_label_parsed(argv), REQ_NO_FORWARD


def _streaming_argv(tmp_path, dataset):
    settings = StreamingSettings(
        subjects_dir=str(tmp_path / "subjects"),
        output_dir=str(tmp_path / "out"),
        log_dir=str(tmp_path / "logs"),
        n_workers=1,
    )
    return [str(t) for t in _cortical_tiles_argv(str(tmp_path / "in"), str(tmp_path / "out"), settings, dataset)]


@pytest.mark.unit
class TestStreamingStageGraphLabelArgv:
    def test_one_graph_label_option_per_value_in_order(self, tmp_path):
        dataset = DatasetConfig()
        dataset.graph_label = list(CONFIGURED_LABELS)  # noqa: V101

        argv = _streaming_argv(tmp_path, dataset)

        assert option_values(argv, GRAPH_LABEL_OPTION) == CONFIGURED_LABELS, f"{REQ_STREAM}: argv was {argv!r}"

    def test_empty_graph_label_passes_no_option(self, tmp_path):
        dataset = DatasetConfig()
        dataset.graph_label = []  # noqa: V101

        argv = _streaming_argv(tmp_path, dataset)

        assert option_values(argv, GRAPH_LABEL_OPTION) == [], f"{REQ_STREAM_EMPTY}: argv was {argv!r}"
