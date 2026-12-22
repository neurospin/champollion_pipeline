#!/usr/bin/env python3
"""
Pipeline configuration: DatasetConfig, PipelineConfig and ConfigLoader (YAML load and save).
"""

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from champollion_pipeline.derivatives_layout import DEFAULT_MASKS_VERSION
from champollion_pipeline.models.defaults import DEFAULT_CHECKPOINT_EPOCH
from champollion_pipeline.utils.file_backup import replace_keeping_backup

logger = logging.getLogger(__name__)

# Dataset config keys that no longer exist; old YAML files still carrying them load with a warning.
_REMOVED_DATASET_KEYS = {
    "use_best_model": "it had no effect; set dataset.checkpoint_epoch to choose the training epoch whose "
    "checkpoint is evaluated",
    "use_last_checkpoint": "replaced by dataset.checkpoint_epoch (training epoch N, 0-based, of the Lightning "
    "checkpoint epoch=N-step=*.ckpt to evaluate; default 80)",
}

# Dataset keys of fields removed after a release, which a --config file (a 1.0.0 replay file among them) may still
# hold: dropped silently at load, kept in the file or taken out of it by removed_config_keys (main.py).
_RETIRED_DATASET_KEYS: tuple[str, ...] = ("path_sk_with_hull",)

# Dataset fields never written by save_to_yaml: secrets, supplied through the environment (REQ-HFTOKEN-01).
_UNSAVED_DATASET_KEYS = ("hf_token",)

# DatasetConfig fields that narrow graph selection: each an anchored-start regex on the ses-, run- or ana- folder name.
GRAPH_SELECTION_FIELDS = ("session", "run", "analysis")


@dataclass
class DatasetConfig:
    """Configuration for dataset processing."""

    name: str = "example_dataset"
    dataset_localization: str = "local"  # noqa: V107 - YAML config field
    datasets_root: str = ""
    datasets: list[str] = field(default_factory=lambda: ["example"])  # noqa: V107 - YAML config field
    labels: list[str] = field(default_factory=lambda: ["Sex"])  # noqa: V107 - YAML config field

    # Paths
    input_path: str = ""  # noqa: V107 - YAML config field
    # None: detect the kind; "t1" or "morphologist" answers the input kind question in advance (replay keeps it)
    input_kind: str | None = None
    morphologist_graphs: str = ""  # noqa: V107 - YAML config field
    cortical_tiles_output: str = ""  # noqa: V107 - YAML config field
    crops_path: str = ""
    embeddings_path: str = ""

    # Processing parameters
    njobs: int = 22
    # True: stage 1 judges each .nii.gz input by its gzip ISIZE trailer (--trailer-input-check); False: the full check
    trailer_input_check: bool = False
    # True: stage 1 runs Morphologist's sulcal recognition (labelled graphs); False: it gets --no-sulcal-recognition
    sulcal_recognition: bool = True
    # None: no graph folder path, stage 2 finds the graphs by graph discovery (set for a Morphologist input)
    path_to_graph: str | None = "t1mri/*/default_analysis/folds/3.3/base"
    sk_qc_path: str = ""
    masks_version: str = DEFAULT_MASKS_VERSION
    # NAME=VERSION entries, one Mask version per region model name: stages 2 to 4 get them as --region-masks, no --masks
    region_masks: list[str] = field(default_factory=list)
    skel_seed: int | None = None  # None: the skel_seed in <derivatives>/pipeline_loop_2mm.json
    labelling_session: str = ""  # "": run_cortical_tiles picks the session per subject
    # []: no --graph_label; else labels (the text after the last underscore of a graph folder name) in priority order:
    # each subject folder of several labelling sets keeps the first one it holds
    graph_label: list[str] = field(default_factory=list)
    # "": no filter; else a regex matched at the start of the ses-, run- or ana- folder name (select_graphs filters)
    session: str = ""
    run: str = ""
    analysis: str = ""
    # "": no file; else a TSV (participant_id, acquisition, graph_label, graph_folder): stage 2 keeps, per named subject
    # folder, the acquisitions on its lines (outside BIDS mode), that labelling set and those graph folders alone
    scan_choices: str = ""
    # []: no default; else acquisition folder names in priority order: outside BIDS mode each undecided classic subject
    # folder takes the first one --session keeps there (--scan-choices lines first)
    acquisition_default: list[str] = field(default_factory=list)
    model: str = ""  # "": combine every model id; else only that model id (put_together_embeddings --model)

    # Region filter (empty = all 56 regions)
    regions: list[str] = field(default_factory=list)

    # Embeddings parameters
    classifier_name: str = "svm"  # noqa: V107 - YAML config field
    overwrite: bool = False
    embeddings_only: bool = False  # noqa: V107 - YAML config field
    checkpoint_epoch: int = DEFAULT_CHECKPOINT_EPOCH
    # '<id>=N' strings, one per model id: stage 4 gets each as --checkpoint-epoch <id>=N after the bare default
    checkpoint_epochs: list[str] = field(default_factory=list)
    # One output folder per model: forwarded to stage 4 as --per-model-folders
    per_model_folders: bool = False
    models_cache: str | None = None  # None: <datasets_root>/derivatives/champollion_V1/models_cache
    subsets: list[str] = field(default_factory=lambda: ["full"])  # noqa: V107 - YAML config field
    epochs: list[int | None] = field(default_factory=lambda: [None])  # noqa: V107 - YAML config field
    split: str = "random"
    cv: int = 5  # noqa: V107 - YAML config field
    splits_basedir: str | None = None  # noqa: V107 - YAML config field
    idx_region_evaluation: int | None = None  # noqa: V107 - YAML config field
    short_name: str = "eval"  # noqa: V107 - YAML config field

    # HuggingFace parameters
    hf_enabled: bool = False
    hf_repo_id: str | None = None  # noqa: V107 - YAML config field
    hf_token: str | None = None

    # Unused: no stage reads it. Kept so existing YAML files that set it still load.
    config_path: str | None = None

    # CPU mode (disable CUDA)
    cpu: bool = False

    # BIDS database layout (subjects/sub-*/ses-*/...)
    bids: bool = False

    # Deprecated, no effect (cortical_tiles matches subject folders exactly); kept so a replayed config parses
    allow_prefix_ids: bool = False

    # Run on when the given Mask version or per-region map differs from the local model set's; forwarded to stage 4
    allow_version_mismatch: bool = False

    # True: a --config file holding a removed key runs as is (key ignored, file unchanged) and stage 2 gets
    # --allow-removed-keys
    allow_removed_keys: bool = False

    # Snapshots parameters
    snapshots_path: str = ""
    reference_data_path: str = ""  # noqa: V107 - YAML config field
    champollion_data_root: str | None = None


def graph_selection_filters(dataset: DatasetConfig) -> dict[str, str]:
    """The select_graphs filters of dataset: one entry per non-empty field among session, run and analysis.

    Values unchanged, keys in GRAPH_SELECTION_FIELDS order; {} when all three are empty. No validation: a run checks
    the values once with check_graph_selection_filters.
    """
    values = {name: getattr(dataset, name) for name in GRAPH_SELECTION_FIELDS}
    return {name: value for name, value in values.items() if value != ""}


class GraphSelectionFilterError(ValueError):
    """A session, run or analysis value of DatasetConfig that is not a valid regular expression."""


def check_graph_selection_filters(dataset: DatasetConfig) -> None:
    """Raise GraphSelectionFilterError naming the option of the first non-empty filter value re.compile refuses."""
    for name, value in graph_selection_filters(dataset).items():
        try:
            re.compile(value)
        except re.error as re_error:
            raise GraphSelectionFilterError(
                f"--{name} {value!r} (dataset.{name}) is not a valid regular expression: {re_error}"
            ) from re_error


def find_retired_dataset_keys(config_path: str) -> list[str]:
    """The _RETIRED_DATASET_KEYS members the top-level dataset mapping of the YAML file holds, named-set order.

    An unreadable file, invalid YAML, or a document or dataset value that is not a mapping: [] (load_from_yaml
    reports those).
    """
    try:
        with open(config_path, encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return []
    dataset_dict = config_dict.get("dataset") if isinstance(config_dict, dict) else None
    if not isinstance(dataset_dict, dict):
        return []
    return [key for key in _RETIRED_DATASET_KEYS if key in dataset_dict]


def _find_dataset_pair(root: yaml.Node | None, key: str) -> tuple[yaml.Node, yaml.Node] | None:
    """The (key node, value node) pair named key of the block-style dataset mapping of root; None otherwise."""
    if not isinstance(root, yaml.MappingNode):
        return None
    for key_node, value_node in root.value:
        if key_node.value != "dataset" or not isinstance(value_node, yaml.MappingNode) or value_node.flow_style:
            continue
        for item_key, item_value in value_node.value:
            if item_key.value == key:
                return item_key, item_value
    return None


def _remove_key_lines(text: str, key: str) -> str | None:
    """text without the lines of the block-style dataset.<key> entry; None when the layout does not allow it.

    Allowed: only spaces precede the key on its line, and only spaces or a # comment follow the value on its last
    line. Every other byte of text is kept.
    """
    found = _find_dataset_pair(yaml.compose(text), key)
    if found is None:
        return None
    key_node, value_node = found
    lines = text.splitlines(keepends=True)
    first = key_node.start_mark.line
    if lines[first][: key_node.start_mark.column].strip(" "):
        return None
    end = value_node.end_mark
    is_at_line_start = end.column == 0 and end.line > first
    last = end.line - 1 if is_at_line_start else end.line
    rest = "" if is_at_line_start or last >= len(lines) else lines[last][end.column :].strip()
    if rest and not rest.startswith("#"):
        return None
    return "".join(lines[:first] + lines[last + 1 :])


def remove_dataset_key(config_path: str, key: str) -> str:
    """Take dataset.<key> out of the YAML file, a backup kept beside it; return the backup path.

    The lines of the entry are removed when the layout allows it and the result loads as the former mapping without
    the key; else the mapping without the key is dumped again. An OSError propagates with the file unchanged and no
    backup left.
    """
    with open(config_path, encoding="utf-8") as f:
        text = f.read()
    expected = yaml.safe_load(text)
    del expected["dataset"][key]
    new = _remove_key_lines(text, key)
    if new is None or yaml.safe_load(new) != expected:
        new = yaml.safe_dump(expected, default_flow_style=False, sort_keys=False)
    return replace_keeping_backup(config_path, new.encode("utf-8"))


@dataclass
class PipelineConfig:
    """Configuration for pipeline execution."""

    # Root paths
    root_path: str = str(Path(__file__).parents[2])
    data_path: str = ""
    models_path: str = ""
    outputs_path: str = ""  # noqa: V107 - YAML config field
    champollion_v1_path: str = ""

    # Pipeline stages to execute
    stages: dict[str, bool] = field(
        default_factory=lambda: {
            "generate_morphologist_graphs": False,
            "run_cortical_tiles": False,
            "generate_champollion_config": False,
            "generate_embeddings": True,
            "put_together_embeddings": False,
            "generate_snapshots": False,
        }
    )

    # Stage dependencies
    dependencies: dict[str, list[str]] = field(
        default_factory=lambda: {
            "generate_morphologist_graphs": [],
            "run_cortical_tiles": ["generate_morphologist_graphs"],
            "generate_champollion_config": ["run_cortical_tiles"],
            "generate_embeddings": ["generate_champollion_config"],
            "put_together_embeddings": ["generate_embeddings"],
            "generate_snapshots": ["put_together_embeddings"],
        }
    )

    # Execution settings
    mode: str = "sequential"
    n_workers: int = 0  # 0 means use os.cpu_count()
    worker_timeout: int = 7200  # seconds per worker
    stop_on_error: bool = True  # noqa: V107 - YAML config field
    verbose: bool = False
    # Stage 1 soma-workflow scheduling (--swf); unrelated to mode (sequential|streaming)
    parallel: bool = False

    # Logging
    log_level: str = "INFO"  # noqa: V107 - YAML config field
    log_dir: str = ""  # noqa: V107 - YAML config field
    log_to_file: bool = True  # noqa: V107 - YAML config field
    log_to_console: bool = True  # noqa: V107 - YAML config field
    # Run-log directory of the in-process stages: "" = each stage's default_log_path(), None = no run log.
    log: str | None = None  # noqa: V107 - YAML config field
    # Profiling output directory forwarded to every stage as --profile (opt-in): None or "" = off.
    profile_dir: str | None = None  # noqa: V107 - YAML config field

    # Dataset configuration
    dataset: DatasetConfig = field(default_factory=DatasetConfig)


class ConfigLoader:
    """Load and manage pipeline configuration."""

    @staticmethod
    def load_from_yaml(config_path: str) -> PipelineConfig:
        """Load configuration from YAML file."""
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)

        return ConfigLoader._dict_to_config(config_dict)

    @staticmethod
    def read_dataset_keys(config_path: str) -> frozenset[str]:
        """The keys of the dataset mapping of the YAML file at config_path, as written; empty when it has none.

        Tells a value the file gives (masks_version, region_masks) from a DatasetConfig default.
        """
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)
        dataset_dict = config_dict.get("dataset") if isinstance(config_dict, dict) else None
        return frozenset(dataset_dict) if isinstance(dataset_dict, dict) else frozenset()

    @staticmethod
    def _dict_to_config(config_dict: dict) -> PipelineConfig:
        """Convert dictionary to PipelineConfig object."""
        # Extract dataset config
        dataset_dict = config_dict.pop("dataset", {})
        for key, hint in _REMOVED_DATASET_KEYS.items():
            if key in dataset_dict:
                dataset_dict.pop(key)
                logger.warning("Ignoring removed config key dataset.%s: %s", key, hint)
        for key in _RETIRED_DATASET_KEYS:
            dataset_dict.pop(key, None)
        if isinstance(dataset_dict.get("graph_label"), str):  # an older config: one label, "" for none
            dataset_dict["graph_label"] = [dataset_dict["graph_label"]] if dataset_dict["graph_label"] else []
        dataset_config = DatasetConfig(**dataset_dict)

        # Create pipeline config
        pipeline_config = PipelineConfig(**config_dict, dataset=dataset_config)

        return pipeline_config

    @staticmethod
    def save_to_yaml(config: PipelineConfig, output_path: str, omit: tuple[str, ...] | None = None):
        """Save configuration to YAML file, leaving out the keys named in omit ("key" or "dataset.key")."""
        config_dict = asdict(config)
        for key in _UNSAVED_DATASET_KEYS:
            config_dict["dataset"].pop(key, None)
        for dotted in omit or ():
            section, _, key = dotted.rpartition(".")
            (config_dict[section] if section else config_dict).pop(key, None)

        with open(output_path, "w") as f:
            yaml.safe_dump(config_dict, f, default_flow_style=False, sort_keys=False)
        if config.dataset.hf_token:
            logger.warning(
                f"dataset.hf_token not written to {output_path}; set the HF_TOKEN environment variable instead."
            )
