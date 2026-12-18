"""Replay config of a main.py run: the effective configuration written to <logs folder>/replay_<timestamp>.yaml.

main.py calls write_replay_config once per run (sequential, streaming, --plan), before it hands the PipelineConfig to
PipelineOrchestrator or run_parallel_pipeline, so that `main.py --config <replay file>` runs the same configuration
again without its command-line arguments. The file holds the command line, the inference and the --config YAML merged,
with path fields made absolute; root_path, dependencies, dataset.config_path and dataset.hf_token stay out of it (a run
that used --env needs --env again).

Inputs:
    PipelineConfig: the effective configuration of the run, from main.py (command line, inference, --config YAML).
    Working directory of main.py: the anchor of relative path fields.

Outputs:
    <logs folder>/replay_<YYYYmmdd-HHMMSS>.yaml, the logs folder being log_dir, else <datasets_root>/derivatives/.log,
    else <outputs_path>/.log, else the --log DIR folder (logs_folder): the replay file, read back by main.py --config
    through ConfigLoader.load_from_yaml. When it cannot be written, one warning names its path and the error and the
    run goes on. With no logs folder at all, LogsFolderMissing is raised before anything is written.

```mermaid
flowchart LR
    main[main.py] -.calls.-> this[replay_config.py]
    cfg[(effective PipelineConfig)] --> this
    this --> replay[(logs folder/replay_YYYYmmdd-HHMMSS.yaml)]
    replay --> rerun[main.py --config replay file]
```
"""

import copy
import logging
import os
from datetime import datetime
from pathlib import Path

from champollion_pipeline.config import ConfigLoader, PipelineConfig
from champollion_pipeline.derivatives_layout import RUN_LOG_DIRNAME, compute_run_logs_dir

logger = logging.getLogger(__name__)

# Path fields made absolute: PipelineConfig then DatasetConfig. path_to_graph and path_sk_with_hull stay relative
# (they are relative to each subject folder).
_PIPELINE_PATH_FIELDS = (
    "data_path",
    "models_path",
    "outputs_path",
    "champollion_v1_path",
    "log_dir",
    "log",
    "profile_dir",
)
_DATASET_PATH_FIELDS = (
    "datasets_root",
    "input_path",
    "morphologist_graphs",
    "cortical_tiles_output",
    "crops_path",
    "embeddings_path",
    "sk_qc_path",
    "models_cache",
    "splits_basedir",
    "snapshots_path",
    "reference_data_path",
    "champollion_data_root",
    "scan_choices",
)
# Keys ConfigLoader.save_to_yaml would write but a replay leaves out (dataset.hf_token it never writes);
# dataset.acquisition_default: the rule is not stored, the answers file holds its per-subject result
# (REQ-ARGDISC-BDRABCZUK-F2A330948392).
_EXEMPT_KEYS = ("root_path", "dependencies", "dataset.config_path", "dataset.acquisition_default")
_STAMP_FORMAT = "%Y%m%d-%H%M%S"
_LOGS_FOLDER_MISSING_TEXT = (
    "no logs folder for this run: give --log <PATH>, --log-dir (log_dir) or a datasets root "
    "(OUTPUT, --datasets-root or dataset.datasets_root)"
)


class LogsFolderMissing(ValueError):
    """A run with no logs folder: log_dir, dataset.datasets_root, outputs_path and log are all empty."""


def logs_folder(config: PipelineConfig) -> Path:
    """The logs folder of the run, made absolute against the working directory; creates, writes and logs nothing.

    The first that applies: log_dir; <datasets_root>/derivatives/.log (the folder of main.py's bare --log run log);
    <outputs_path>/.log; log (--log DIR, the folder of the per-stage logs). The single default of pipeline.log, the
    replay file, the scan choices file and the streaming logs; never the working directory.

    Raises:
        LogsFolderMissing: log_dir, dataset.datasets_root, outputs_path and log are all empty.
    """
    if config.log_dir:
        folder = config.log_dir
    elif config.dataset.datasets_root:
        folder = compute_run_logs_dir(config.dataset.datasets_root)
    elif config.outputs_path:
        folder = os.path.join(config.outputs_path, RUN_LOG_DIRNAME)
    elif config.log:
        folder = config.log
    else:
        raise LogsFolderMissing(_LOGS_FOLDER_MISSING_TEXT)
    return Path(os.path.abspath(folder))


def write_replay_config(config: PipelineConfig) -> str:  # noqa: V103 - used by main.py
    """Write the replay file of config to the run's logs folder and return its path; config is left unchanged.

    The name is replay_<local time of writing, seconds>.yaml: a second run of the same second and folder overwrites it.
    OSError (folder or file not writable) is not raised: one warning names the path and the error, the path tried is
    returned and the run goes on. LogsFolderMissing (no logs folder at all) is raised before anything is written.
    """
    assert config is not None, "replay_config.write_replay_config pre: config is not None"
    effective = copy.deepcopy(config)
    _make_paths_absolute(effective)
    folder = logs_folder(effective)
    result = str(folder / f"replay_{datetime.now().strftime(_STAMP_FORMAT)}.yaml")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        # save_to_yaml drops dataset.hf_token and warns when one was set
        ConfigLoader.save_to_yaml(effective, result, omit=_EXEMPT_KEYS)
    except OSError as error:
        logger.warning("Replay config not written to %s: %s", result, error)
    else:
        logger.info("Replay config written to %s", result)
    assert len(result) > 0, "replay_config.write_replay_config post: len(result) > 0"
    return result


def _make_paths_absolute(config: PipelineConfig) -> None:
    """Make, in place, every relative non-empty path field absolute against the working directory."""
    for owner, names in ((config, _PIPELINE_PATH_FIELDS), (config.dataset, _DATASET_PATH_FIELDS)):
        for name in names:
            value = getattr(owner, name)
            if isinstance(value, str) and value:
                setattr(owner, name, os.path.abspath(value))
