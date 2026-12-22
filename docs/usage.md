# Usage

The pipeline runs in 6 stages: T1 MRI → sulcal graphs → region crops → config → embeddings → combined embeddings → snapshots.

The default Mask version is `canonical_corrected_26_1` (a breaking change: it was `canonical_25`). Pass `--masks canonical_25` to work on an old dataset or to rerun it with the old masks; `champollion-purge` and `champollion-prune` need `--masks canonical_25` for an old tree. Stage 2 stops with an error when a `canonical_corrected_26_1` mask is missing. UMAP snapshots (stage 6) stay opt-in through `--reference-data-dir` and need a locally fitted reference of the same Mask version. See [Mask versions](#mask-versions).

Each stage script declares its options in kebab-case, such as `--output-path`; it still accepts the underscore spelling of such a flag as a deprecated alias, which logs one WARNING naming the kebab-case spelling.

## champollion-pipeline reference

`champollion-pipeline` runs the six stages in one command, from T1 files or from Morphologist outputs.
`champollion-pipeline --help` prints the options below.

### Examples

From T1 files (stage 1 runs Morphologist; without `OUTPUT`, every derivative is written below `<data_path>/<dataset name>`, never below the input folder, which is only read):

```bash
champollion-pipeline /data/myproject/rawdata --input-kind t1 --njobs 8 --log
```

From Morphologist outputs (stage 1 is skipped; the Morphologist subjects folder is only read; without `OUTPUT`, stages 2 to 6 write below `<data_path>/<dataset name>`):

```bash
champollion-pipeline /data/myproject/derivatives/morphologist-6.0 --input-kind morphologist \
    --masks-version canonical_25 --reference-data-path reference_data/
```

`--input-kind` is optional: without it the kind is detected from the input (see
[Running champollion-pipeline without a Config file](#running-champollion-pipeline-without-a-config-file)).

### Options

Each option sets the Config file key of its row; a key written `dataset.<field>` sits in the `dataset:` block of the
Config file, and a dash means the option sets no key. The command line wins over the `.env` values and the
`--config` file. The Default column gives the value in force when the option is absent: first the Config file
default (a Config file without the key holds it), then, where it differs, what a run without `--config` uses
(`<checkout>` is the champollion_pipeline folder, the `root_path` of the run). A flag has an on form and an off form,
both in the Option column; a list option takes one or more values.

| Option | Argument | Default | Config key | Effect |
|---|---|---|---|---|
| `INPUT` | `INPUT` | none: no input path | `dataset.input_path` | Input to process: a folder of T1 files or a Morphologist tree; same as `--input-path`. Without `--config`, every other path is inferred from it and every stage is enabled unless `--stages` names some |
| `OUTPUT` | `OUTPUT` | empty; without `--config`: `<data_path>/<dataset name>`, never the input path | `dataset.datasets_root` | Dataset root that holds `derivatives/`; same as `--output-path` and `--datasets-root`. Two forms naming different paths exit with status 2 |
| `-h`, `--help` | - | off | - | Print the help and exit with status 0 |
| `--config` | `CONFIG` | none: the default PipelineConfig | - | Read the PipelineConfig from this YAML Config file (a replay file works too); the other options override its values |
| `--enable-all-stages` | - | off: the stages of `stages` | `stages` | Turn on all six stages |
| `--generate-config` | `OUTPUT_PATH` | none: run the pipeline | - | Write a Config file template, with the other options applied, to `OUTPUT_PATH` and exit with status 0 without running a stage |
| `--describe-options` | - | off | - | Print every option, the stages with their default dependencies and the input kinds as one JSON object (`schema_version` 1) and exit with status 0, with no stage run, no update check and no `--env` file read |
| `--plan` | - | off | - | Sequential mode: print what the run would do as one JSON object (`schema_version` 1: `input_kind`, `paths`, `stages`, `input_qc` and `subjects` of stage 1 or 2, `acquisition_choices`, and `models`: the stage 4 models `source`, its `type` (`huggingface`, `url` or `local`), `reachable` and `found`, from one Hugging Face metadata request and no model download, `null` without stage 4) and exit with status 0, with no stage run, no update check, no prompt and no file written; an input kind or subjects folder choice stops it as without a terminal; an unreachable Hugging Face repository gives one warning, not an error; in streaming mode it lists the scans that would run instead, processing none, writing no file and asking nothing, and logs the `models` entry |
| `--auto` | - | off | - | At each choice the run would otherwise ask at a prompt or stop on, take the first candidate in sorted read order and log the pick at INFO; a mixed input (T1 files and Morphologist outputs) takes the Morphologist outputs, T1 files below a sourcedata folder with no Morphologist output take `t1`; a choice an option, a `--scan-choices` line or the Config file decides stays decided |
| `--data-path` | `DATA_PATH` | empty; without `--config`: `<checkout>/data` | `data_path` | Data folder; without `--config` and without a Dataset root, the Dataset root is `<data_path>/<dataset name>` |
| `--models-path` | `MODELS_PATH` | empty: the stage 4 model source order (Model sources) | `models_path` | Local models folder, archive or Hugging Face repo id that stage 4 and streaming mode embed with, unless `dataset.hf_enabled` is true |
| `--outputs-path` | `OUTPUTS_PATH` | empty; without `--config`: `<checkout>/outputs`; config-less input run: `<Dataset root>/derivatives/champollion_V1` | `outputs_path` | Pipeline output folder; streaming mode writes there |
| `--champollion-v1-path` | `CHAMPOLLION_V1_PATH` | empty; without `--config`: the installed champollion_V1 (directory holding the `champollion` package) | `champollion_v1_path` | Path of the champollion_V1 checkout; Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--stages` | `STAGE [STAGE ...]`, each one of `generate_morphologist_graphs`, `run_cortical_tiles`, `generate_champollion_config`, `generate_embeddings`, `put_together_embeddings`, `generate_snapshots` | `generate_embeddings` only; config-less input run: all six | `stages` | Run only the named stages, in dependency order; the stages it does not name are turned off |
| `--mode` | `{sequential,streaming}` | `sequential` | `mode` | `sequential` runs stage by stage; `streaming` runs inference scan by scan (see [Streaming mode](#streaming-mode)) |
| `--n-workers` | `N` | `0`: one worker per CPU | `n_workers` | Streaming mode only: number of producer worker processes |
| `--worker-timeout` | `SECONDS` | `7200` | `worker_timeout` | Streaming mode only: a producer worker running longer than this on one scan ends FAILED |
| `--stop-on-error`, `--no-stop-on-error` | - | `true` | `stop_on_error` | On: stop at the first failed stage. Off: run the remaining stages |
| `--verbose`, `--no-verbose` | - | `false` | `verbose` | On: verbose output; without `--log-level` the log level becomes `DEBUG` |
| `--parallel`, `--no-parallel` | - | `false` | `parallel` | On: stage 1 schedules Morphologist through soma-workflow |
| `--log-level` | `{DEBUG,INFO,WARNING,ERROR,CRITICAL}` | `INFO` (`DEBUG` with `--verbose`) | `log_level` | Level of the pipeline logger |
| `--log-dir` | `LOG_DIR` | empty: `<datasets_root>/derivatives/.log`, else `<outputs_path>/.log` | `log_dir` | Folder of `pipeline.log` and of the replay file |
| `--log-to-file`, `--no-log-to-file` | - | `true` | `log_to_file` | On: write `pipeline.log` in the log folder |
| `--log-to-console`, `--no-log-to-console` | - | `true` | `log_to_console` | On: show the pipeline log on the console |
| `--log` | `[DIR]` | none: no run log files | `log` | Write a run log per stage, `DIR/<stage>_<YYYYmmdd-HHMMSS>.log`; bare: each stage's default log path plus this run's log `<datasets_root>/derivatives/.log/champollion_pipeline_<YYYYmmdd-HHMMSS>.log` |
| `--dataset-name` | `DATASET_NAME` | `example_dataset`; config-less input run: the name of the input folder | `dataset.name` | Dataset name, given to stage 3 |
| `--dataset-localization` | `DATASET_LOCALIZATION` | `local` | `dataset.dataset_localization` | Training setting kept in the Config file; no stage of `champollion-pipeline` reads it |
| `--datasets-root` | `DATASETS_ROOT` | empty; without `--config`: `<data_path>/<dataset name>`; config-less input run: the same, named after the input folder unless `--dataset-name` is given | `dataset.datasets_root` | Dataset root that holds `derivatives/`; every inferred output path sits below it |
| `--datasets` | `DATASETS [DATASETS ...]` | `example` | `dataset.datasets` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--labels` | `LABELS [LABELS ...]` | `Sex` | `dataset.labels` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--input-path` | `INPUT_PATH` | empty: no input path | `dataset.input_path` | Same as `INPUT` |
| `--input-kind` | `INPUT_KIND`: `t1` or `morphologist` | none: detected from the input | `dataset.input_kind` | Answer the input kind question in advance: `t1` (T1 files) or `morphologist` (Morphologist outputs, stage 1 skipped); any other value exits with status 1 |
| `--morphologist-graphs` | `MORPHOLOGIST_GRAPHS` | empty: inferred (the subjects folder of the input, or the one stage 1 writes) | `dataset.morphologist_graphs` | Subjects folder of the Morphologist graphs that stage 2 and streaming mode read |
| `--cortical-tiles-output` | `CORTICAL_TILES_OUTPUT` | empty; config-less input run: `<Dataset root>/derivatives` | `dataset.cortical_tiles_output` | Output root of stage 2 |
| `--crops-path` | `CROPS_PATH` | empty; config-less input run: `<Dataset root>/derivatives/cortical_tiles-<year>/crops/<masks version>/2mm` | `dataset.crops_path` | Crops folder that stages 3 and 6 read |
| `--embeddings-path` | `EMBEDDINGS_PATH` | empty: `<Dataset root>/derivatives/champollion_V1/<masks version>/region_embeddings` | `dataset.embeddings_path` | Per-region embeddings folder, written by stage 4 and read by stage 5; streaming mode refuses a non-empty value |
| `--njobs` | `NJOBS` | `22` | `dataset.njobs` | Number of parallel jobs of stage 2 and number of processes of the stage 1 input NIfTI check |
| `--path-to-graph` | `PATH_TO_GRAPH` | `t1mri/*/default_analysis/folds/3.3/base`; config-less input run: the folder stage 1 writes (T1 input) or none, graph discovery (Morphologist input) | `dataset.path_to_graph` | Graph folder below each subject, relative to the subject folder |
| `--graph-label` | `LABEL [LABEL ...]` | empty: none | `dataset.graph_label` | Label of a labelling set: the text after the last underscore of a graph folder name (for example `auto` for `default_session_auto`). The option may be repeated, each repeat adding its labels in command-line order (priority order): each subject folder holding several labelling sets takes the first given name it holds; a `--scan-choices` `graph_label` wins (see [Scan choices](#scan-choices)) |
| `--session` | `REGEX` | empty: no `ses-` filter, every session is its own scan | `dataset.session` | A regular expression matched at the start of the `ses-` folder name of a scan (Python `re.match`), for graph selection: anchored at the start of the folder name, its `ses-` prefix kept (for example `ses-2`); outside BIDS mode it also matches the t1mri acquisition folder name of a classic subject folder (`<subject>/t1mri/<acquisition>`, for example `3TV0`; every acquisition folder it matches is kept); a value equal to a folder name of the input selects that folder alone (`--session ses-1` keeps `ses-1`, not `ses-10`); an invalid regular expression exits with status 2 before any stage (see [Scan choices](#scan-choices)) |
| `--run` | `REGEX` | empty: no `run-` filter, every run is its own scan | `dataset.run` | A regular expression matched at the start of the `run-` folder name of a scan (Python `re.match`), for graph selection: anchored at the start of the folder name, its `run-` prefix kept (for example `run-1`); a value equal to a folder name of the input selects that folder alone (`--run run-1` keeps `run-1`, not `run-10`); an invalid regular expression exits with status 2 before any stage |
| `--analysis` | `REGEX` | empty: no `ana-` filter, every analysis is its own scan | `dataset.analysis` | A regular expression matched at the start of the `ana-` folder name of a scan (Python `re.match`), for graph selection: anchored at the start of the folder name, its `ana-` prefix kept (for example `ana-default`); a value equal to a folder name of the input selects that folder alone (`--analysis ana-1` keeps `ana-1`, not `ana-10`); an invalid regular expression exits with status 2 before any stage |
| `--scan-choices` | `FILE` | empty: no file | `dataset.scan_choices` | Tab-separated file with a header line and the columns `participant_id` (subject folder name), `acquisition` (t1mri acquisition folder name, left empty for a subject folder holding no t1mri folder), and the optional `graph_label` (a label) and `graph_folder` (a graph folder relative to the subject folder, one line per folder), other columns ignored: stage 2 keeps for each subject folder named the graphs of the acquisition folders on its lines (outside BIDS mode, one line per acquisition folder), of that labelling set and of those graph folders alone. A line naming an acquisition folder that `--session` does not keep in its subject folder, an empty acquisition cell for a subject folder holding a t1mri folder, a filled one for a subject folder holding none, or a file that cannot be read, exits with status 2 before any stage (see [Scan choices](#scan-choices)) |
| `--acquisition-default` | `NAME [NAME ...]` | empty: no default | `dataset.acquisition_default` | Acquisition folder names in priority order; the option may be repeated, each repeat adding its names in command-line order. Outside BIDS mode, each classic subject folder left with several acquisition folders that `--session` keeps, and named on no `--scan-choices` line, takes the first given name that it holds among the acquisition folders `--session` keeps; a name no subject folder holds is skipped. A subject folder holding none is asked on a terminal, else stops the run with exit status 2 (see [Scan choices](#scan-choices)). The [replay config](#replay-config) leaves this field out and keeps the per-subject answers file instead |
| `--sk-qc-path` | `SK_QC_PATH` | empty: no QC filter | `dataset.sk_qc_path` | QC TSV file (`participant_id`, `qc`) that stage 2 filters subjects with |
| `--masks-version` | `MASKS_VERSION` | `canonical_corrected_26_1` | `dataset.masks_version` | Mask version of stages 2, 3 and 4; names the versioned output folders. Without it, on a local model set (`--models-path`, Hugging Face off), stages 2, 3 and 4 use, for each region model name, the Mask version that the local model set names (see the `model_set.json` subsection of Stage 4). The set must then hold a model for each region model name the run processes and name one Mask version for each, else the run exits with status 2 before any stage. A given Mask version, or a given `--region-masks` map, that differs from the local model set's exits with status 2 before any stage, unless `--allow-version-mismatch` is given (then one WARNING record per mismatching region model name and the run goes on) |
| `--region-masks` | `REGION_MASKS [REGION_MASKS ...]` | empty: in sequential mode, the map the local model set names when it names a Mask version for each region model and no Mask version is given | `dataset.region_masks` | One `NAME=VERSION` entry per region model (e.g. `SC-sylv_left=canonical_25`): stages 2, 3 and 4 get it as their `--region-masks` option, with no single Mask version; the versioned output folders are named after its Mask versions joined by `_and_` (`canonical_25_and_canonical_corrected_26_1`). Exits with status 2 beside `--masks-version` or on an entry the stages refuse |
| `--skel-seed` | `SKEL_SEED` | none: the `skel_seed` recorded in `<derivatives>/pipeline_loop_2mm.json` | `dataset.skel_seed` | Skeleton seed given to stage 2 |
| `--labelling-session` | `LABELLING_SESSION` | empty: stage 2 picks the session per subject | `dataset.labelling_session` | Morphologist labelling session that stages 2 and 6 read |
| `--model` | `MODEL` | empty: every model id | `dataset.model` | Model id that stages 5 and 6 keep |
| `--regions` | `REGIONS [REGIONS ...]` | empty: all 56 regions | `dataset.regions` | Regions that stages 2, 4 and 5 process |
| `--classifier-name` | `CLASSIFIER_NAME` | `svm` | `dataset.classifier_name` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--overwrite`, `--no-overwrite` | - | `false` | `dataset.overwrite` | On: stages 1, 2 and 4 recompute existing outputs (stages 3, 5 and 6 rewrite theirs on every run) |
| `--trailer-input-check`, `--no-trailer-input-check` | - | `false` | `dataset.trailer_input_check` | On: stage 1 judges each gzip-compressed input by its gzip size trailer instead of decompressing it, with the full check whenever the trailer differs from the expected size; blind spot: a file whose deflate stream is damaged before an intact size trailer gets qc 1 (the default full check flags it truncated) |
| `--sulcal-recognition`, `--no-sulcal-recognition` | - | `true` | `dataset.sulcal_recognition` | On: stage 1 runs Morphologist's sulcal recognition in sequential and streaming mode; off: stage 1 gets `--no-sulcal-recognition` (unlabelled graphs: no whole-brain volume in Stage 2, no sulcal snapshots) |
| `--embeddings-only`, `--no-embeddings-only` | - | `false` | `dataset.embeddings_only` | On: inference only, no training; streaming mode requires it |
| `--checkpoint-epoch` | `CHECKPOINT_EPOCH` | `80` | `dataset.checkpoint_epoch` | Checkpoint epoch of the models in stage 4 |
| `--checkpoint-epochs` | `CHECKPOINT_EPOCHS [CHECKPOINT_EPOCHS ...]` | empty | `dataset.checkpoint_epochs` | One `<id>=N` entry per model id: the checkpoint epoch of that model id in stage 4 |
| `--per-model-folders`, `--no-per-model-folders` | - | `false` | `dataset.per_model_folders` | On: stage 4 writes one output folder per model id, even for a single model |
| `--models-cache` | `MODELS_CACHE` | none: `<Dataset root>/derivatives/champollion_V1/models_cache` | `dataset.models_cache` | Cache folder of the downloaded and extracted models of stage 4 |
| `--subsets` | `SUBSETS [SUBSETS ...]` | `full` | `dataset.subsets` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--epochs` | `EPOCHS [EPOCHS ...]` | one unset epoch | `dataset.epochs` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--split` | `SPLIT` | `random` | `dataset.split` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--cv` | `CV` | `5` | `dataset.cv` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--splits-basedir` | `SPLITS_BASEDIR` | none | `dataset.splits_basedir` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--idx-region-evaluation` | `IDX_REGION_EVALUATION` | none | `dataset.idx_region_evaluation` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--short-name` | `SHORT_NAME` | `eval` | `dataset.short_name` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--hf-enabled`, `--no-hf-enabled` | - | `false` | `dataset.hf_enabled` | On: stage 4 takes its models from the Hugging Face repo `dataset.hf_repo_id` (token `HF_TOKEN`, see `--env`) instead of `models_path` |
| `--hf-repo-id` | `HF_REPO_ID` | none | `dataset.hf_repo_id` | Hugging Face repo id of the models; required when `dataset.hf_enabled` is true |
| `--cpu`, `--no-cpu` | - | `false` | `dataset.cpu` | On: stage 4 runs on the CPU, CUDA off |
| `--bids`, `--no-bids` | - | `false` | `dataset.bids` | On: the input follows the BIDS layout (`subjects/sub-*/ses-*/...`): BIDS-aware scan listing, passed on to stages 1 and 2 |
| `--allow-prefix-ids`, `--no-allow-prefix-ids` | - | `false` | `dataset.allow_prefix_ids` | Deprecated, no effect: stage 2 accepts a subject id that is a strict prefix of another (`sub-1` and `sub-10`); kept so a replayed config still parses, and logs a warning |
| `--allow-removed-keys`, `--no-allow-removed-keys` | - | `false` | `dataset.allow_removed_keys` | Run a `--config` file holding a removed key (the removed skeleton key of 1.0.0 files) as is: one WARNING, the key ignored, the file unchanged, and the flag passed to stage 2; without it the key is taken out of the file (a backup `<file>.<YYYYmmdd-HHMMSS>.bak` kept beside it), and a run at a terminal without `--auto` first asks keep or update |
| `--allow-version-mismatch`, `--no-allow-version-mismatch` | - | `false` | `dataset.allow_version_mismatch` | On: a given Mask version or per-region map that differs from the local model set's (`model_set.json`, `PROVENANCE.csv`) logs one WARNING per region model name before stage 1 and the run goes on, with `--allow-version-mismatch` passed to stage 4; off: such a mismatch exits with status 2 before any stage |
| `--snapshots-path` | `SNAPSHOTS_PATH` | empty: `<Dataset root>/derivatives/champollion_V1/<masks version>/snapshots` | `dataset.snapshots_path` | Output folder of stage 6 |
| `--reference-data-path` | `REFERENCE_DATA_PATH` | empty: no UMAP snapshots | `dataset.reference_data_path` | UMAP reference folder of stage 6; without it stage 6 skips the UMAP snapshots with a warning |
| `--champollion-data-root` | `CHAMPOLLION_DATA_ROOT` | none: `CHAMPOLLION_DATA_ROOT` of the `.env` file or the environment, else unset | `dataset.champollion_data_root` | Champollion data folder given to stage 6; wins over `CHAMPOLLION_DATA_ROOT` |
| `--output-path` | `DIR` | empty; without `--config`: `<data_path>/<dataset name>` | `dataset.datasets_root` | Same as `OUTPUT` |
| `--env` | `[PATH]` | none: no `.env` file, the process environment only | - | Read `HF_TOKEN`, `CHAMPOLLION_ROOT_PATH`, `CHAMPOLLION_CONFIG_PATH`, `CHAMPOLLION_DEPENDENCIES` and `CHAMPOLLION_DATA_ROOT` from the `.env` file `PATH` (bare: `./.env`); the process environment wins over the file; a missing file or a bad value exits with status 2 |
| `--profile` | `DIR` | none: no profiling unless `CHAMPOLLION_PROFILE` is set | `profile_dir` | Profile this run and its Python children into `DIR` |
| `--profile-mode` | `{cpu,light}` | `cpu` | - | Profiling mode; requires `--profile` |

Every run writes its effective configuration to a replay file in the log folder (see [Replay config](#replay-config));
`champollion-pipeline --config <replay file>` runs it again.

### Exit status

| Exit status | Meaning |
|---|---|
| `0` | Success: every enabled stage completed, or no stage was enabled, or `--generate-config` wrote its template, or `--help` printed the help |
| `1` | Failure: a stage failed, the input was refused (an unanswered kind question, a bad `dataset.input_kind`), a streaming guard stopped the run, or a streaming scan or combine failed |
| `2` | Usage error: an unknown option or a bad value, two forms of one path naming different paths, a `.env` file that is missing or holds a bad value, or an input holding neither kind (Morphologist derived volumes only included) |
| `3` | Partial run, sequential mode only: no stage failed and at least one stage completed partially (some subjects skipped) |

With `--auto`, the stops with exit status 2 for a choice (an acquisition folder, a graph label or a graph folder left undecided, an input kind or subjects folder choice without a terminal) do not happen: the first candidate in sorted read order is taken and logged at INFO. The other stops stay, among them an unknown option, a bad value, a `--scan-choices` line naming an acquisition that `--session` leaves out, and an input holding neither kind.

A run cancelled by a signal exits with 128 plus the signal number, whatever status it would have had otherwise: a sequential run while its stages run, a streaming run from the write of `run_status.json` to its end (model fetch, dataset config, producer workers and consumer, combine). Every process the run started gets SIGKILL as its first and only signal; no other process gets a signal. In `run_status.json`, the run `state` is `cancelled` and `exit_status` holds the exit status below; in sequential mode the running stage is `cancelled` and the stages not started are `skipped`. In streaming mode, the completion marker and the crops of the run's mask version of each scan whose producer worker had not ended are deleted, and so are the rows of the scan being embedded; the tiles of the scans whose worker had ended, and the crops of other mask versions, are kept.

| Exit status | Signal | Meaning |
|---|---|---|
| `130` | SIGINT (Ctrl+C) | Run cancelled by SIGINT, sequential or streaming mode |
| `143` | SIGTERM (`kill <pid>`, a batch GUI or ssh cancel) | Run cancelled by SIGTERM, sequential or streaming mode |

The run `state` of `run_status.json` (`schema_version` 2) is `running` until the run ends, then `completed` (exit status 0), `partial` (3), `cancelled` (130 or 143 after the signal) or `failed` (any other exit status).

Streaming mode not cancelled by a signal exits with status 0, 1 or 3. It exits with status 3 when the Morphologist QC skips at least one acquisition and no scan failed; status 1 still wins when any scan failed.

## Stage 1 — Generate Morphologist Graphs

> **Skip this step** if you already have Morphologist sulcal graph files (`.arg` format) for your subjects.

Morphologist is a tool from the [BrainVISA](https://brainvisa.info) neuroimaging suite that segments T1 MRI images and produces a graph representation of each subject's sulcal folds. It runs inside Pixi's `brainvisa` feature (part of the default environment).

Use the `champollion-morphologist` wrapper rather than calling `morphologist-cli` directly — it always sets `--if`/`--of` explicitly to avoid BIDS filenames being auto-detected as a different input format:

```bash
#    /data/myproject/sourcedata: folder of T1 MRI files (nested folders included)
#    /data/myproject/: dataset root; the Morphologist outputs are written below its derivatives/ folder
pixi run champollion-morphologist /data/myproject/sourcedata /data/myproject/
```

This writes one folder per subject directly under `/data/myproject/derivatives/morphologist-6.0/`: stage 1 writes no `subjects/` level. A Morphologist tree that already exists may have one (`.../morphologist-6.0/subjects/`); see [Morphologist trees](#morphologist-trees).

### Optional: parallel processing on HPC (soma-workflow)

For large cohorts, [soma-workflow](https://brainvisa.info/web/soma-workflow.html) (BrainVISA's HPC job scheduler) can parallelize graph generation across CPU cores or cluster nodes. This is entirely optional — serial processing works fine for small cohorts.

First configure soma-workflow:

```bash
soma_workflow_gui   # Set max CPUs under "Computing resources"
```

Then add `--parallel`, which passes `--swf` to Morphologist:

```bash
pixi run champollion-morphologist /data/myproject/sourcedata /data/myproject/ --parallel
```

<details>
<summary>All options</summary>

| Option | Argument | Default | Effect |
|---|---|---|---|
| `--parallel` | - | off: subjects run one after the other | Pass `--swf` to Morphologist: soma-workflow schedules the subjects in parallel |
| `--no-sulcal-recognition` | - | on: sulcal recognition runs and labels the graphs (10-20 min per subject) | Skip Morphologist's sulcal recognition; unlabelled graphs give no whole-brain volume in Stage 2 and no sulcal snapshots in Stage 6. The removed `--enable-sulcal-recognition` option stops the run with status 2 |
| `--bids` | - | off | Input is BIDS-named: morphologist-cli gets subject `sub-<label>` and, as acquisition folder, the file name text between `sub-<label>` and `_T1w` (`default_acquisition` when none) |
| `--overwrite` | - | off: input files whose two Morphologist graphs exist are left out | Recompute the Morphologist graphs of input files whose graphs already exist |
| `--njobs` | `N` | the CPU count | Number of processes of the input NIfTI check, at most one per input file; a value below 1 is refused |
| `--trailer-input-check` | - | off: every gzip-compressed input is decompressed to its end | Judge each gzip-compressed input by its gzip size trailer (ISIZE) instead of decompressing it, with the full check whenever the trailer differs from the expected size; blind spot: a file whose deflate stream is damaged before an intact size trailer gets qc 1 under this option (the default full check flags it truncated) |
| `--log` | `PATH` (optional) | none: no run log | Copy the run output (stdout, stderr, child processes) into a run-log file at `PATH`; a bare `--log` writes it in the stage's default folder (see [Run logs](#run-logs)) |
| `--profile` | `DIR` | none: no profiling | Profile this run and its Python children into `DIR` (same as `CHAMPOLLION_PROFILE=DIR`) |
| `--profile-mode` | `cpu` or `light` | `cpu` | Profiling mode; requires `--profile` |

</details>

## Stage 2 — Extract Sulcal Region Crops

Extract standardized 3D patches around 28 sulcal regions per hemisphere using *cortical_tiles*:

```bash
#    /data/myproject/derivatives/morphologist-6.0: morphologist subjects dir (read-only); pass the subjects/ folder of an existing tree that has one
#    /data/myproject/derivatives/: derivatives root; crops land at {root}/cortical_tiles-2026/crops/{masks_version}/2mm/
#    --masks canonical_25: mask version (default canonical_corrected_26_1); the later stages below use canonical_25 too
pixi run champollion-cortical-tiles \
    /data/myproject/derivatives/morphologist-6.0 \
    /data/myproject/derivatives/ \
    --path-to-graph "t1mri/default_acquisition/*/folds/3.1" \
    --masks canonical_25
```

- **First argument** — directory containing one folder per subject (the folder stage 1 writes, `derivatives/morphologist-6.0/`, or the `subjects/` folder of an existing tree that has one). This path may be read-only (e.g. a shared NFS database); the script never writes to it.
- **Second argument** — derivatives parent directory. Crops are written to `{output}/cortical_tiles-2026/crops/{masks_version}/2mm/` (`{masks_version}` defaults to `canonical_corrected_26_1`, see [Mask versions](#mask-versions)).
- **`--path-to-graph`** — optional. Without it, stage 2 finds the graphs of each subject folder by graph discovery (any `.arg` file below the subject folder; a labelled graph is listed in preference to an unlabelled one, then the first in natural path order) and hands cortical_tiles a `--graphs` map. A subject folder holding graphs of several labelling sets stops the run with status 2 unless a `--scan-choices` `graph_label` or a `--graph-label` value it holds names one.

`--path-to-graph` supports wildcards (`*`) for variable path segments (e.g. an acquisition or analysis label that differs per subject); `*` is the only wildcard, other glob characters are taken literally.

Given `--path-to-graph` and without `--bids`, Stage 2 requires it, read with `*` as a wildcard, to match exactly one folder per subject. `{output}/cortical_tiles-2026/labelling_qc.tsv` holds one row per subject with a fused whole-brain volume; a subject whose `--path-to-graph` matches no folder or two or more folders gets qc 0 there and is left out of the whole-brain output, with one warning naming it: `--path-to-graph '<pattern>' matches no folder for <ids>`, or `--path-to-graph '<pattern>' matches several folders for <ids> (ambiguous, not guessed)`. Leaving a subject out of the whole-brain output for a `--path-to-graph` match other than exactly one folder does not change the exit status of Stage 2. The crops are another matter: a subject matching no folder has no graph, so its crops are skipped too and the stage reports a partial run (exit status 3); a subject matching two or more folders keeps the crops cortical_tiles builds from one of them.

Given `--path-to-graph` and with `--bids`, Stage 2 requires it to match exactly one folder under the subject folder (the volume id up to its first `_`) whose `ses-`, `acq-` and `run-` labels, appended to the subject label, equal the volume id: for the volume id `sub-01_ses-1`, `--path-to-graph "*/anat/graph"` selects `ses-1/anat/graph` and never `ses-2/anat/graph`. Labels outside the subject folder do not count.

**Verify** that 28 sulcal region folders were created:

```bash
ls /data/myproject/derivatives/cortical_tiles-2026/crops/canonical_25/2mm
```

### Whole-brain volume

After the per-region crops, the same run fuses the left and right hemisphere skeletons into a single whole-brain volume and strips the ventricle from it. The result is written to `{output}/cortical_tiles-2026/whole_brain/F/` (one volume per subject). The ventricle is located from each subject's labelled Morphologist graph. By default the session is chosen per subject: the first of `deepcnn_session_auto` and `default_session_auto` that holds a labelled graph; `--labelling-session` forces one session for all subjects. Subjects with no labelled graph in the session(s) searched (sulcal recognition is required: typically stage 1 ran with `--no-sulcal-recognition`) are left out of the whole-brain output with one warning naming them. Their crops are unaffected, and leaving them out does not change the exit status of Stage 2: it stays the one the crops give (0, or 3 for a partial run).

If crop generation fails (the cortical_tiles subprocess exits with a non-zero code), the command returns that code immediately: mask `.npy` generation and whole-brain fusion are skipped for that run, so no whole-brain volume is built from incomplete hemisphere data.

### QC File

To skip subjects with failing quality control, pass a tab-separated file with `participant_id` and `qc` columns (1 = keep, 0 = skip):

```
participant_id	qc	comments
sub-001         1
sub-002         0   Motion artefact
```

```bash
pixi run champollion-cortical-tiles \
    /data/myproject/derivatives/morphologist-6.0 \
    /data/myproject/derivatives/ \
    --path-to-graph "t1mri/default_acquisition/*/folds/3.1" \
    --sk-qc-path /path/to/qc.tsv
```

### Skeleton seed

Crop generation re-skeletonizes each subject at 2 mm, and that step is random. Its seed comes from the `skel_seed` key of `{output}/pipeline_loop_2mm.json`; the shipped template sets it to 42 and is copied to `{output}/` only when no copy exists there. Two runs with the same input and the same skeleton seed produce identical crops.

Datasets whose crops were built before the `skel_seed` key existed used clock-seeded skeletons: their crops, and the embeddings computed from them, differ from those of a seeded run. Regenerate them (with `--overwrite`) before comparing them with new runs.

### Mask versions

| Version | Description |
|---------|-------------|
| `canonical_25` | Original masks, used for Champollion V1. |
| `canonical_corrected_26_1` | Revised labeling with reduced artifacts. **Default.** |

**Breaking change:** the default Mask version is now `canonical_corrected_26_1` (it was `canonical_25`). Every stage that takes `--masks`, and the `masks_version` field of the pipeline config, uses it when nothing else is given.

- A rerun of a dataset built with the old default writes a new versioned tree (`crops/canonical_corrected_26_1/`, `champollion_V1/canonical_corrected_26_1/`) next to the old one; the old tree is not modified.
- `canonical_25` stays selectable: pass `--masks canonical_25` to work on an old dataset or to rerun it as before.
- `champollion-purge` and `champollion-prune` act on `crops/<masks>/2mm` for `--masks` (default `canonical_corrected_26_1`) and leave other `crops/<version>/` trees untouched. For a tree built with `canonical_25`, pass `--masks canonical_25`.
- Stage 2 (cortical tiles) stops with an error when a `canonical_corrected_26_1` mask is missing; it writes no crops in that case.
- In stage 4 (embeddings), `--masks` follows `--model-version` or the local models folder name, so a `canonical_25` model set keeps reading `canonical_25` crops; the default applies only when neither names a version.
- UMAP snapshots stay opt-in through `--reference-data-dir` and need a locally fitted UMAP reference of the same Mask version as the embeddings; no reference is shipped.

<details>
<summary>All options</summary>

| Option | Argument | Default | Effect |
|---|---|---|---|
| `--path-to-graph` | `PATTERN` | none: graph discovery | Optional. Glob pattern to `.arg` graph files, relative to the subjects dir; `*` matches a variable path segment. Without it, graphs are found by graph discovery. |
| `--graph-label` | `LABEL` | none | Label of a labelling set: the text after the last underscore of a graph folder name (`auto` for `default_session_auto`). Repeatable, in priority order: a subject folder holding several labelling sets and no `--scan-choices` `graph_label` keeps the first given label it holds. Without one, several labelling sets in a subject folder stop the run with status 2. |
| `--session` | `REGEX` | empty: no `ses-` filter, every session is its own scan | Regular expression matched at the start of the `ses-` folder name of a graph (Python `re.match`); graphs of other sessions are left out of the graphs map; a value equal to a `ses-` folder name of the input selects that folder alone. Read with `--bids`. Without `--bids`, it matches the t1mri acquisition folder name of a classic subject folder the same way: every acquisition folder it matches is kept, and graphs of other acquisitions are left out of the graphs map (with `--path-to-graph` too). |
| `--run` | `REGEX` | empty: no `run-` filter, every run is its own scan | Regular expression matched at the start of the `run-` folder name of a graph (Python `re.match`); graphs of other runs are left out of the graphs map; a value equal to a `run-` folder name of the input selects that folder alone. Read with `--bids` and without `--path-to-graph`. |
| `--analysis` | `REGEX` | empty: no `ana-` filter, every analysis is its own scan | Regular expression matched at the start of the `ana-` folder name of a graph (Python `re.match`); graphs of other analyses are left out of the graphs map; a value equal to an `ana-` folder name of the input selects that folder alone. Read with `--bids` and without `--path-to-graph`. |
| `--scan-choices` | `FILE` | empty: no file | Tab-separated file with a header line and the columns `participant_id`, `acquisition` (empty for a subject folder holding no t1mri folder), `graph_label` and `graph_folder` (the last two optional). Without `--bids`, for each subject folder named, only the graphs of the t1mri acquisition folders on its lines are listed in the graphs map (one line per acquisition folder; with `--path-to-graph` too); in both modes, only the graphs of its `graph_label` labelling set and of its `graph_folder` folders. A wrong acquisition cell stops the run with status 2. |
| `--sk-qc-path` | `PATH` | none: every subject is processed | Path to QC TSV file (`participant_id` and `qc` columns, see [QC File](#qc-file)); subjects with `qc` 0 are skipped |
| `--sk-qc-input-only` | - | off | Limit the input QC to the subjects of the input: an id of the `--sk-qc-path` file with no input subject folder gets no `input_qc.tsv` row. For a run on part of the cohort the file covers. |
| `--njobs` | `N` | the CPU count minus 2, between 1 and 22 | Number of CPU cores allowed to use; a value at or above the CPU count logs a warning |
| `--region-file` | `PATH` | none | Accepted but currently has no effect (dead code upstream) — do not rely on it. |
| `--input-types` | `skeleton` and/or `foldlabel` | `skeleton foldlabel` | Input types to generate (one or more, space-separated). |
| `--masks` | `VERSION` | `canonical_corrected_26_1` | Mask version tag; overrides `masks_version` in the pipeline JSON config, so crops are written to `{output}/cortical_tiles-2026/crops/<masks>/2mm/` (see [Mask versions](#mask-versions)) |
| `--region-masks` | `NAME=VERSION [NAME=VERSION ...]` | none: every region is cropped with the `--masks` version | Mask version of each region model: `NAME` is a Sulcal region without dots, then `_left` or `_right` (e.g. `SC-sylv_left=canonical_25`); `VERSION` a known Mask version. Each hemisphere's crops are written to `{output}/cortical_tiles-2026/crops/<VERSION>/2mm/<region>`, one crop pass per Mask version; the `crops_complete.marker` of each version folder lists the region model names cropped there, so a later run crops only the names it lacks, and the output QC reads each hemisphere in its version folder. A subject with an empty skeleton crop in any pass loses its crops in every pass; the whole-brain volume is fused once, after the last pass. Exits with status 2 beside `--masks`, for a name outside the 56 region model names, and for a hemisphere of the run that the map leaves out. |
| `--regions` | `REGION ...` | all 28 regions | Restrict to specific sulcal regions (space-separated) |
| `--skel-seed` | `SEED` (integer) | none: the `skel_seed` key of `{output}/pipeline_loop_2mm.json` (42 in the shipped template) | Skeleton seed for the 2 mm re-skeletonization. Without the option, the `skel_seed` key of `{output}/pipeline_loop_2mm.json` sets the seed. Pipeline config: `dataset.skel_seed`; null (the default) leaves the `pipeline_loop_2mm.json` value in effect. |
| `--labelling-session` | `SESSION` | per subject, the first of `deepcnn_session_auto` and `default_session_auto` that holds a labelled graph | Morphologist labelling session whose labelled graphs locate the ventricle for whole-brain removal (e.g. `0_auto`), for all subjects. |
| `--overwrite` | - | off | Regenerate crops even if crops for the requested mask version already exist; without it the run keeps crops holding `crops_complete.marker` and regenerates crops without it, with a warning. Also removes legacy unversioned `crops/2mm/` crops when they conflict with versioned ones. |
| `--bids` | - | off | Input is BIDS-named (`sub-`, `ses-`, `run-` prefixed files); passed on to the pipeline JSON config and to the whole-brain ventricle removal |
| `--allow-prefix-ids` | - | off | Deprecated, no effect: a subject ID that strictly prefixes another (e.g. `sub-1` and `sub-10`) is accepted, as cortical_tiles matches subject folders exactly; logs a warning |
| `--allow-removed-keys` | - | off | Leave a removed key of an existing `{output}/pipeline_loop_2mm.json` (the removed skeleton key of 1.0.0 runs) as it is, with one WARNING; without it the key is taken out of the file, a backup `pipeline_loop_2mm.json.<YYYYmmdd-HHMMSS>.bak` kept beside it, with one WARNING. Never asks. |
| `--log` | `PATH` (optional) | none: no run log | Copy the run output (stdout, stderr, child processes) into a run-log file at `PATH`; a bare `--log` writes it in the stage's default folder (see [Run logs](#run-logs)) |
| `--profile` | `DIR` | none: no profiling | Profile this run and its Python children into `DIR` (same as `CHAMPOLLION_PROFILE=DIR`) |
| `--profile-mode` | `cpu` or `light` | `cpu` | Profiling mode; requires `--profile` |

</details>

## Stage 3 — Generate Champollion Configuration

> **Only needed for training** a new encoder. `champollion-embeddings` (next step) reads crop paths directly from `models_path`/`datasets_root` and never reads these YAML files — skip this step if you're only generating embeddings from a pre-trained model.

Create the YAML configuration files that link your dataset's crop paths to the Champollion model:

```bash
#    /data/myproject/derivatives/cortical_tiles-2026/crops/canonical_25/2mm: path to 2mm crops (stage 2 output)
#    --dataset myproject: dataset name used in YAML and paths
#    --masks canonical_25: crops mask version (must match stage 2)
pixi run champollion-config \
    /data/myproject/derivatives/cortical_tiles-2026/crops/canonical_25/2mm \
    --dataset myproject \
    --masks canonical_25
```

By default, YAMLs are written to `/data/myproject/derivatives/champollion_V1/configs/` — the dataset's own derivatives tree. Pass `--output <dir>` to choose a different configs root; region YAMLs then land at `{output}/dataset/{dataset}/`. Pass that configs root to `champollion-train` with `--config-dir <dir>`: without `--config-dir`, training reads the champollion_V1 configs alone.

This writes region YAML files to `configs/dataset/myproject/` and sets `dataset_folder` in `dataset_localization/local.yaml` so the model knows where your data lives. This config directory is consumed by `champollion-train` (see "Console scripts" in the README), not by `champollion-embeddings`.

### Non-standard derivatives layout

If your crops live outside `derivatives/cortical_tiles-2026/` (e.g. a legacy dataset under `deep_folding-2025/`), add `--external-crops`:

```bash
#    /data/myproject/derivatives/deep_folding-2025/crops/2mm: legacy crop path
#    --external-crops: use the exact crop path instead of the standard derivatives layout
pixi run champollion-config \
    /data/myproject/derivatives/deep_folding-2025/crops/2mm \
    --dataset myproject \
    --external-crops \
    --output /data/myproject/derivatives/champollion_V1/configs
```

### Read-only containers (Apptainer / Docker)

Because configs are written to the dataset derivatives tree by default, no special flag is needed for read-only pipeline directories. If you still need `local.yaml` in a custom location, use `--external-config`:

```bash
pixi run champollion-config \
    /path/to/crops/2mm \
    --dataset myproject \
    --external-config /writable/path/configs/dataset_localization/local.yaml  # write local.yaml to an explicit path
```

<details>
<summary>All options</summary>

| Option | Argument | Default | Effect |
|---|---|---|---|
| `--dataset` | `NAME` | none: required | **Required.** Name of the dataset, used in the YAML files and their paths. |
| `--champollion-loc` | `PATH` | the installed champollion_V1 (directory holding the `champollion` package) | Path to champollion_V1 checkout. Read only by default — never written to unless `--output` / `--external-config` point inside it. |
| `--output` | `DIR` | `<D>/<dataset>/derivatives/champollion_V1/configs`, `<D>` being the parent of the `<dataset>` directory in `crop_path` | Configs root; region YAMLs land at `{output}/dataset/{dataset}/`. |
| `--external-crops` | - | off | Use the exact crop path instead of assuming the standard derivatives layout; `--dataset` still names the config files. |
| `--external-config` | `PATH` | `{configs root}/dataset_localization/` | Where to write `local.yaml`: a directory (file lands at `{dir}/dataset_localization/{localization}.yaml`) or a file path. |
| `--masks` | `VERSION` | `canonical_corrected_26_1` | Mask version tag; must match the value used in stage 2 (see [Mask versions](#mask-versions)) |
| `--region-masks` | `NAME=VERSION [NAME=VERSION ...]` | none: every region reads the `--masks` crops | Mask version of each region model: `NAME` is a Sulcal region without dots, then `_left` or `_right` (e.g. `SC-sylv_left=canonical_25`); `VERSION` a known Mask version. Each region model's YAML is written from the `crops/<VERSION>/2mm` folder of the dataset derivatives. Exits with status 2 beside `--masks` or `--external-crops`, and for a region folder of `crop_path` that the map leaves out. |
| `--localization` | `NAME` | `local` | Name of the `dataset_localization` preset to write (e.g. `local`, `jean-zay`); must match the value `champollion-train` uses |
| `--log` | `PATH` (optional) | none: no run log | Copy the run output (stdout, stderr, child processes) into a run-log file at `PATH`; a bare `--log` writes it in the stage's default folder (see [Run logs](#run-logs)) |
| `--profile` | `DIR` | none: no profiling | Profile this run and its Python children into `DIR` (same as `CHAMPOLLION_PROFILE=DIR`) |
| `--profile-mode` | `cpu` or `light` | `cpu` | Profiling mode; requires `--profile` |

</details>

## Stage 4 — Generate Embeddings

Run the pre-trained Champollion encoders across every region fold found under `models_path` (28 regions × 2 hemispheres for the default model set). Models are downloaded automatically from Hugging Face on first run and cached locally.

```bash
#    neurospin/Champollion_V1: model source: HF repo ID, local path, or archive
#    /data/myproject/: dataset root (parent of derivatives/); each region's subjects list is read from the mask/ folder next to its crops
#    --masks canonical_25: crops mask version (must match stage 2)
pixi run champollion-embeddings \
    neurospin/Champollion_V1 \
    /data/myproject/ \
    --masks canonical_25
```

Each region fold writes a `full_embeddings.csv` (one row per subject, columns = embedding dimensions) under:
```
{datasets_root}/derivatives/champollion_V1/{masks}/region_embeddings/{region}/full_embeddings.csv
```
Override this location with `--output`.
Earlier versions wrote this output to a sibling `*embeddings` directory next to the dataset root; those
outputs are not found automatically, so pass that directory explicitly to `champollion-combine` or re-run this step.

To re-run on an existing dataset, add `--overwrite`.

A models path holding two or more models of one region (model folders below the region folder, see [Models of one region](#models-of-one-region)) is embedded in one run, with one output per model id: `<output>/<region>/<model id>/full_embeddings.csv`. `--per-model-folders` gives that folder to a single model too, and `--checkpoint-epoch <id>=N` sets the epoch of one model id:

```bash
#    neurospin/Champollion_V1: models path; use a local folder to embed several models of one region
pixi run champollion-embeddings \
    neurospin/Champollion_V1 \
    /data/myproject/ \
    --masks canonical_25 \
    --per-model-folders \
    --checkpoint-epoch 80 \
    --checkpoint-epoch run_b=60
```

In a pipeline Config file the same settings are the keys `dataset.per_model_folders` (boolean) and `dataset.checkpoint_epochs` (a list of `<id>=N` strings); `dataset.model` restricts the combine stage to one model id. `champollion-pipeline` passes them on to stages 4 and 5.

### Checkpoint selection

Each region is evaluated with the Lightning checkpoint `logs/lightning_logs/version_*/checkpoints/epoch=N-step=*.ckpt` of its model directory, N being `--checkpoint-epoch` (default `80`, 0-based; pipeline config `dataset.checkpoint_epoch`). Every `version_*` directory is searched; when several checkpoints match, the highest step wins.

As an interim measure, `logs/best_model_weights.pt` stands in for a region lacking the epoch-N checkpoint. The embeddings stage prints one WARNING line for each region evaluated with `best_model_weights.pt`.

A region holding neither `logs/best_model_weights.pt` nor the epoch-N checkpoint stops the embeddings stage before any region is evaluated; the error names every such region.

The `--use_last_checkpoint` option has been removed: `champollion-embeddings` exits with status 2 when given it. In an existing pipeline configuration file, the keys `dataset.use_last_checkpoint` and `dataset.use_best_model` are ignored with a warning.

### Models of one region

A models path can hold the folders of two or more trained models of one region, for example several training runs of `SC-sylv_left`. Each model gets a **model id**: the folder path between the region folder and the model folder. The region folder is the nearest folder at or above the model folder, below `models_path`, whose name ends in `_left` or `_right`. A model folder that is itself a region folder, or that has no such folder above it, has an empty model id.

```
<models_path>/<Region>_<side>/<name>/logs/...     model id = <name>
<models_path>/<Region>_<side>/<a>/<b>/logs/...    model id = <a>/<b>
<models_path>/<Region>_<side>/logs/...            model id empty (one model per region)
```

The alternative layout keeps one model per region folder and uses one models_path per variant: run the stage once for each models_path, with a distinct `--output` for each.

Two models of one region with the same model id are refused: the run stops with an error naming both model folders.

One run embeds every model and writes one file per model. A region holding two or more models, or any run with `--per-model-folders`, writes each file with a model id to:

```
<output>/<region>/<model id>/full_embeddings.csv
```

A region holding one model, without `--per-model-folders`, keeps the flat `<output>/<region>/full_embeddings.csv`. `--regions` and `--overwrite` apply to each model. Pass `--checkpoint-epoch <id>=N` to set the epoch of one model id; the other models keep the default epoch, and an id matching no model stops the run with an error listing the known model ids.

### Model sources

`champollion-pipeline` takes its stage 4 model set from the first source of this order: (1) `--models-path` (or `models_path` in the `--config` file), used as given: a path that does not exist is an error, with no download; (2) `<root_path>/models`, the models folder of the checkout; (3) the entry `<models_cache>/Champollion_V1_<masks>/<masks>` that an earlier download left in the models cache folder, reused with no network access; (4) the Hugging Face repository `neurospin/Champollion_V1`, model set `--masks`, downloaded into the models cache folder. The source taken is logged at OUTPUT level.

You can point to different model sources:

| Source | Example value |
|--------|---------------|
| Hugging Face repo | `neurospin/Champollion_V1` |
| Cached local directory | `/data/myproject/derivatives/champollion_V1/models_cache/Champollion_V1` |
| Local archive | `/path/to/models.tar.gz` |
| Remote archive URL | `https://example.com/models.tar.gz` |

With `--auto`, a models source that is not found is not a prompt for a local copy: the published weights of `neurospin/Champollion_V1` (the `--model-version` subfolder) are downloaded, and the download is logged.

Downloaded and extracted models are cached in `{datasets_root}/derivatives/champollion_V1/models_cache/` by default (override with `--models-cache`). Pass the cached path directly on subsequent runs to avoid network checks. Use `--no-cache` to force a full re-download.
In a pipeline Config file the cache directory is the key `dataset.models_cache`, which `champollion-pipeline` passes on to this stage.

<details>
<summary>All options</summary>

| Option | Argument | Default | Effect |
|---|---|---|---|
| `--model-version` | `VERSION` | none: the models of `models_path` as given | Model set to use: the subfolder downloaded from Hugging Face (e.g. `canonical_25`). With a local `models_path` nothing is downloaded, but the value still sets the `--masks` default and is checked against `--masks`. |
| `--masks-version` | `VERSION` | none | Deprecated alias of `--model-version` (same value); prints a FutureWarning. Giving both with different values exits with status 2. |
| `--masks` | `VERSION` | the `--model-version` value; else the name of a local `models_path` folder; else `canonical_corrected_26_1` | Cortical tiles mask version used as the crops subdirectory: crops are read from `<datasets_root>/derivatives/<cortical_version>/crops/<masks>/2mm`. Default: the `--model-version` value when given; else, when `models_path` is a local folder, that folder's name if it is a known Mask version (otherwise exit 2 with one ERROR, pass `--masks`); `canonical_corrected_26_1` only when `models_path` is not a local directory. |
| `--region-masks` | `NAME=VERSION [NAME=VERSION ...]` | none: every region model reads the `--masks` crops | Mask version of each region model: `NAME` is a Sulcal region without dots, then `_left` or `_right` (e.g. `SC-sylv_left=canonical_25`); `VERSION` a known Mask version. Every model of a region reads its crops from `<datasets_root>/derivatives/<cortical_version>/crops/<VERSION>/2mm`, and the input QC checks them there; `provenance.json` gains the key `region_mask_versions`. Exits with status 2 beside `--masks` or `--legacy`, for a region model of `models_path` that the map does not name, and, without `--model-version`, for a local `models_path` folder not named after a Mask version (pass `--model-version` or rename the folder). |
| `--allow-version-mismatch` | - | off: a mismatch exits with status 2 | Run when `--masks` differs from `--model-version`, or from the `masks` of a local `model_set.json`, or when the crops Mask version of a region model name (`--masks`, or its `--region-masks` version) differs from the Mask version that the local model set gives that region model name. Without this option such a mismatch exits with status 2, naming each mismatching region model name; with it the run goes on after one WARNING log record per mismatching region model name. Pipeline config: `dataset.allow_version_mismatch` (`champollion-pipeline` passes this option to stage 4 only when it is true). |
| `--regions` | `REGION ...` | all regions found in `models_path` | Restrict to specific region names (space-separated, e.g. `SCsylv_left FIPFIPPoCinf_right`). |
| `--output` | `DIR` | `{datasets_root}/derivatives/champollion_V1/{masks}/region_embeddings/` | Output base directory override. |
| `--subjects` | `PATH` | none | Deprecated and ignored (a warning is printed): each region's subjects file is read from the `Lskeleton_subject.csv` or `Rskeleton_subject.csv` file of the `mask/` folder next to its crops. |
| `--cpu` | - | off: CUDA when available | Force CPU usage (disable CUDA) |
| `--checkpoint-epoch` | `[ID=]N` (repeatable) | `80` | Training epoch N (0-based) of the Lightning checkpoint evaluated for each region. Repeatable: a bare `N` sets the default epoch (at most one), `<id>=N` sets the epoch of the models with that model id (see "Models of one region"). Pipeline config: `dataset.checkpoint_epoch`, `dataset.checkpoint_epochs`. |
| `--per-model-folders` | - | off | Write the embeddings of each model with a model id to the folder `<region>/<model id>/`, even a single model of its region (by default only a region holding two or more models does). Pipeline config: `dataset.per_model_folders`. |
| `--overwrite` | - | off: existing embeddings are kept | Recompute embeddings that already exist on disk |
| `--no-cache` | - | off: the cache is reused | Force re-extraction of the archive (ignore cache) |
| `--auto` | - | off: a models source that is not found asks for a local copy | When the models source is not found, download the `--model-version` subfolder of the Hugging Face repository `neurospin/Champollion_V1` (the whole repository without `--model-version`) with no prompt, and log the download at INFO. `champollion-pipeline --auto` passes this option to stage 4. |
| `--models-cache` | `DIR` | `{datasets_root}/derivatives/champollion_V1/models_cache/` | Directory for downloaded and extracted models. A relative path resolves against the current working directory. Pipeline config: `dataset.models_cache`. |
| `--run-cka` | - | off | Run CKA coherence test after embeddings |
| `--cortical-version` | `NAME` | `cortical_tiles-2026` | Override the cortical tiles derivatives folder name; crops are read from `<datasets_root>/derivatives/<cortical_version>/crops/<masks>/2mm` |
| `--legacy` | - | off | Shorthand for `--cortical-version deep_folding-2025` (for older datasets) |
| `--profiling` | - | off | Deprecated, removed in 2.0: use `--profile DIR` instead. Enables Python profiling (cProfile) of this process only |
| `--log` | `PATH` (optional) | none: no run log | Copy the run output (stdout, stderr, child processes) into a run-log file at `PATH`; a bare `--log` writes it in the stage's default folder (see [Run logs](#run-logs)) |
| `--profile` | `DIR` | none: no profiling | Profile this run and its Python children into `DIR` (same as `CHAMPOLLION_PROFILE=DIR`) |
| `--profile-mode` | `cpu` or `light` | `cpu` | Profiling mode; requires `--profile` |

</details>

### Model set marker: `model_set.json`

A model set folder can carry a `model_set.json` marker that says which crops its models were trained on:

```json
{
  "model_version": "canonical_25",
  "masks": "canonical_25",
  "checkpoint_epoch": 80
}
```

`model_version` and `masks` are required; `checkpoint_epoch` is optional.

- **Local model folder:** when `models_path` is a directory with a `model_set.json`, its `masks` must equal `--masks`; otherwise the run stops with exit status 2, unless `--allow-version-mismatch` is given (then a warning is printed and the run goes on). An unreadable marker always stops the run.
- **Mask version of each region model name:** for a local `models_path`, the Mask version of each region model name comes from `model_set.json` (its `masks`, for every region model name; `PROVENANCE.csv` is then not read), else from `PROVENANCE.csv`, else from the folder name of `models_path` when it is a known Mask version. Each region model name of the run is checked against the crops it reads (`--masks`, or its `--region-masks` version): a mismatch exits with status 2 unless `--allow-version-mismatch` is given.
- **`PROVENANCE.csv`:** a CSV file in the `models_path` folder; the rows whose `region` column equals a region model name give its Mask version in the `mask_version_trained_on` column (empty values are skipped). When `PROVENANCE.csv` names two different Mask versions for one region model name, `champollion-embeddings` exits with status 2 (unless `--allow-version-mismatch` is given). A `PROVENANCE.csv` that cannot be read, or whose header lacks one of the two columns, logs one ERROR record and leaves every region model name unresolved.
- **Unresolved region model names:** when no source gives a known Mask version for a region model name of the run, `champollion-embeddings` logs one WARNING record naming every unresolved region model name and continues, embedding them from their crops (`--masks`, or their `--region-masks` version). `champollion-pipeline` given no Mask version does not reach stage 4 in that case: it exits with status 2 before any stage (see its `--masks-version` row).
- **Hugging Face download:** after downloading a model set subfolder, the pipeline writes a `model_set.json` into the cached folder (`model_version` and `masks` set to the subfolder) unless the repository already ships one, so the cached folder can later be checked as a local model folder.

### Run record: `provenance.json`

Each run writes `provenance.json` next to the per-region outputs (in the `--output` directory). It records:

- `masks`: the crops mask version used;
- `model_version`: from the model set's `model_set.json` when present, else `--model-version`;
- `checkpoint_epoch`: the `--checkpoint-epoch` default epoch used;
- `models_source`: where the models came from (local path, Hugging Face repo and subfolder, or archive URL);
- `models`: written only when the run holds two or more models of one region or uses `--per-model-folders`; a list with one object per model, with the keys `region`, `model_id`, `checkpoint_epoch` (the epoch of that model) and `weights_source` (the weights file used, `null` when the model has none);
- `pipeline_commit`: the HEAD commit of the repository rooted at the pipeline code directory, else the commit in that directory's `COMMIT` file, else `null`; never the commit of an enclosing repository.

### Excluding `models_cache/` from dataset sync and archives

Downloaded and extracted models are cached inside the dataset tree, under `{datasets_root}/derivatives/champollion_V1/models_cache/`. The cache is multi-GB and regenerable (the next embeddings run re-creates it), so leave it out when you sync or archive the dataset:

```bash
rsync -a --exclude='/derivatives/champollion_V1/models_cache/' /data/myproject/ backup-host:/data/myproject/
tar --exclude='derivatives/champollion_V1/models_cache' -czf myproject.tar.gz -C /data myproject
```

For a read-only dataset, pass `--models-cache PATH` to `champollion-embeddings` to keep the cache outside the dataset tree.

## Stage 5 — Combine Embeddings

Collect the per-region embedding CSVs into a single output directory:

```bash
#    /data/myproject/derivatives/champollion_V1/canonical_25/region_embeddings/: region_embeddings/ dir written by stage 4
#    --output-path /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/: destination for the combined CSVs
pixi run champollion-combine \
    /data/myproject/derivatives/champollion_V1/canonical_25/region_embeddings/ \
    --output-path /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/
```

This copies each region's `full_embeddings.csv` to `{output_path}/{region}_embeddings.csv`.

When the embeddings step output holds model ids (see [Models of one region](#models-of-one-region)), each model id is combined to `<output_path>/<model id>/<region>_embeddings.csv`, and a region holding one model is copied into the folder of each model id. Add `--model <id>` to combine only the named model id, which writes only `<output_path>/<id>/`; an id matching no model id stops the run with an error. A region folder holding `full_embeddings.csv` beside model id folders is refused.

```bash
pixi run champollion-combine \
    /data/myproject/derivatives/champollion_V1/canonical_25/region_embeddings/ \
    --output-path /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/ \
    --model run_b
```

**Verify** the CSV files were created (one per region):

```bash
ls /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/*.csv | wc -l
```

<details>
<summary>All options</summary>

| Option | Argument | Default | Effect |
|---|---|---|---|
| `--output-path` | `DIR` | none: required | **Required.** Folder where the combined embeddings are written: `{output_path}/{region}_embeddings.csv`, or `<output_path>/<model id>/<region>_embeddings.csv` per model id |
| `--model` | `ID` | none: every model id found gets its own folder | Model id to combine: only `<output_path>/<model id>/` is written; an id matching no model id stops the run with an error |
| `--regions` | `REGION ...` | the 28 default regions in both hemispheres | Region model names to check and collect (space-separated, e.g. `SC-sylv_left SC-sylv_right`) |
| `--log` | `PATH` (optional) | none: no run log | Copy the run output (stdout, stderr, child processes) into a run-log file at `PATH`; a bare `--log` writes it in the stage's default folder (see [Run logs](#run-logs)) |
| `--profile` | `DIR` | none: no profiling | Profile this run and its Python children into `DIR` (same as `CHAMPOLLION_PROFILE=DIR`) |
| `--profile-mode` | `cpu` or `light` | `cpu` | Profiling mode; requires `--profile` |

</details>

## Stage 6 — Generate Visualization Snapshots

Generate visualizations: sulcal graph meshes, cortical tile masks, and UMAP scatter plots projecting your subjects onto a pre-trained reference embedding space.

```bash
#    --embeddings-dir /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/: stage 5 output
#    --reference-data-dir /data/myproject/reference_data/: pre-trained UMAP models (not shipped — see below)
#    --output-dir /data/myproject/derivatives/champollion_V1/canonical_25/snapshots/: where to write images
pixi run champollion-snapshots \
    --embeddings-dir /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/ \
    --reference-data-dir /data/myproject/reference_data/ \
    --output-dir /data/myproject/derivatives/champollion_V1/canonical_25/snapshots/
```

Add `--morphologist-dir` and `--cortical-tiles-dir` to also generate mesh and mask snapshots:

```bash
#    --morphologist-dir /data/myproject/derivatives/morphologist-6.0/: for sulcal graph mesh snapshots
#    --cortical-tiles-dir /data/myproject/derivatives/cortical_tiles-2026/crops/canonical_25/2mm/: for tile mask snapshots
pixi run champollion-snapshots \
    --morphologist-dir /data/myproject/derivatives/morphologist-6.0/ \
    --cortical-tiles-dir /data/myproject/derivatives/cortical_tiles-2026/crops/canonical_25/2mm/ \
    --embeddings-dir /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/ \
    --reference-data-dir /data/myproject/reference_data/ \
    --output-dir /data/myproject/derivatives/champollion_V1/canonical_25/snapshots/
```

Use `--sulcal-only`, `--tiles-only`, or `--umap-only` to generate only one snapshot type.

When `--embeddings-dir` holds one folder per model id (the stage 5 output for several models), add `--model <id>` to choose the model id folder `<embeddings_dir>/<id>` that the UMAP snapshots render. Without `--model`, a flat folder or the only model id folder is used; two or more model id folders are refused with an error naming each one.

```bash
pixi run champollion-snapshots \
    --embeddings-dir /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/ \
    --reference-data-dir /data/myproject/reference_data/ \
    --output-dir /data/myproject/derivatives/champollion_V1/canonical_25/snapshots/ \
    --model run_b
```

### UMAP Visualization

UMAP scatter plots project each subject's sulcal embeddings onto pre-trained 2D maps (one per region and hemisphere). Each plot shows a reference cloud of embeddings from a large pre-trained cohort, with the new subject highlighted. `--reference-data-dir` points at a directory of pre-trained UMAP artifacts (`umap_{region}_{hemi}.pkl` / `_coords.npy`) that contain no subject identifiers; this directory is **not shipped in the repository** (it's gitignored) — obtain it separately and pass its path explicitly. UMAP snapshots need a locally fitted UMAP reference of the same Mask version as the embeddings; without `--reference-data-dir` the UMAP step is skipped with one warning.

By default all regions with an available embedding CSV and a pre-trained model are plotted. Restrict to specific regions with `--umap-region`:

```bash
pixi run champollion-snapshots \
    --embeddings-dir /path/to/embeddings/ \
    --reference-data-dir /path/to/reference_data/ \
    --output-dir /path/to/snapshots/ \
    --umap-only --umap-region FColl-SRh  # restrict to a single region
```

Without `--model`, when `--embeddings-dir` holds two or more model id folders, `--auto` renders the first model id folder in sorted order and logs one INFO record naming it. The full pipeline passes `--auto` on to this stage when it runs with `--auto`.

### Multiple acquisitions per subject

Stage 6 keeps the scans stage 2 keeps. A scan is keyed `<subject>_<acquisition>`, or by the bare folder name when it has no named acquisition (for example a subject with two time points gives two scans). The script renders the first scan, in natural order of the scan keys, whose `input_qc.tsv` row has `qc` 1. `--subject` and `--acquisition` narrow the scans considered, so name the acquisition to render a given time point:

```bash
#    --subject sub-001 --acquisition wk40: acquisition label to disambiguate multiple time points
pixi run champollion-snapshots \
    --morphologist-dir /path/to/subjects/ \
    --subject sub-001 --acquisition wk40 \
    --output-dir /path/to/snapshots/ --sulcal-only
```

<details>
<summary>All options</summary>

| Option | Argument | Default | Effect |
|---|---|---|---|
| `--morphologist-dir` | `DIR` | none | Path to Morphologist output (for sulcal graph snapshots) |
| `--subject` | `NAME` | the first scan found | Subject folder name to narrow the scans to (e.g. `sub_0001`) |
| `--acquisition` | `NAME` | all acquisitions: the first scan in natural order of the scan keys whose `input_qc.tsv` row has `qc` 1 | Acquisition label to narrow the scans to when a subject has several (e.g. `wk30`, `wk40`) |
| `--cortical-tiles-dir` | `DIR` | none | Path to `crops/{masks_version}/2mm/` (for tiles mask snapshots) |
| `--embeddings-dir` | `DIR` | none | Path to combined embeddings (for UMAP scatter plots) |
| `--reference-data-dir` | `DIR` | none: the UMAP step is skipped with one warning | Path to pre-trained UMAP models and reference coordinates (not shipped in the repo, gitignored — obtain separately) |
| `--umap-region` | `REGION[,REGION...]` | all regions with an available embedding CSV and a pre-trained model | Comma-separated region name(s) to plot (e.g. `FColl-SRh,S.Or.`) |
| `--output-dir` | `DIR` | none: required | **Required.** Directory to save snapshot images |
| `--sulcal-only` | - | off | Generate only the sulcal graph snapshots |
| `--tiles-only` | - | off | Generate only the cortical tiles snapshots |
| `--umap-only` | - | off | Generate only the UMAP scatter plots |
| `--width` | `PIXELS` | `800` | Snapshot width |
| `--height` | `PIXELS` | `600` | Snapshot height |
| `--tiles-level` | `LEVEL` (0-3) | `1` | Cortical tiles level to visualize: the region threshold level |
| `--champollion-data-root` | `DIR` | the cortical_tiles config, overridable via `CHAMPOLLION_DATA_ROOT` | Directory containing `mask/2mm/regions/meshes/` for tile snapshots. Pipeline config: `dataset.champollion_data_root`. |
| `--labelling-session` | `SESSION` | per hemisphere, the first of `deepcnn_session_auto` and `default_session_auto` that holds one of its graphs | Morphologist labelling session whose labelled graph the sulcal snapshot uses (e.g. `deepcnn_session_auto`). A hemisphere with no graph in the given session keeps all its graphs. Pipeline config: `dataset.labelling_session`. |
| `--graph-label` | `LABEL` | none | As `run_cortical_tiles.py --graph-label`: the labelling set kept, in priority order, repeatable; it selects the graphs the snapshots input QC judges and the sulcal snapshots render. Pipeline config: `dataset.graph_label`. |
| `--session` | `REGEX` | empty: no filter | As `run_cortical_tiles.py --session`: the session or acquisition folders kept; it selects the graphs the snapshots input QC judges and the sulcal snapshots render. With the sulcal step selected, an invalid regular expression (or, with `--bids`, one given to `--run` or `--analysis`) ends the run with exit status 2 before any snapshot. Pipeline config: `dataset.session`. |
| `--run` | `REGEX` | empty: no filter | As `run_cortical_tiles.py --run`: the `run-` folders kept; it selects the graphs the snapshots input QC judges and the sulcal snapshots render. Pipeline config: `dataset.run`. |
| `--analysis` | `REGEX` | empty: no filter | As `run_cortical_tiles.py --analysis`: the `ana-` folders kept; it selects the graphs the snapshots input QC judges and the sulcal snapshots render. Pipeline config: `dataset.analysis`. |
| `--scan-choices` | `FILE` | empty: no file | As `run_cortical_tiles.py --scan-choices`: the acquisition and labelling set kept per subject; it selects the graphs the snapshots input QC judges and the sulcal snapshots render. With the sulcal step selected, a file that `read_scan_choices` refuses ends the run with exit status 2 before any snapshot. Pipeline config: `dataset.scan_choices`. |
| `--bids` | - | off | As `run_cortical_tiles.py --bids`: BIDS-named input, scans keyed by their `ses`, `acq`, `run` and `ana` entities; it selects the graphs the snapshots input QC judges and the sulcal snapshots render. Pipeline config: `dataset.bids`. |
| `--model` | `ID` | none: a flat folder or the only model id folder | Model id folder of `--embeddings-dir` that the UMAP snapshots render; required when it holds two or more model id folders. |
| `--auto` | - | off | Without `--model`, when `--embeddings-dir` holds two or more model id folders, render the first model id folder in sorted order and log one INFO record naming the candidates and the `--model` value of the pick. The full pipeline passes it when run with --auto. |
| `--log` | `PATH` (optional) | none: no run log | Copy the run output (stdout, stderr, child processes) into a run-log file at `PATH`; a bare `--log` writes it in the stage's default folder (see [Run logs](#run-logs)) |
| `--profile` | `DIR` | none: no profiling | Profile this run and its Python children into `DIR` (same as `CHAMPOLLION_PROFILE=DIR`) |
| `--profile-mode` | `cpu` or `light` | `cpu` | Profiling mode; requires `--profile` |

</details>

## Run logs

Add `--log=PATH` to any stage script to also write its whole output (child processes included) to a file:

```bash
pixi run champollion-embeddings \
    neurospin/Champollion_V1 \
    /data/myproject/ \
    --masks canonical_25 \
    --log=/data/myproject/logs/embeddings.log
```

A bare `--log` writes `<stage>_<YYYYmmdd-HHMMSS>.log` in the stage's default folder:

- `champollion-morphologist`: `<output>/derivatives/morphologist-6.0/.log`
- `champollion-cortical-tiles`: `<output>/cortical_tiles-2026/.log`
- `champollion-config`: `<dataset>/derivatives/champollion_V1/<masks>/.log`
- `champollion-embeddings`: `<datasets_root>/derivatives/champollion_V1/<masks>/.log`
- `champollion-combine`: `<--output-path>/.log`
- `champollion-snapshots`: `<--output-dir>/.log`

A bare `--log` placed just before a positional argument takes that argument as its PATH: use `--log=PATH`, or put a
bare `--log` last.

## Running champollion-pipeline without a Config file

`champollion-pipeline <input> [<output>]` is the nominal run. It needs no Config file: `<input>` (or `--input-path`) is the one
required path, and every other path of the PipelineConfig is inferred from it. A sequential run with an input path and no `--config` enables every
stage unless `--stages` names some.

What the input path holds decides the run, and no folder layout is required: any `.arg` file anywhere below the input
means Morphologist outputs, else any `.nii.gz` (or `.nii`) file means T1 files, else the run exits with code 2.
`champollion-pipeline` reads the input until it knows whether a `.arg` file exists, so a T1 input is read whole:

- Morphologist outputs: any `.arg` file below the input, outside folders whose name starts with a dot, whatever the
  folder names on its path. Stage 1 is skipped (one INFO line), the subjects folder is found in the tree (see
  [Morphologist trees](#morphologist-trees)), and the Dataset root is the parent of the nearest `derivatives` folder
  above that subjects folder.
- T1 files: `.nii` or `.nii.gz` files, at any depth, so nested T1 folders work. Files below a folder named `t1mri`
  count only when the input holds no `.arg` file; files below a folder named `derivatives` or `qc` never count.
  Outside `t1mri`, below a `sub-*` folder a `sub-*` file must end in `_T1w`. The Dataset root
  (`dataset.datasets_root`) is the input path itself, and stage 1 writes the Morphologist outputs below it.
- Neither kind (or not a folder): the run logs one error and exits with code 2.
- Both kinds, or T1 files below a folder named `sourcedata`: at a terminal `champollion-pipeline` asks which kind to use; without
  one it exits with code 1 and names `--input-kind t1` and `--input-kind morphologist`. Pass `--input-kind` to
  answer in advance (the replay config keeps it).
- Several subjects folders in one Morphologist input: the same prompt, or an error naming the folders; pass the one
  to use as `--input-path` or `--morphologist-graphs`.

Morphologist derived volumes are never T1 files. A NIfTI file is derived when it sits in a folder named
`segmentation`, or when its name, without `.nii.gz` or `.nii`, ends with `_brain`, `_skull_stripped`, `_nobias`,
`_hfiltered`, `_variance`, `_edges`, `_voronoi`, `_whiteridge`, `_skeleton`, `_cortex`, `_grey_white`,
`_gw_interface`, `_roots` or `_csf`, or starts with `brain_`, `skull_stripped_`, `nobias_`, `hfiltered_`, `variance_`, `edges_`, `voronoi_` or `whiteridge_`, or
with `L` or `R` and `skeleton_`, `cortex_`, `grey_white_`, `gw_interface_`, `roots_` or `csf_`. When the input also holds real T1 files, the derived volumes
are left out and one WARNING gives their count. When every NIfTI file of the input is derived, the run exits with
code 2.

`<output>` (or `--output-path`, or `--datasets-root`) sets the Dataset root, `dataset.datasets_root`, and wins over
the inferred one. Two forms that name different paths stop the run with code 2. A Morphologist input whose Dataset root
cannot be inferred (a single subject, or a subjects folder below no `derivatives` folder) gives a warning that names
`--datasets-root`.

From the Dataset root and the input, `champollion-pipeline` fills the fields that are still unset, among them
`dataset.morphologist_graphs`, `cortical_tiles_output`, `crops_path`, `embeddings_path`, `snapshots_path`,
`outputs_path` and `path_to_graph`, and it names the Dataset after the root folder. `models_path`
and `sk_qc_path` are never inferred.

### An argument for every config field

Every PipelineConfig and Dataset field has an optional argument, named after the field with dashes: `--njobs`,
`--masks-version`, `--embeddings-only`, `--reference-data-path`, `--mode`, `--n-workers` and so on (`champollion-pipeline
--help` lists them all). Exceptions: `name` is `--dataset-name`, `profile_dir` is `--profile`, and the Dataset
`input_path` and `datasets_root` also have the `INPUT` and `OUTPUT` forms above. A flag is `--x` or `--no-x`, a list
takes several values, and `--stages` replaces the whole selection. A field given on the command line wins over the
`--config` file and the inference.

Four fields have no argument, as they are secrets or machine paths, and `--env [PATH]` sets them from a `.env` file
(bare `--env`: `./.env`): `HF_TOKEN`, `CHAMPOLLION_ROOT_PATH`, `CHAMPOLLION_CONFIG_PATH` and
`CHAMPOLLION_DEPENDENCIES` (a JSON object of stage names to lists of stage names). `CHAMPOLLION_DATA_ROOT` sets
`dataset.champollion_data_root`, whose `--champollion-data-root` argument wins over it. The same variables in the
process environment win over the file; both win over the `--config` file and lose to the command line. A missing
file or a bad value exits with code 2.

Stage 6 renders the UMAP snapshots only when `--reference-data-path` is given; without it the run logs a warning, skips
the UMAP snapshots, and still renders the sulcal graph and cortical tiles snapshots.

### Morphologist trees

Two layouts of a Morphologist tree are read:

```text
<root>/derivatives/morphologist-6.0/            # written by stage 1: no subjects/ level
    sub-001/t1mri/default_acquisition/...
    sub-002/t1mri/default_acquisition/...
    qc/                                         # not a subject unless it holds a t1mri folder
<root>/derivatives/morphologist-6.0/subjects/   # an existing tree: with a subjects/ level
    sub-001/t1mri/default_acquisition/...
    qc/
```

The subjects folder is the folder whose children are the subject folders: `morphologist-6.0` in the first layout,
`subjects` in the second. A folder starting with a dot is never a subject, and a folder named `qc` beside the subject
folders is read as a subject only when it holds a `.arg` file. Give `<input>` as the tree root, the subjects folder or
the `morphologist-6.0` folder: `champollion-pipeline` finds the subjects folder, or takes `--morphologist-graphs`.
For a Morphologist input, `path_to_graph` stays unset when none is given: stage 2 then finds the graphs by graph
discovery, whatever the folder names.

### Mixed input

An input holding both T1 files and Morphologist outputs needs a choice of the input kind. `--auto` takes the Morphologist outputs. T1 files below a `sourcedata` folder with no Morphologist output take `t1`.

### Subject ids and graphs

No folder name such as `t1mri` or `ses-*` is needed. The subject folder of a graph (`.arg` file) is the nearest
folder above it, the input folder included, whose name starts with `sub-`. Without one, it is the nearest folder
named `N` when the graph file name starts with `N.`, `N_`, `LN.`, `LN_`, `RN.` or `RN_`; otherwise it is the child of the input that holds the graph. The subject id is the name of that
folder. Example: `graphs/sub-01/anything/Lsub-01.arg` belongs to `sub-01`, and `graphs/0042/Lfolds.arg` to `0042`.

A `.arg` file directly in the input, when the input folder's name does not start with `sub-`, is refused: the run
logs one error naming the file and exits with code 2. Give the subject folder as the input instead.

Graph discovery keeps one graph per subject and side:

- A graph's label is the text after the last underscore of the name of the folder holding it (`auto` for
  `default_session_auto` and `0_auto`, `v2` for `default_session_v2`); the graphs of one label make one labelling set.
  A graph in a folder whose name has no text after an underscore (`folds/3.1`) is unlabelled.
- A labelled graph of the subject folder's kept labelling set wins over an unlabelled one. With no labelled graph the
  unlabelled graph is used, with a WARNING.
- Labelling sets are counted after the acquisition choice and the `--session`, `--run` and `--analysis` filters. A
  subject with graphs of several labelling sets stops the run with code 2, naming the sets, unless a `--scan-choices`
  `graph_label` or a `--graph-label` value it holds names one (see [Scan choices](#scan-choices)).
- For now only the first session or acquisition of a subject is kept, in natural path order (`3TV2` before `3TV10`);
  the others are logged as left out. This is temporary: a later version will select the data with a file-tree
  parser.
- Stage 2 hands cortical_tiles a `--graphs` map with the graphs found per subject, unless `--path-to-graph` is given.

### Graph discovery in generate_masks and the compare tools

`generate_masks.py` (`pixi run generate-masks`) and the `databases` mode of the compare tools (`python src/compare.py
databases` and its wrapper `pixi run compare-databases`) find the graphs below `--labeled_subjects_dir` by the same
graph discovery as stage 2, whatever the folder names: the subject of a graph is found as described in
[Subject ids and graphs](#subject-ids-and-graphs). In these tools:

- A graph's label is the text after the last underscore of the name of the folder holding it, as in stage 2
  (`base2018_manual` -> `manual`, `default_session_auto` -> `auto`). The graphs of one label make one labelling set
  (`sul-0_auto` and `deepcnn_session_auto` are both `auto`). A graph in a folder whose name has no underscore, or
  nothing after its last one (`folds/3.1`), is unlabelled.
- A graph's side is the letter of its `hemi-L` or `hemi-R` entity, else the first letter of its file name when that
  letter is `L` or `R`.

`generate_masks.py`:

- `--path_to_graph_supervised` is optional. Without it, each subject's graphs come from graph discovery of
  `--labeled_subjects_dir`.
- Unlabelled graphs are left out. A subject with no labelled graph of a side gets one WARNING and adds nothing to the
  masks of that side.
- Several labelled graphs of one subject and side stop the run with an error that names each of them.
- Given, `--path_to_graph_supervised` overrides graph discovery: each subject's graph is read from
  `<subject>/<path_to_graph_supervised>/<side><subject>*.arg`, as before.
- Without `--path_to_graph_supervised`, the default (unbuffered) mode reads the graphs as `--buffered` does, with one
  worker.

`compare.py databases` and `compare_databases.py`:

- `--path_to_graph_a` and `--path_to_graph_b` are optional. Without `--path_to_graph_a`, campaign A's graphs are the
  discovered graphs whose label is `--label_a`; without `--path_to_graph_b`, campaign B's graphs are those of
  `--label_b`. The label is then the text after the last underscore of the graph folder name, for example `--label_a
  manual --label_b auto`; a full folder name such as `base2018_manual` matches no graph.
- One graph is read per subject and side. When several graphs of the label match, the first in natural path order is
  read and a WARNING names the subject and that graph. A subject with no graph of the label on a side gets a WARNING.
- A label with no discovered graph logs one ERROR naming the label, the folder and every label found, and the run
  exits with status 2 before any graph is read.
- A given sub-path keeps its previous behaviour; one campaign can use a sub-path and the other graph discovery.

### Morphologist QC file

When the stage 2 input holds `qc/qc.tsv` (written by morphologist-cli), stage 2 reads it before any crop. The file is tab-separated and needs the columns `participant_id`, `bids` and `morpho_qc`; other columns are ignored.

- A row matches a scan when its `participant_id` is the subject folder name and the `ses-`, `acq-` and `run-` entities of its `bids` cell equal those of the scan (an entity absent on both sides counts as equal; `ana-` and `sul-` are not compared).
- When a matching row has a `sul-` entity (a labelled row), the matching rows without one are disregarded: the `sul-` row wins.
- A matching row with `morpho_qc` equal to `Bad` (compared as written) marks the scan as failed; any other value passes it.
- A subject folder with a failed scan stops at the input QC: it is left out of stage 2 and listed in `input_qc.tsv` with `qc` 0 and the reason `morphologist_failed`. The run reports a partial run (exit status 3).
- A subject folder that the file does not name gets one WARNING and is kept.
- A file that cannot be read as UTF-8 text, or that lacks a required column, logs one ERROR; every row of `input_qc.tsv` then gets qc 0 and the reason `invalid_morphologist_qc_file`.
- With no `qc/qc.tsv`, nothing changes.

### Subjects without a t1mri folder

The pre-check finds subjects without a `t1mri` folder: a subject folder that holds no `t1mri` acquisition but has a `.arg` graph below it is checked from its graphs, its subject folder found by graph discovery. Without `--bids` such a subject is one scan. With `--bids` each session, run and analysis folder holding a graph (`ses-*`, `run-*`, `ana-*`) is its own scan, named by its scan key (for example `sub-01_ses-1_run-0_ana-0`), and `--session`, `--run` and `--analysis` keep only the scans whose folder name equals their value when a folder of the input has that name, else those whose folder name starts with a match of it. A subject with a `t1mri` folder keeps one scan per acquisition folder, listed in natural order (`3TV2` before `3TV10`); with `--bids` whatever the filters, without `--bids` only the acquisition folders stage 2 keeps: those `--session` keeps (by the same rule, over the acquisition folder names of the whole input), narrowed to the ones a `--scan-choices` line names for that subject folder, else to the first `--acquisition-default` name it holds when it keeps several.

### Scan choices

When a subject folder holds several candidates for one choice, `champollion-pipeline` does not keep the first one silently. These choices are made once, before any stage, in sequential mode and only when stage 2 (`run_cortical_tiles`) runs; streaming mode makes none.

- Without `--bids`, a classic subject folder (`<subject>/t1mri/<acquisition>`) holding more than one acquisition folder needs a choice of the acquisition folders to keep. A run may keep several acquisition folders of one subject folder: cortical_tiles keys a classic scan by `<subject>_<acquisition>` (the subject alone for `default_acquisition`), so each kept acquisition folder gets its own crops.
  - A non-empty `--session` keeps every acquisition folder it matches, with no prompt and no stop, on a terminal or not: `--session 3TV0` picks the acquisition folder `3TV0` of every subject folder (a value equal to a folder name selects it alone; otherwise the value is a regular expression matched at the start of the name, so `--session 3TV` keeps `3TV0` and `3TV5` of a subject folder holding both).
  - `--scan-choices <file.tsv>` picks the acquisition folders of each subject folder named: a tab-separated file with a header line and the columns `participant_id` and `acquisition`, one line per acquisition folder (several lines of one `participant_id` keep each of their acquisition folders), applied after `--session`. A line naming an acquisition folder that `--session` does not keep in its subject folder stops the run with exit status 2; a line of a subject folder the input does not hold is ignored.
  - `--acquisition-default NAME` (repeatable, in priority order; YAML `dataset.acquisition_default`) gives each subject folder still undecided after the `--scan-choices` lines the first given name it holds among the acquisition folders `--session` keeps (`--acquisition-default 3TV0 --acquisition-default 3TV1`: `3TV0` where a subject folder holds it, else `3TV1`). A name that `--session` leaves out of a subject folder counts as not held there; a name no subject folder holds is skipped, with no error. One INFO record per name lists the subject folders it was given to.
  - On a terminal, with an empty `--session`, each subject folder still left with several acquisition folders gets its own prompt, listing its acquisition folders in natural order; answer names as listed, separated by commas, or `*` for every one: each selected acquisition folder is kept. An unlisted name or the end of input stops the run with exit status 1.
  - A prompt answer `NAME*` (a listed name followed by `*`, for example `3TV0*`) gives that acquisition folder to the subject folder asked and to each later undecided subject folder holding it, with no prompt for them; prompts go on only for the subject folders that lack it. Every later prompt accepts the same form, so a second answer such as `3TV1*` covers the remaining subject folders holding `3TV1`, until each subject folder is decided.
  - The order is: `--scan-choices` lines first, then `--acquisition-default`, then the prompts (with their `NAME*` answers) or the stop. When any subject folder is decided by `--acquisition-default` or a prompt (a run without a terminal included), the `--scan-choices` lines and one line per decided acquisition folder are written to `<logs folder>/scan_choices_<YYYYmmdd-HHMMSS>.tsv`, which stage 2 reads and the [replay config](#replay-config) keeps; the replay config stores the resolved lines, not the `--acquisition-default` rule.
  - Without a terminal and with an empty `--session`, a subject folder still undecided after the `--scan-choices` lines and `--acquisition-default` stops the run with exit status 2 and one ERROR naming each such subject folder, its acquisition folders, `--session` and `--scan-choices`.
- `--auto` takes the place of the prompts and of the stop. After the `--scan-choices` lines and `--acquisition-default`, each subject folder still undecided gets its first acquisition folder in natural order, with no prompt, on a terminal or not; the graph label and graph folder choices take the first candidate in sorted order the same way. Every pick is logged at INFO. A choice that `--session`, `--scan-choices`, `--graph-label` or the Config file decides stays decided.
- With `--bids`, on a terminal, each of `--session`, `--run` and `--analysis` left empty while the subject folders without a `t1mri` folder hold more than one `ses-`, `run-` or `ana-` folder gets one prompt listing them: answer names as listed, separated by commas (spaces around the commas are ignored), or `*` for every one. Without a terminal, BIDS mode keeps every scan.
- When stage 2 finds its graphs by graph discovery (no `--path-to-graph`), a subject folder holding graphs of more than one labelling set needs one labelling set. A labelling set is named by its label, the text after the last underscore of the graph folder name (`default_session_auto` and `0_auto` both have the label `auto`).
  - A `--scan-choices` line with a `graph_label` value gives its subject folder that labelling set. `--graph-label` (repeatable, in priority order) gives each other subject folder the first given label it holds.
  - On a terminal, each subject folder still undecided gets one graph label prompt listing its labels in natural order (`v2` before `v10`); answer one label as listed, or `NAME*` to give that label to each later undecided subject folder holding it, with no prompt for them. An answer selecting two labels is refused and asked again; an unlisted label or the end of input stops the run with exit status 1.
  - Without a terminal, a subject folder still undecided stops the run with exit status 2 and one ERROR naming each such subject folder, its labels, `--graph-label` and the `graph_label` column.
- Then a scan whose kept graphs hold more than one graph of one hemisphere (for example the folders `0_auto` and `deepcnn_session_auto` of the label `auto`, or two analysis folders) needs one graph folder.
  - A `--scan-choices` line with a `graph_folder` value (a folder relative to the subject folder) gives its subject folder the graphs of that folder alone. With `--bids`, a subject folder holding several scans takes one line per scan, each with the graph folder inside that scan; the subject folder's acquisition cell stays empty.
  - On a terminal, each such scan gets one graph folder prompt listing the folders holding its graphs, relative to the subject folder, in natural order; answer one folder as listed, or `FOLDER*` to give that folder to each later undecided scan holding it. An answer selecting two folders is refused and asked again; an unlisted folder or the end of input stops the run with exit status 1.
  - Without a terminal, such a scan stops the run with exit status 2 and one ERROR naming each of its graphs, relative to the stage 2 input folder, and the `graph_folder` column.
- The acquisition cell of a `--scan-choices` line names the t1mri acquisition folder of a subject folder holding a `t1mri` folder, and stays empty for a subject folder holding none (BIDS or graph-only); a wrong empty or filled cell stops the run with exit status 2.
- When a graph label or graph folder prompt answered, the `--scan-choices` lines and the answers (one line per graph folder) are written to `<logs folder>/scan_choices_<YYYYmmdd-HHMMSS>.tsv`, which stage 2 reads and the [replay config](#replay-config) keeps.

With `--plan --auto`, the `acquisition_choices` of the plan are the picks `--auto` makes, and the input QC rows follow those picks, so the plan describes the `--auto` run. No prompt is asked and no file is written.

## Replay config

A Config file is an option, not a requirement (see [Running champollion-pipeline without a Config file](#running-champollion-pipeline-without-a-config-file)).

Every `champollion-pipeline` run writes its effective PipelineConfig to `replay_<YYYYmmdd-HHMMSS>.yaml` in the run's logs folder
(`log_dir` when set, else `<datasets_root>/derivatives/.log`, else `<outputs_path>/.log`). The run is a sequential run or a streaming run; `--plan` writes no replay file.
The file merges the command line, the inference and the `--config` YAML, with path fields made absolute.

To run the same configuration again, pass the replay file as the only argument:

```bash
champollion-pipeline --config <logs folder>/replay_<YYYYmmdd-HHMMSS>.yaml
```

The replay file leaves out five fields: `root_path`, `dependencies`, `dataset.config_path`, `dataset.hf_token` and
`dataset.acquisition_default`. The Hugging Face token is a secret and is never written to a file. The acquisition
default rule is not stored: the scan choices file the run wrote holds its result, one line per subject folder. A run that read them through `--env` needs `--env`
again (see the `HF_TOKEN` and `CHAMPOLLION_*` variables of the `.env` file).

A run made with `--auto` replays without `--auto`: the acquisition and graph picks it made are in the scan choices file, which the replay config keeps, so the replayed run asks nothing. The stage 6 model id pick is not in the replay config.

If the replay file cannot be written (a read-only logs folder, for example), the run logs one WARNING that names the
path and the error, and the run goes on.

### Old config files

A `--config` file written by an earlier release (a 1.0.0 replay file among them) may still hold the removed skeleton key
of the `dataset` mapping. `champollion-pipeline` ignores the key and, before any other question and any stage:

- with `--allow-removed-keys`: logs one WARNING naming the key and the file, and runs the file as is (the file is
  unchanged, and stage 2 gets `--allow-removed-keys`);
- with `--plan`: logs one WARNING naming the key and the file; it asks nothing and changes no file;
- with `--auto`, or without a terminal: takes the key out of the file, keeps the former file beside it as
  `<file>.<YYYYmmdd-HHMMSS>.bak` (never overwriting a file: `-<number>` comes before `.bak` when the name is taken) and
  logs one WARNING naming the key, the file and the backup;
- at a terminal: asks `keep` (as `--allow-removed-keys`) or `update` (the key taken out of the file, as above); another
  answer, or the end of the input, logs one ERROR and ends with exit status 1 before any stage.

When the key cannot be taken out of the file (a folder without write permission, for example), the run logs one
WARNING naming the key and the file, leaves the file as it is and goes on. Stage 2 follows the same rule for a
`pipeline_loop_2mm.json` of an earlier run in its output folder: with `--allow-removed-keys` the key stays, with one
WARNING; without it the key is taken out, a backup kept beside the file.

## Streaming mode

`champollion-pipeline --mode streaming` runs inference scan by scan instead of stage by stage: each scan's crops are extracted
while earlier scans are already being embedded. It only computes embeddings with existing models; training stays a
batch run.

```bash
champollion-pipeline --mode streaming --config my_pipeline.yaml --n-workers 8 --log
```

The configuration must set `dataset.embeddings_only: true`; without it the run logs an error and exits with code 1
before any scan is read.

A non-empty `dataset.embeddings_path` is refused: the run exits with code 1, since streaming always writes the
versioned default embeddings folder.

A Config file is not needed: `champollion-pipeline <input> [<output>] --mode streaming --embeddings-only` infers the paths
from a Morphologist input as in [Running champollion-pipeline without a Config file](#running-champollion-pipeline-without-a-config-file), and
the replay config of the run is written as for any run.

The subjects directory read is `dataset.morphologist_graphs`, else the folder found in `dataset.input_path`, else
the one stage 1 writes below `dataset.datasets_root`. It must already hold
Morphologist graphs in the `<subject>/t1mri/<acquisition>` layout: a streaming run executes no Morphologist stage,
it starts at cortical_tiles.

Options:

- `--n-workers N`: number of producer worker processes; default one per CPU.
- `--worker-timeout SECONDS`: a producer worker running longer than this (default 7200 s) ends FAILED.
- `--plan`: lists the scans of the subjects directory that would run and processes none of the listed scans: no dataset config, replay file, run_status.json or run log is written and nothing is asked; a subject folder left with several acquisition folders and no choice is listed with them, with `--auto` with the pick --auto makes. It also logs the `models` entry of the sequential plan as one record `plan: models {...}`.

Logs. The log directory is chosen in this order:

- with `--log DIR`, DIR is the streaming log directory;
- a bare `--log` gives `<datasets_root>/derivatives/.log/champollion_pipeline_<YYYYmmdd-HHMMSS>/`, next to the run log of the same
  name;
- without `--log`, the YAML `log` value, else `log_dir`, else `<datasets_root>/derivatives/.log`, else `<outputs_path>/.log`.

Inside it, each scan's producer worker writes `<log directory>/<subject>/t1mri/<acquisition>/worker.log`, and the
inference consumer writes `<log directory>/consumer.log`. Each FAILED scan is logged with the path of its log.

Resume. Rerunning the same command picks up where the last run stopped:

- the worker of a scan is skipped when its tiles folder holds a `tiles_complete.json` completion marker recording the
  run's masks version;
- the embedding of a scan is skipped when each region's `full_embeddings.csv` already holds a row for it.

Exit code. The run exits with code 1 when at least one scan ends FAILED (worker or consumer), when the inputs are
refused, or when the combine fails. Otherwise it exits with code 3 when the Morphologist QC skips at least one
acquisition (qc 0, reason `morphologist_failed`), and with code 0 when no scan ends FAILED or skipped and the combine
succeeds.

Models. The resident engine embeds each model of the models path, as in stage 4, and writes one output per model id (`full_embeddings.csv` in `<region>/<model id>/` for a region holding two or more models, else in `<region>/`); the combine step then writes one combined folder per model id.

With `--auto`, a models source that is not found is downloaded from the published weights (the Hugging Face repository `neurospin/Champollion_V1`) with no `local copy` prompt, as in stage 4.

Limits: inference only (no training); no Morphologist stage; the consumer gives up after 7200 s without a newly ready
scan.

The profiling of the embedding path behind this mode is in [Streaming profile](streaming_profile.md).

## Running Tests

```bash
pixi run test               # All tests
pixi run test-unit          # Unit tests only
pixi run test-smoke         # Smoke tests only
pixi run test-cov           # Tests with coverage report
```
