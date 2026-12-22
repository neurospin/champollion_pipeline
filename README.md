# Champollion Pipeline

[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-framework-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Pixi](https://img.shields.io/badge/pixi-package%20manager-yellow?logo=prefix&logoColor=white)](https://pixi.sh/)
[![License: CeCILL-B](https://img.shields.io/badge/license-CeCILL--B-blue)](https://cecill.info/licences/Licence_CeCILL-B_V1-en.html)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97-Champollion__V1-orange)](https://huggingface.co/neurospin/Champollion_V1)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97-Live%20Demo-blue)](https://huggingface.co/spaces/neurospin/Champollion_demo)

Cortical sulci — the folds of the brain surface — vary in shape across individuals and are linked to cognitive function, development, and neurological conditions. The **Champollion pipeline** turns T1 MRI scans into compact, comparable representations of sulcal morphology using self-supervised contrastive learning. It processes MRIs through the [BrainVISA/Morphologist](https://brainvisa.info) toolchain to extract sulcal graphs, uses *cortical_tiles* to crop standardized 3D patches around 28 sulcal regions per hemisphere, and then runs pre-trained Champollion encoders to produce 32-dimensional embeddings per region. These embeddings can be projected onto pre-trained UMAP reference maps for visualization and compared across cohorts. The pipeline is designed for researchers who want to apply Champollion to their own neuroimaging datasets without retraining.

> **Try it online:** A [live demo is available on Hugging Face Spaces](https://huggingface.co/spaces/neurospin/Champollion_demo). It runs on 2 CPU cores and is suited for quick testing with a single subject. For batch processing or production use, install this pipeline locally where it can leverage all available CPUs and GPUs.

## Quick start

### Install

You need Linux x86-64 (Windows: WSL2), Pixi 0.80.0 or newer, and Git. BrainVISA is needed only for stage 1 from raw T1.

```bash
mkdir Champollion && cd Champollion
git clone --recurse-submodules https://github.com/neurospin/champollion_pipeline.git
cd champollion_pipeline
pixi run install-all
```

For details, see the full guide: [Installation](#1-installation). For a guided setup, run `./install.sh` instead.

### Run

Run the whole pipeline with one command — replace the placeholder paths with your own:

```bash
# <input>: a folder of T1 MRI files (nested folders included) or of Morphologist outputs
# <output>: the dataset root, where the derivatives are written (optional: default <checkout>/data/<name>, <name> = the input folder name; the input is only read)
pixi run champollion-pipeline /data/myproject/sourcedata /data/myproject/
```

`champollion-pipeline` infers every other path of the Dataset from `<input>` and runs the enabled stages in order, with no Config file.
Common options: `--stages` selects the stages to run, `--embeddings-only` limits the run to the embeddings,
`--mode streaming` runs inference scan by scan, `--env <file>` reads the secrets and root paths from a file, and
`--log` writes a run log; `champollion-pipeline --help` lists every option.
See [Running champollion-pipeline without a Config file](docs/usage.md#running-champollion-pipeline-without-a-config-file).

<details>
<summary>All champollion-pipeline options</summary>

Every option of `champollion-pipeline --help`. An option given on the command line wins over the `--config` file;
Default is the value used when neither sets it. `-` in Argument: the option takes no value. `<repo>` is this
repository's root; OUTPUT is the dataset root (the second positional argument, or inferred from INPUT).

| Option | Argument | Default | Meaning |
|---|---|---|---|
| `-h`, `--help` | - | - | Show the help message and exit |
| `--config` | `CONFIG` | none | Configuration YAML file to load |
| `--generate-config` | `OUTPUT_PATH` | none | Write a configuration template, with the other options applied, to OUTPUT_PATH and exit |
| `--enable-all-stages` | - | off | Turn every stage on |
| `--stages` | `STAGE [STAGE ...]` | all six with INPUT and no config file; else `generate_embeddings` | Stages to run, the others turned off: `generate_morphologist_graphs`, `run_cortical_tiles`, `generate_champollion_config`, `generate_embeddings`, `put_together_embeddings`, `generate_snapshots` |
| `--mode` | `{sequential,streaming}` | `sequential` | Stage by stage over all scans, or scan by scan with one worker per scan (needs `--embeddings-only`) |
| `--describe-options` | - | off | Print every option as one JSON object (`schema_version` 1) for a command builder and exit with status 0, without running a stage |
| `--plan` | - | off | Sequential mode: print the input kind, paths, stages, input QC rows and subjects of this run as one JSON object (`schema_version` 1) and exit with status 0, without running a stage or writing a file; in streaming mode it lists the scans that would run, processing none and writing no file |
| `--auto` | - | off | At each choice the run would otherwise ask at a prompt or stop on, take the first candidate in sorted read order and log the pick at INFO; a mixed input (T1 files and Morphologist outputs) takes the Morphologist outputs, T1 files below a sourcedata folder with no Morphologist output take `t1`; a choice an option, a `--scan-choices` line or the Config file decides stays decided |
| `--n-workers` | `N` | `0` (CPU count) | Number of parallel scan workers in streaming mode |
| `--worker-timeout` | `SECONDS` | `7200` | Streaming mode: time limit of one scan's run; a longer run ends FAILED |
| `--stop-on-error`, `--no-stop-on-error` | - | on | Stop the run at the first failed stage |
| `--parallel`, `--no-parallel` | - | off | Stage 1: schedule Morphologist through soma-workflow |
| `--trailer-input-check`, `--no-trailer-input-check` | - | off | Stage 1: judge each gzip-compressed input by its gzip size trailer instead of decompressing it; blind spot: a file damaged before an intact size trailer gets qc 1 |
| `--sulcal-recognition`, `--no-sulcal-recognition` | - | on | Stage 1: run Morphologist's sulcal recognition, which labels the graphs (10-20 min per subject); off: unlabelled graphs give no whole-brain volume in stage 2 and no sulcal snapshots |
| `--verbose`, `--no-verbose` | - | off | Verbose output; sets the log level to DEBUG unless `--log-level` is given |
| `--log-level` | `{DEBUG,INFO,WARNING,ERROR,CRITICAL}` | `INFO` | Log level of the pipeline logger |
| `--log-dir` | `LOG_DIR` | `<datasets_root>/derivatives/.log`, else `<outputs_path>/.log` | Folder of the pipeline log file `pipeline.log` |
| `--log-to-file`, `--no-log-to-file` | - | on | Write `pipeline.log` in the log folder |
| `--log-to-console`, `--no-log-to-console` | - | on | Show the pipeline log on the console |
| `--log` | `[DIR]` | no run log | Write a run log per stage in DIR; bare `--log`: each stage's default log folder, plus this run's log in `<datasets_root>/derivatives/.log/` |
| `--profile` | `DIR` | off | Profile this run and its Python children into DIR (same as `CHAMPOLLION_PROFILE=DIR`) |
| `--profile-mode` | `{cpu,light}` | `cpu` | Profiling mode; needs `--profile` |
| `--env` | `[PATH]` | not read | Read `HF_TOKEN` and the `CHAMPOLLION_*` root paths from the .env file PATH; bare `--env`: `./.env` |
| `--input-path` | `INPUT_PATH` | none | Input to process: T1 MRI files or Morphologist outputs (same as INPUT) |
| `--input-kind` | `INPUT_KIND` | detected from INPUT | Kind of the input, `t1` or `morphologist` |
| `--output-path` | `DIR` | `<data-path>/<dataset-name>` | Dataset root holding `derivatives/` (same as OUTPUT) |
| `--datasets-root` | `DATASETS_ROOT` | `<data-path>/<dataset-name>` | Dataset root holding `derivatives/` (same as OUTPUT) |
| `--data-path` | `DATA_PATH` | `<repo>/data` | Parent folder of the default dataset root |
| `--dataset-name` | `DATASET_NAME` | name of the input folder | Dataset name, used in the generated Champollion configuration |
| `--outputs-path` | `OUTPUTS_PATH` | `OUTPUT/derivatives/champollion_V1` | Champollion output folder |
| `--models-path` | `MODELS_PATH` | empty: stage 4 model source order | Local models folder, used when Hugging Face download is off |
| `--champollion-v1-path` | `CHAMPOLLION_V1_PATH` | the installed champollion_V1 (directory holding the `champollion` package) | Path of the champollion_V1 checkout; Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--morphologist-graphs` | `MORPHOLOGIST_GRAPHS` | `OUTPUT/derivatives/morphologist-6.0` | Morphologist subjects folder read by stage 2 |
| `--path-to-graph` | `PATH_TO_GRAPH` | `t1mri/*/default_analysis/folds/3.3/base` | Folder of the sulcal graphs below each subject |
| `--graph-label` | `LABEL [LABEL ...]` | empty: none | Label of a labelling set (the text after the last underscore of a graph folder name, for example `auto` for `default_session_auto`), repeatable, in priority order: each subject folder holding several labelling sets takes the first given name it holds; a `--scan-choices` `graph_label` wins (see the Scan choices section of docs/usage.md) |
| `--session` | `REGEX` | empty: no `ses-` filter, every session is its own scan | A regular expression matched at the start of the `ses-` folder name of a scan (Python `re.match`), for graph selection: anchored at the start of the folder name, its `ses-` prefix kept (for example `ses-2`); outside BIDS mode it also matches the t1mri acquisition folder name of a classic subject folder (`<subject>/t1mri/<acquisition>`, for example `3TV0`; every acquisition folder it matches is kept); a value equal to a folder name of the input selects that folder alone (`--session ses-1` keeps `ses-1`, not `ses-10`) |
| `--run` | `REGEX` | empty: no `run-` filter, every run is its own scan | A regular expression matched at the start of the `run-` folder name of a scan (Python `re.match`), for graph selection: anchored at the start of the folder name, its `run-` prefix kept (for example `run-1`); a value equal to a folder name of the input selects that folder alone (`--run run-1` keeps `run-1`, not `run-10`) |
| `--analysis` | `REGEX` | empty: no `ana-` filter, every analysis is its own scan | A regular expression matched at the start of the `ana-` folder name of a scan (Python `re.match`), for graph selection: anchored at the start of the folder name, its `ana-` prefix kept (for example `ana-default`); a value equal to a folder name of the input selects that folder alone (`--analysis ana-1` keeps `ana-1`, not `ana-10`) |
| `--scan-choices` | `FILE` | empty: no file | Tab-separated file with a header line and the columns `participant_id` (subject folder name), `acquisition` (t1mri acquisition folder name, left empty for a subject folder holding no t1mri folder), `graph_label` (a label) and `graph_folder` (a graph folder relative to the subject folder, one line per folder): stage 2 keeps for each subject folder named the graphs of the acquisition folders on its lines (outside BIDS mode, one line per acquisition folder), of that labelling set and of those graph folders alone (see the Scan choices section of docs/usage.md) |
| `--acquisition-default` | `NAME [NAME ...]` | empty: no default | Acquisition folder names in priority order (the option may be repeated): outside BIDS mode, each classic subject folder left with several acquisition folders and named on no `--scan-choices` line takes the first given name that `--session` keeps in it; a name no subject folder holds is skipped (see the Scan choices section of docs/usage.md) |
| `--cortical-tiles-output` | `CORTICAL_TILES_OUTPUT` | `OUTPUT/derivatives` | Output folder of cortical_tiles (stage 2) |
| `--njobs` | `NJOBS` | `22` | Number of parallel jobs of cortical_tiles |
| `--sk-qc-path` | `SK_QC_PATH` | none | QC file passed to cortical_tiles |
| `--skel-seed` | `SKEL_SEED` | the seed in `pipeline_loop_2mm.json` | Skeleton seed passed to cortical_tiles |
| `--labelling-session` | `LABELLING_SESSION` | chosen per subject | Labelling session read by cortical_tiles and the snapshots |
| `--bids`, `--no-bids` | - | off | Input follows the BIDS layout (`subjects/sub-*/ses-*/...`); passed to cortical_tiles |
| `--allow-prefix-ids`, `--no-allow-prefix-ids` | - | off | Deprecated, no effect: a subject ID that is a strict prefix of another (`sub-1`, `sub-10`) is accepted; kept so a replayed config still parses |
| `--allow-version-mismatch`, `--no-allow-version-mismatch` | - | off: a mismatch exits with status 2 | Run on when the given Mask version or per-region map differs from the local model set's: one WARNING per region model name, and the flag is passed to stage 4 |
| `--allow-removed-keys`, `--no-allow-removed-keys` | - | off | Run a `--config` file holding a removed key (the removed skeleton key of 1.0.0 files) as is: one WARNING, the key ignored, the file unchanged, and the flag passed to stage 2; without it the key is taken out of the file (a backup `<file>.<YYYYmmdd-HHMMSS>.bak` kept beside it), and a run at a terminal without `--auto` first asks keep or update |
| `--masks-version` | `MASKS_VERSION` | `canonical_corrected_26_1` | Mask version of the crops, embeddings and snapshots (`canonical_25` or `canonical_corrected_26_1`); without it, on a local model set (`--models-path`, Hugging Face off), stages 2, 3 and 4 use, for each region model name, the Mask version that the local model set names; the run exits with status 2 before any stage when that set lacks a model for a region model name the run processes or names no single Mask version for one, and when a given Mask version differs from the set's (unless `--allow-version-mismatch`) |
| `--region-masks` | `REGION_MASKS [REGION_MASKS ...]` | none: read from a local model set | Mask version of each region model, as `NAME=VERSION` entries (e.g. `SC-sylv_left=canonical_25`), passed to stages 2, 3 and 4 instead of `--masks-version`; not with `--masks-version` |
| `--crops-path` | `CROPS_PATH` | inferred below `OUTPUT/derivatives` | 2mm crops folder read by stages 3 and 4 |
| `--regions` | `REGIONS [REGIONS ...]` | all 56 regions | Regions to crop and embed |
| `--embeddings-path` | `EMBEDDINGS_PATH` | `OUTPUT/derivatives/champollion_V1/<masks-version>/region_embeddings` | Per-region embeddings folder (stage 4 output, stage 5 input) |
| `--embeddings-only`, `--no-embeddings-only` | - | off | Inference-only run; required by `--mode streaming` |
| `--overwrite`, `--no-overwrite` | - | off | Recompute embeddings already present (stage 4) |
| `--cpu`, `--no-cpu` | - | off | Compute the embeddings on the CPU, without CUDA |
| `--checkpoint-epoch` | `CHECKPOINT_EPOCH` | `80` | Training epoch whose checkpoint computes the embeddings |
| `--checkpoint-epochs` | `CHECKPOINT_EPOCHS [CHECKPOINT_EPOCHS ...]` | none | Epoch of one model, as `<model id>=N`; wins over `--checkpoint-epoch` |
| `--per-model-folders`, `--no-per-model-folders` | - | off | Write the embeddings of each model to its own folder |
| `--models-cache` | `MODELS_CACHE` | `OUTPUT/derivatives/champollion_V1/models_cache` | Folder of the downloaded models |
| `--hf-enabled`, `--no-hf-enabled` | - | off | Take the models from the Hugging Face repository `--hf-repo-id` |
| `--hf-repo-id` | `HF_REPO_ID` | none | Hugging Face model repository, e.g. `neurospin/Champollion_V1` |
| `--model` | `MODEL` | every model id | Combine and snapshot only this model id (stages 5 and 6) |
| `--snapshots-path` | `SNAPSHOTS_PATH` | `OUTPUT/derivatives/champollion_V1/<masks-version>/snapshots` | Snapshots output folder (stage 6) |
| `--reference-data-path` | `REFERENCE_DATA_PATH` | none (UMAP snapshots skipped) | UMAP reference data folder of the snapshots |
| `--champollion-data-root` | `CHAMPOLLION_DATA_ROOT` | `CHAMPOLLION_DATA_ROOT` variable | Champollion data root passed to the snapshots |
| `--dataset-localization` | `DATASET_LOCALIZATION` | `local` | Name of the champollion_V1 dataset localization file used in streaming mode |
| `--datasets` | `DATASETS [DATASETS ...]` | `example` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--labels` | `LABELS [LABELS ...]` | `Sex` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--classifier-name` | `CLASSIFIER_NAME` | `svm` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--subsets` | `SUBSETS [SUBSETS ...]` | `full` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--epochs` | `EPOCHS [EPOCHS ...]` | none | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--split` | `SPLIT` | `random` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--cv` | `CV` | `5` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--splits-basedir` | `SPLITS_BASEDIR` | none | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--idx-region-evaluation` | `IDX_REGION_EVALUATION` | none | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |
| `--short-name` | `SHORT_NAME` | `eval` | Config file field, read by no stage and not by champollion-train; kept so existing YAML files load |

Scans and Morphologist QC (stage 2; details in the Scan choices section of docs/usage.md): every `sub`, `ses`, `run` and `ana` folder holding a graph is its own scan, and `--session`, `--run` and `--analysis` keep only some of them. When the input holds a `qc/qc.tsv` Morphologist QC file (columns `participant_id`, `bids`, `morpho_qc`), a scan whose row says `Bad` is a failed Morphologist run: its subject is left out of stage 2 and listed in `input_qc.tsv` with the reason `morphologist_failed`, and the run ends with exit status 3 (partial). A row with a `sul-` entity in its `bids` cell wins over the rows without one.

</details>

<details>
<summary>Advanced: running stages one by one</summary>

Each stage also has its own command; with `/data/myproject/` as the dataset root:

```bash
pixi run champollion-morphologist /data/myproject/sourcedata /data/myproject/
pixi run champollion-cortical-tiles /data/myproject/derivatives/morphologist-6.0 /data/myproject/derivatives/ \
    --path-to-graph "t1mri/default_acquisition/*/folds/3.1"
pixi run champollion-config /data/myproject/derivatives/cortical_tiles-2026/crops/canonical_25/2mm \
    --dataset myproject --output /data/myproject/derivatives/champollion_V1/configs
pixi run champollion-embeddings neurospin/Champollion_V1 /data/myproject/ --masks canonical_25
pixi run champollion-combine /data/myproject/derivatives/champollion_V1/canonical_25/region_embeddings/ \
    --output-path /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/
pixi run champollion-snapshots \
    --embeddings-dir /data/myproject/derivatives/champollion_V1/canonical_25/embeddings/ \
    --output-dir /data/myproject/derivatives/champollion_V1/canonical_25/snapshots/
```

[Usage](docs/usage.md) details each stage and lists every option.

</details>

Each run writes `replay_<timestamp>.yaml` in its logs folder, and `champollion-pipeline --config <that file>` rebuilds the
run's PipelineConfig; the secret `dataset.hf_token` is never written. See [Replay config](docs/usage.md#replay-config).

For inference on many scans, `champollion-pipeline --mode streaming --config my_pipeline.yaml` runs cortical_tiles and
the embeddings scan by scan, with one resident model; see [Streaming mode](docs/usage.md#streaming-mode).

The `main.py` file at the repository root remains as a backward-compatible shim of `champollion-pipeline`.

---

## 1. Installation

### Prerequisites

- [Pixi](https://pixi.sh/) package manager, version 0.80.0 or newer (`pixi.toml` declares `requires-pixi = ">=0.80.0"`). Check with `pixi --version`; upgrade an existing install with `pixi self-update`. Pixi older than 0.68 fails with `expected a string, found table` instead of a version message.
- Linux x86-64. The BrainVISA neuro-forge packages exist for linux-64 only, so there is no native macOS or Windows build. On Windows, use WSL2 (see [Windows (WSL2)](#windows-wsl2)).
- Git
- [BrainVISA / Morphologist](https://brainvisa.info) — required for stage 1 only (sulcal graph extraction). If you already have Morphologist `.arg` graphs, you can skip stage 1 and start from stage 2.

### Setup

Clone the repository and install all dependencies:

```bash
mkdir Champollion && cd Champollion
git clone --recurse-submodules https://github.com/neurospin/champollion_pipeline.git
cd champollion_pipeline
pixi run install-all
```

![Terminal recording of a fresh install: cloning the repository, then pixi run install-all installing dependencies, running the smoke tests and ending with the install health check reporting all checks passed](docs/_static/install-demo.gif)

The recording is played back ten times faster than real time. To record it again, run `scripts/record_install_demo.sh`.

`pixi install` (or the first `pixi run`) installs `champollion_pipeline`, `champollion_utils` v0.5.0 and the two submodule packages (`champollion_V1`, `cortical_tiles`), each in the environments that use it, with no further install command. `install-all` initializes the git submodules, reinstalls `champollion_V1` and `cortical_tiles` in editable mode, creates the `data/` directory, and runs the smoke tests and the install health check.

Prefer an interactive, guided setup instead? Run `./install.sh` (or `pixi run setup` once `pixi install -e default` has run) — the install wizard asks where you're running the pipeline and what you'll use it for, then runs the matching install command for you.

To enter the managed environment interactively:

```bash
pixi shell
```

### Windows (WSL2)

1. Install WSL2 with an Ubuntu distribution.
2. Open the Ubuntu shell and follow the normal Linux install above inside it.

CUDA works through the Windows NVIDIA driver's WSL support: install the driver on Windows, not inside Ubuntu.

Keep datasets in the Linux filesystem (for example under your home directory in Ubuntu), not under `/mnt/c`, because `/mnt/c` is slow.

### macOS

macOS: not supported yet; a Docker image is planned.

### Uninstallation

```bash
pixi run uninstall        # Remove installed packages and cloned repos
pixi run uninstall-all    # Also remove Pixi-managed dependencies
```

> ⚠️ `uninstall-all` removes the `data/` folder as well. Back up any data stored there first.

### Updating an existing install

```bash
pixi run update
```

`pixi run update` also updates `external/cortical_tiles` to its recorded commit and reinstalls it.

If you hit issues (submodule URL mismatch, missing `hatchling`, stale pixi tasks, etc.),
see [docs/migration.md](docs/migration.md) for symptoms and fixes.

---

## 2. Pipeline stages

`champollion-pipeline` runs these six stages in order; each also has its own console script. [Usage](docs/usage.md) gives each stage's examples, subsections and full option table.

| Stage | Command | Purpose | Details |
|---|---|---|---|
| 1 | `champollion-morphologist` | Segment T1 MRI scans into Morphologist sulcal graphs (skip it when you have `.arg` graphs) | [Stage 1](docs/usage.md#stage-1--generate-morphologist-graphs) |
| 2 | `champollion-cortical-tiles` | Crop 28 sulcal regions per hemisphere at 2 mm, plus a whole-brain volume | [Stage 2](docs/usage.md#stage-2--extract-sulcal-region-crops) |
| 3 | `champollion-config` | Write the Champollion YAML dataset configuration (training only) | [Stage 3](docs/usage.md#stage-3--generate-champollion-configuration) |
| 4 | `champollion-embeddings` | Compute the per-region embeddings with the pre-trained encoders | [Stage 4](docs/usage.md#stage-4--generate-embeddings) |
| 5 | `champollion-combine` | Collect the per-region embedding CSVs into one folder | [Stage 5](docs/usage.md#stage-5--combine-embeddings) |
| 6 | `champollion-snapshots` | Render sulcal graph, tile mask and UMAP snapshots | [Stage 6](docs/usage.md#stage-6--generate-visualization-snapshots) |

---

## Run logs

Every stage script takes `--log [PATH]` (champollion_utils 0.3.0 or later), and so does `generate_masks.py`.
With it, the run's whole output is also written to a run-log file.

`--log=PATH` writes the run log to the file PATH (missing parent folders are created).

A bare `--log` writes it to the script's default folder, in a file named `<stage>_<YYYYmmdd-HHMMSS>.log`:

| Script | Bare `--log` folder |
|---|---|
| `champollion-morphologist` | `<output>/derivatives/morphologist-6.0/.log` |
| `champollion-cortical-tiles` | `<output>/cortical_tiles-2026/.log` |
| `champollion-config` | `<dataset>/derivatives/champollion_V1/<masks>/.log` |
| `champollion-embeddings` | `<datasets_root>/derivatives/champollion_V1/<masks>/.log` |
| `champollion-combine` | `<--output-path>/.log` |
| `champollion-snapshots` | `<--output-dir>/.log` |
| `champollion-train` | `<--output_dir>/.log`; without `--output_dir`: `~/.local/state/champollion_pipeline/logs` (`$XDG_STATE_HOME/champollion_pipeline/logs` when set) |
| `champollion-prune` | `<dataset>/derivatives/.log` |
| `champollion-purge` | `<dataset>/derivatives/.log` |
| `champollion-labelling-qc` | `.log` next to the output TSV |
| `champollion-pipeline` | `<datasets_root>/derivatives/.log` |
| `generate_masks.py` | `<--output_dir>/.log` |

A bare `--log` placed just before a positional argument takes that argument as its PATH: pass `--log=PATH`,
or put a bare `--log` last or before another option.

The run log holds everything written to standard output and standard error during the run, including the
output of every child process (for example the `Running command:` lines and their subprocess output).

It starts with a header giving the command line, the working directory, the start time and the process id.

It ends with a footer giving the exit code and the elapsed time.

The terminal still shows the same output, unchanged: the run log is a copy.

`champollion-pipeline` runs the stages in-process: with a bare `--log`, each stage writes its own run log to that stage's
default folder above.

`champollion-pipeline --log=DIR` writes one run log per stage, `DIR/<stage>_<YYYYmmdd-HHMMSS>.log`.

In a pipeline config file, the top-level key `log:` does the same (`null`: no run log, `""`: each stage's
default folder, a path: that directory); the command line wins over the config.

---

## Project Structure

```
champollion_pipeline/
├── external/
│   ├── champollion_V1/         # Self-supervised encoder submodule (contrastive learning)
│   └── cortical_tiles/         # Sulcal region crop extraction submodule
├── reference_data/             # NOT shipped (gitignored) — pre-trained UMAP models go here, obtained separately
├── src/
│   └── champollion_pipeline/   # Installable Python package (entry points: champollion-*)
│       ├── cli.py                   # Pipeline orchestrator and command line (champollion-pipeline)
│       ├── pipeline_stages.py       # The six pipeline stage classes run by champollion-pipeline, and their path helpers
│       ├── generate_morphologist_graphs.py
│       ├── run_cortical_tiles.py
│       ├── run_cortical_tiles_graphs.py       # Stage 2 graph discovery: the --graphs map handed to cortical_tiles
│       ├── run_cortical_tiles_inputs.py       # Stage 2 input listing, --path-to-graph resolution and input QC rows
│       ├── run_cortical_tiles_whole_brain.py  # Stage 2 whole-brain fusion, labelling pre-check and ventricle removal
│       ├── derivatives_layout.py
│       ├── dataset_input_record.py  # Records the input path in a config-less dataset folder; a different input exits 2
│       ├── path_inference.py        # Infers the dataset root and Morphologist graph folder from the input path
│       ├── generate_champollion_config.py
│       ├── generate_embeddings.py
│       ├── put_together_embeddings.py
│       ├── generate_snapshots.py
│       ├── train_champollion.py
│       ├── generate_masks.py
│       ├── prune_failed_subjects.py
│       ├── purge_subject.py
│       ├── profile_report.py        # Aggregates a --profile run dir into report.json (pixi run profile-report)
│       ├── input_kind_choice.py     # Asks or stops on an ambiguous champollion-pipeline input (--input-kind)
│       ├── option_description.py    # Prints every champollion-pipeline option as one JSON object (--describe-options)
│       ├── plan_mode.py             # Prints what a sequential run would do as one JSON object, writing nothing (--plan)
│       ├── scan_choice.py           # Asks or stops, before any stage, on several acquisitions, sessions, runs or analyses (--session, --scan-choices)
│       ├── scan_choice_graphs.py    # Asks or stops, before any stage, on several labelling sets or graphs of one hemisphere (--graph-label, --scan-choices)
│       ├── run_cancel.py            # Cancel of a run on SIGTERM or SIGINT: SIGKILL to the process tree, run_status.json cancelled, exit 143 or 130
│       ├── run_status.py            # Writes <outputs_path>/run_status.json: stage-level and per-subject progress of a run, read by the batch GUI
│       ├── stage_progress.py        # Reads and atomically writes a stage's progress.json (subject counts) in its output folder
│       ├── utils/                   # Shared helpers (listed in its README.md), among them:
│       │   └── scan_choices.py      # Exact-name-first filter rule and the --scan-choices table (participant_id, acquisition, graph_label, graph_folder)
│       ├── process_setup.py
│       ├── cli_options.py           # Registry of champollion-pipeline arguments, one per config field
│       ├── cli_script.py            # ChampollionPipeline script class: parser, parse-time refusals, run-log spool
│       ├── env_file.py              # Reads champollion-pipeline --env files and CHAMPOLLION_* variables (python-dotenv)
│       ├── flag_aliases.py          # Kebab-case flag helper: deprecated underscore aliases that log a WARNING
│       ├── replay_config.py         # Writes the replay config of a champollion-pipeline run into its logs folder (--config replays it)
│       ├── removed_config_keys.py   # An old --config file holding a removed key: kept as is or the key taken out, a backup beside it
│       ├── run_masks.py             # Resolves the run's per-region Mask version map once before stage 1 (--region-masks)
│       ├── mask_version_checks.py   # Stops champollion-pipeline before stage 1 when a Mask version contradicts the local model set (--allow-version-mismatch)
│       ├── _stage_base.py           # Template base class of the pipeline stages of champollion-pipeline
│       ├── generate_labelling_qc.py
│       └── generate_labelling_qc_rows.py # Row builders of the labelling QC TSV: graph discovery, subject and scan rows, TSV writer
├── data/                       # Created by install-all; not committed
└── pixi.toml
```

### Console scripts

Installing the package provides these entry points, declared in
`pyproject.toml`'s `[project.scripts]`:

| Command | Module | Purpose |
|---|---|---|
| `champollion-morphologist` | `generate_morphologist_graphs.py` | Step 1 — run Morphologist over raw T1 MRI to produce sulcal graphs |
| `champollion-cortical-tiles` | `run_cortical_tiles.py` | Step 2 — extract sulcal region crops from Morphologist graphs |
| `champollion-config` | `generate_champollion_config.py` | Step 3 — write the Champollion YAML dataset configuration |
| `champollion-embeddings` | `generate_embeddings.py` | Step 4 — compute per-region embeddings from a pre-trained model |
| `champollion-combine` | `put_together_embeddings.py` | Step 5 — collect the per-region CSVs into one output directory |
| `champollion-snapshots` | `generate_snapshots.py` | Step 6 — render UMAP visualization snapshots |
| `champollion-train` | `train_champollion.py` | Optional — train a `champollion_V1` encoder for one sulcal region |
| `champollion-prune` | `prune_failed_subjects.py` | Maintenance — delete cortical_tiles outputs for QC-failing scans (crop ids) |
| `champollion-purge` | `purge_subject.py` | Maintenance — delete all cortical_tiles derivatives for one subject folder or one crop id |
| `champollion-labelling-qc` | `generate_labelling_qc.py` | QC — flag scans (subjects with `--path_to_graph`) whose Morphologist labelled graphs (e.g. `deepcnn_session_auto`) are missing, so they will be left out of the whole-brain output |
| `champollion-pipeline` | `cli.py` | Pipeline — run the enabled stages in order, with one option per config field |

`generate_masks.py` also ships in the package but declares no console script.

Graph discovery outside the stages (details in the Graph discovery in generate_masks and the compare tools section of docs/usage.md): without `--path_to_graph_supervised`, `generate_masks.py` reads each subject's labelled graphs found by graph discovery of `--labeled_subjects_dir`, whatever the folder names, leaves unlabelled graphs out, and stops with an error naming each graph when one subject and side has several labelled graphs. Without `--path_to_graph_a` or `--path_to_graph_b`, `pixi run compare-databases` (and `src/compare.py databases`) reads the campaign's graphs from graph discovery, keeping the graphs whose folder name is `--label_a` or `--label_b`, one per subject and side.

### Training notes (`champollion-train`)

What the pinned `champollion_V1` does when `champollion-train` runs it:

- **Sparse files.** With `--load-sparse`, the data module reads one `<sub>.npy` per subject from each of the three folders of a region entry (`coords_all`, `numpy_all`, `foldlabel_all`), where `<sub>` is the subject id. The old suffixed names (`_coords`, `_skeleton_values`, `_foldlabel_values`) are no longer read. Every region entry must define `coords_all`, and the three paths must be folders, not files.
- **Whole-brain sparse inputs are not available yet.** Nothing in the pipeline writes these per-subject files; the opt-in `--sparse` path that produces them is planned.
- **DataLoader workers.** On CUDA the default is `num_cpu_workers: 24` (46 on CPU). `--njobs` still overrides it.
- **Model summary.** The `torchinfo` summary is printed without a forward pass, except for a single-region ConvNet, the only case where the summary runs one. A ResNet backbone, or a run over several regions, prints the layer table only.
- **Evaluation messages.** `evaluate.py` reports its progress (for example `Model weights loaded`) through the champollion_V1 logger, not `print`; only the final `Saved embeddings to ...` line is still printed.

### Comparing embeddings with CKA (`src/run_cka.py`)

`src/run_cka.py` compares two sets of embeddings (`--path_a`, `--path_b`) with the champollion_V1 CKA module, in single-pair, flat-directory or nested-directory mode. By default it pairs subjects by exact ID in the `--subject_column` column. To compare two acquisitions of the same subjects (for example `aa0001_3TV0` against `aa0001_3TV1`), pair them by a subject key instead:

| Option | Default | Meaning |
|---|---|---|
| `--id-regex` | none | Python regular expression with exactly one capture group. It is searched anywhere in each `--subject_column` value, and the subject key is the text of the group. |
| `--id-regex-a` | none | Expression used in place of `--id-regex` for the `--path_a` embeddings. |
| `--id-regex-b` | none | Expression used in place of `--id-regex` for the `--path_b` embeddings. |
| `--min-common` | `10` | With a regex option only: a pair whose two files share fewer subject keys fails. |

A side without an expression keeps its subject IDs as keys. Keys are read as text, so leading zeros are kept. For each pair, run_cka writes `pairing.tsv` (columns `key`, `id_a`, `id_b`, one row per shared key in ascending order) and two copies of the CSV files with each subject ID replaced by its key (`subject_keys_a.csv`, `subject_keys_b.csv`) in the pair's output directory, and the CKA module reads these copies.

An invalid expression, or one without exactly one capture group, exits with status 2. A pair fails when a file is a `.pt` file, cannot be read as UTF-8 CSV text, lacks the `--subject_column` column, holds a subject ID the expression does not match, an empty ID or an empty key, holds two rows with the same key, shares fewer keys than `--min-common`, cannot have its copies written, or when the CKA module exits non-zero. In single-pair mode a failing pair exits with status 2. In directory mode, an ERROR names the region and both files, the other pairs still run, and the run exits with status 2 at the end. A region present on one side only gets a WARNING and does not change the exit status. Without a regex option, run_cka behaves as before.

Known limit: the CKA module reads the copies with pandas, so keys that are equal as numbers (`01` and `1`) may be merged there.

## Testing

```bash
pixi run test               # All tests
pixi run test-unit          # Unit tests only
pixi run test-integration   # Integration tests only
pixi run test-smoke         # Smoke tests only
pixi run test-cov           # Tests with coverage report
pixi run test-fast          # Stop on first failure
```

## Troubleshooting

### `ModuleNotFoundError: No module named 'champollion_pipeline'`

pixi installs `champollion_pipeline`, `champollion_utils` and the submodule packages (`champollion_V1`, `cortical_tiles`) with each environment that uses them: run `pixi install` (or any `pixi run`) from the repository root, after the submodules are checked out (`git submodule update --init`). If you reinstalled Pixi, changed environments, or ran `pixi run uninstall`, run the install step again before any pipeline task:

```bash
pixi run install-embeddings   # re-installs champollion_pipeline, champollion_V1, and champollion_utils
```

This must be run from the repository root (the directory containing `pixi.toml`).

### `pixi run champollion-embeddings` task not found

The `champollion-*` entry-point tasks were added in a recent release. If you are on an older checkout, update first:

```bash
pixi run update-pipeline   # pulls latest code and pixi.lock from origin
pixi run install-embeddings
```

### `pixi run update-submodules` fails with a rebase conflict

If a submodule has local commits that conflict with the remote tip, the update aborts. These submodules are upstream dependencies — local commits inside them are not expected. Run:

```bash
git submodule update --init --remote --force external/champollion_V1
git submodule update --init --remote --force external/cortical_tiles
```

This resets each submodule to the remote tip, discarding any local commits inside it.

---

## Dependencies

All dependencies are managed through `pixi.toml`. Core requirements:

- Python ≥ 3.10
- PyTorch
- BrainVISA / Morphologist (for stage 1 only — see [brainvisa.info](https://brainvisa.info))
- huggingface-hub
