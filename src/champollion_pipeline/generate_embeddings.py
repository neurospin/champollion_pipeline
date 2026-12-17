#!/usr/bin/env python3
"""
Wrapper script to generate sulcal embeddings per region.
Calls champollion/evaluate.py for each region in models_path.
"""

import argparse
import cProfile
import logging
import os
import pstats
import re
import shutil
import sys
import tempfile
import warnings
from datetime import datetime
from io import StringIO
from os.path import abspath, dirname, exists, join
from pathlib import Path

from champollion.metrics.cka_coherence import CKACoherenceTester, test_models_coherence_from_directory
from champollion_utils.script_builder import ScriptBuilder

from champollion_pipeline._stage_base import PARTIAL_STATUS
from champollion_pipeline.derivatives_layout import DEFAULT_MASKS_VERSION as DEFAULT_MASKS_VERSION
from champollion_pipeline.derivatives_layout import (
    compute_models_cache_dir,
    compute_region_embeddings_dir,
    compute_run_log_derivatives_dir,
    compute_run_log_path,
)
from champollion_pipeline.models.cache import MODEL_SET_FILE_NAME as MODEL_SET_FILE_NAME
from champollion_pipeline.models.cache import ModelSet as ModelSet
from champollion_pipeline.models.cache import ensure_models_cache_dir, find_marker_model_version, write_json_atomic
from champollion_pipeline.models.cache import read_model_set as read_model_set
from champollion_pipeline.models.cache import write_model_set as write_model_set
from champollion_pipeline.models.checkpoint import DEFAULT_CHECKPOINT_EPOCH as DEFAULT_CHECKPOINT_EPOCH
from champollion_pipeline.models.checkpoint import (
    evaluation_model_dir,
    uses_best_weights_stand_in,
    weights_source,
)
from champollion_pipeline.models.embeddings_options import (  # noqa: V104 - reference name
    CheckpointEpochAction as _CheckpointEpochAction,  # noqa: F401 - reference name
)
from champollion_pipeline.models.embeddings_options import add_embeddings_arguments
from champollion_pipeline.models.embeddings_qc import (
    EMBEDDINGS_FILENAME,
    OUTPUT_QC_FILENAME,
    compute_crop_input_paths,
    compute_excluded_subjects,
    fetch_named_files_qc_rows,
    log_absent_crop_inputs,
    read_model_width,
    remove_subject_rows,
    write_model_widths,
)
from champollion_pipeline.models.embeddings_reuse import (
    INPUT_QC_FILENAME,
    log_dropped_rows,
    plan_existing_file,
    read_run_ids,
    write_reused_rows,
)
from champollion_pipeline.models.fetch import HuggingFaceStrategy as HuggingFaceStrategy
from champollion_pipeline.models.fetch import InteractiveFallbackStrategy as InteractiveFallbackStrategy
from champollion_pipeline.models.fetch import LocalPathStrategy as LocalPathStrategy
from champollion_pipeline.models.fetch import ModelFetchStrategy as ModelFetchStrategy
from champollion_pipeline.models.fetch import RemoteArchiveStrategy as RemoteArchiveStrategy
from champollion_pipeline.models.fetch import fetch_model_set, fetch_model_set_for_args, recording_fetch_failure
from champollion_pipeline.models.fold_progress import save_raised_fold_count
from champollion_pipeline.models.local_model_set_check import check_local_model_set
from champollion_pipeline.models.model_run import ModelRun, ModelRunRefused, resolve_model_run
from champollion_pipeline.models.region_crops import (
    compute_map_provenance,
    compute_region_crops_dir,
    fetch_input_qc_rows,
    find_crop_dir,
    refuse_legacy_with_map,
    refuse_unmapped_regions,
    refuse_unnamed_models_folder,
)
from champollion_pipeline.models.version_options import (
    check_version_mismatch,
    resolve_masks_default,
    resolve_model_version_alias,
)
from champollion_pipeline.process_setup import init_pipeline_process
from champollion_pipeline.stage_progress import write_progress
from champollion_pipeline.utils.pipeline_commit import read_pipeline_commit
from champollion_pipeline.utils.qc_report import log_qc_exclusions, read_qc_tsv, write_qc_tsv
from champollion_pipeline.utils.region_masks import refuse_masks_with_region_masks

PROVENANCE_FILE_NAME = "provenance.json"
FAILED_STATUS = 1
_PROFILING_DEPRECATION = "--profiling is deprecated, removed in 2.0: use --profile DIR (or main.py --profile DIR)"

logger = logging.getLogger(__name__)


class GenerateEmbeddings(ScriptBuilder):
    """Script for generating sulcal embeddings per region via champollion/evaluate.py."""

    def __init__(self):
        super().__init__(
            script_name="generate_embeddings",
            description="Generate sulcal embeddings per region using champollion/evaluate.py.",
        )
        add_embeddings_arguments(self)
        self._models_source: dict | None = None
        self._excluded_subjects: frozenset[str] = frozenset()
        self._run: ModelRun | None = None
        self.models_fetch_failed: bool = False
        self.output_qc_exclusions: tuple[int, str] | None = None

    def _make_regions_tmpdir(self, models_path: str) -> str:
        """Return a temp dir containing symlinks to only the requested region subdirs."""
        missing = [r for r in self.args.regions if not os.path.isdir(join(models_path, r))]
        if missing:
            raise FileNotFoundError(
                f"Model folder(s) not found for {len(missing)} requested region(s): {', '.join(missing)} "
                f"(models_path searched: {models_path})"
            )
        tmpdir = tempfile.mkdtemp(prefix="champollion_regions_")
        for region in self.args.regions:
            os.symlink(join(models_path, region), join(tmpdir, region))
        return tmpdir

    def _get_derivatives_folder(self) -> str:
        """Return the derivatives folder to use, resolving --legacy and --cortical_version."""
        if getattr(self.args, "legacy", False):
            return "deep_folding-2025"
        return self.args.cortical_version

    def _get_crops_2mm_dir(self, datasets_root: str) -> str:
        """Return the 2mm crops directory, resolving --legacy and --masks."""
        derivatives = join(datasets_root, "derivatives", self._get_derivatives_folder())
        if getattr(self.args, "legacy", False):
            return join(derivatives, "crops", "2mm")
        return join(derivatives, "crops", self.args.masks, "2mm")

    def _patch_config_paths(self, config_path: str, target_folder: str) -> None:
        """Rewrite the derivatives folder in every YAML under config_path in-place."""
        pattern = re.compile(r"(derivatives/)([^/\n]+)(/crops(?:/[^/\n]+)*/2mm)")
        patched = 0
        for yaml_file in Path(config_path).rglob("*.yaml"):
            text = yaml_file.read_text()
            new_text = pattern.sub(lambda m: f"{m.group(1)}{target_folder}{m.group(3)}", text)
            if new_text != text:
                yaml_file.write_text(new_text)
                patched += 1
        if patched:
            logger.trace(f"Patched {patched} YAML file(s): derivatives folder → {target_folder}")

    def _compute_extract_dir(self) -> str:
        """Return the absolute models cache dir: --models-cache if given, else the dataset-tree default."""
        override = getattr(self.args, "models_cache", None)
        if override is not None:
            return abspath(override)
        return compute_models_cache_dir(self.args.datasets_root)

    def parse_args(self, args: list[str] | None = None) -> argparse.Namespace:
        """Parse args, refuse --masks or --legacy beside --region-masks, then resolve the model and mask versions."""
        parsed = super().parse_args(args)
        refuse_masks_with_region_masks(self.parser, self.args)
        refuse_legacy_with_map(self.args, self.parser)
        resolve_model_version_alias(self.args, self.parser)
        refuse_unnamed_models_folder(self.args, self.parser)
        resolve_masks_default(self.args, self.parser)
        check_version_mismatch(self.args, self.parser)
        check_local_model_set(self.args, self.parser)
        return parsed

    def fetch_models(self, models_path):
        """Fetch the model set with fetch_model_set (models/fetch.py) and keep its models source for provenance."""
        self._models_source = None
        with recording_fetch_failure(self):  # models_fetch_failed: True only when an Exception is raised here
            extract_to = ensure_models_cache_dir(self._compute_extract_dir())
            fetched, self._models_source = fetch_model_set_for_args(models_path, extract_to, self.args, fetch_model_set)
        return fetched

    def _build_provenance(self, fetched_models_path: str) -> dict:
        """masks, model_version, checkpoint_epoch, models_source and pipeline_commit of this run, in that order."""
        model_version = find_marker_model_version(fetched_models_path)
        if model_version is None:
            model_version = getattr(self.args, "model_version", None)
        return {
            "masks": self.args.masks,
            **compute_map_provenance(self.args),
            "model_version": model_version,
            "checkpoint_epoch": self.args.checkpoint_epoch,
            "models_source": self._models_source,
            "pipeline_commit": read_pipeline_commit(),
        }

    def _write_provenance(self, output_base: str, provenance: dict) -> str:
        """Atomically write <output_base>/provenance.json and return its path; OSError fails the stage."""
        os.makedirs(output_base, exist_ok=True)
        path = join(output_base, PROVENANCE_FILE_NAME)
        write_json_atomic(path, provenance)
        logger.output(f"Provenance written: {path}")
        return path

    def _validate_inputs(self):
        pass

    def default_log_path(self) -> str:
        """Run-log path of a bare --log: .log/embeddings_<stamp>.log in the dataset's champollion_V1/<masks> folder."""
        return compute_run_log_path(
            compute_run_log_derivatives_dir(
                "embeddings", self.args.datasets_root.rstrip("/"), masks_version=self.args.masks
            ),
            "embeddings",
            datetime.now().astimezone(),
        )

    def run(self):
        """Execute the embeddings pipeline script."""
        self._validate_inputs()
        if self.args.profiling:
            warnings.warn(_PROFILING_DEPRECATION, FutureWarning, stacklevel=2)
            return self._run_with_profiling()
        return self._run_normal()

    def _run_with_profiling(self):
        """Run pipeline with cProfile enabled."""
        profiler = cProfile.Profile()
        profiler.enable()

        try:
            result = self._run_normal()
        finally:
            profiler.disable()
            stats = pstats.Stats(profiler)
            stats.sort_stats("cumulative")
            stats.dump_stats("embeddings_profile.prof")
            logger.output(
                "Profiling results saved to embeddings_profile.prof "
                "(view with: python -m pstats embeddings_profile.prof)"
            )
            stream = StringIO()
            stats_print = pstats.Stats(profiler, stream=stream)
            stats_print.sort_stats("cumulative")
            stats_print.print_stats(20)
            logger.output(stream.getvalue())

        return result

    def _run_normal(self):
        """Execute the embeddings pipeline script (normal mode)."""
        local_dir = os.getcwd()
        original_cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")

        if self.args.cpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            logger.trace("CPU mode enabled: CUDA_VISIBLE_DEVICES set to empty string")

        try:
            return self._run_pipeline(local_dir)
        finally:
            if original_cuda_visible_devices is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = original_cuda_visible_devices

    def _run_pipeline(self, local_dir):
        """Run embeddings generation using champollion/evaluate.py per region."""
        original_models_path = self.args.models_path
        self.output_qc_exclusions = None
        self.args.models_path = self.fetch_models(original_models_path)
        provenance = self._build_provenance(self.args.models_path)

        tmpdir = None
        if self.args.regions:
            tmpdir = self._make_regions_tmpdir(self.args.models_path)
            self.args.models_path = tmpdir

        script_dir = dirname(abspath(__file__))
        evaluate_script = abspath(
            join(script_dir, "..", "..", "external", "champollion_V1", "champollion", "evaluate.py")
        )

        datasets_root = self.args.datasets_root.rstrip("/")
        output_base = self.args.output or compute_region_embeddings_dir(datasets_root, self.args.masks)

        crops_2mm_dir = self._get_crops_2mm_dir(datasets_root)

        if self.args.subjects:
            warnings.warn(
                "--subjects is deprecated and ignored: each region uses the "
                "{side}skeleton_subject.csv next to its {side}skeleton.npy.",
                FutureWarning,
                stacklevel=2,
            )

        self._run = None
        cka_files = None
        try:
            refuse_unmapped_regions(self.args, self.parser, self._get_run)
            input_status = self._run_input_qc(crops_2mm_dir, output_base)
            if input_status == FAILED_STATUS:
                return input_status
            result = self._run_per_region(evaluate_script, crops_2mm_dir, output_base)
            self._remove_excluded_rows(output_base)
            output_status = self._run_output_qc(output_base)
            if self._run is not None:
                cka_files = self._run.compute_cka_files(output_base)
                if self._run.lists_models():
                    provenance["models"] = self._run.compute_provenance_models()
        finally:
            if tmpdir:
                shutil.rmtree(tmpdir)
            self.args.models_path = original_models_path
            self._run = None

        self._write_provenance(output_base, provenance)
        if self.args.run_cka:
            self._run_cka_test(output_base, cka_files)

        return result or output_status or input_status

    def _find_crop_dir(self, crops_2mm_dir: str, region_model_name: str) -> str:
        """The crop directory name of a model region name (models.region_crops.find_crop_dir)."""
        return find_crop_dir(crops_2mm_dir, region_model_name)

    def _compute_crop_inputs(self, crops_2mm_dir: str, region: str) -> tuple[str, str]:
        """The {side}skeleton.npy and {side}skeleton_subject.csv of region model ``region``, in its crop mask folder."""
        crops_dir = compute_region_crops_dir(self.args, self._get_derivatives_folder(), crops_2mm_dir, region)
        return compute_crop_input_paths(join(crops_dir, self._find_crop_dir(crops_dir, region), "mask"), region)

    def _get_run(self) -> ModelRun:
        """The models of the run, resolved once per run; a refused models tree or epoch id exits 2."""
        if self._run is None:
            try:
                self._run = resolve_model_run(
                    self.args.models_path,
                    self.args.checkpoint_epoch,
                    getattr(self.args, "checkpoint_epochs_by_id", {}),
                    bool(getattr(self.args, "per_model_folders", False)),
                )
            except ModelRunRefused as err:
                self.parser.error(str(err))
        return self._run

    def _run_input_qc(self, crops_2mm_dir: str, output_base: str) -> int:
        """Write <output_base>/input_qc.tsv, keep its qc 0 subjects; return the status of _report_qc_rows."""
        regions = dict.fromkeys(entry.region for entry in self._get_run().entries)
        log_absent_crop_inputs(logger, (path for r in regions for path in self._compute_crop_inputs(crops_2mm_dir, r)))
        derivatives = self._get_derivatives_folder()
        rows = fetch_input_qc_rows(self.args, derivatives, crops_2mm_dir, regions, self._find_crop_dir)
        self._excluded_subjects = compute_excluded_subjects(rows)
        return self._report_qc_rows(rows, join(output_base, INPUT_QC_FILENAME), "input")

    def _run_output_qc(self, output_base: str) -> int:
        """Write <output_base>/output_qc.tsv over each model; return the status of _report_qc_rows."""
        models = self._get_run().entries
        folders = self._get_run().compute_output_folders(output_base)
        write_model_widths((entry.path, folders[entry.path]) for entry in models)
        files = [
            (entry.label, join(folders[entry.path], EMBEDDINGS_FILENAME), read_model_width(entry.path))
            for entry in models
        ]
        rows = fetch_named_files_qc_rows(files, read_qc_tsv(join(output_base, INPUT_QC_FILENAME)))
        self.output_qc_exclusions = (len(compute_excluded_subjects(rows)), join(output_base, OUTPUT_QC_FILENAME))
        return self._report_qc_rows(rows, self.output_qc_exclusions[1], "output")

    def _report_qc_rows(self, rows: list[dict[str, object]], qc_path: str, step: str) -> int:
        """Write and log ``rows``; return 0, PARTIAL_STATUS with a qc 0 row, or FAILED_STATUS with no qc 1 row."""
        write_qc_tsv(qc_path, rows)
        n_excluded = log_qc_exclusions(rows, logger, step)
        if n_excluded == len(rows):
            logger.fail(f"no subject passed the embeddings {step} QC, see {qc_path}")
            return FAILED_STATUS
        return PARTIAL_STATUS if n_excluded else 0

    def _remove_excluded_rows(self, output_base: str) -> None:
        """Drop the qc 0 subjects from the full_embeddings.csv of each model of the run, reused ones too."""
        if not self._excluded_subjects:
            return
        for folder in self._get_run().compute_output_folders(output_base).values():
            path = join(folder, EMBEDDINGS_FILENAME)
            if exists(path):
                remove_subject_rows(path, self._excluded_subjects)

    def _run_per_region(self, evaluate_script: str, crops_2mm_dir: str, output_base: str) -> int:
        """Invoke champollion/evaluate.py for each model in models_path, with the weights of its own epoch.

        Every model is attempted even after a failure. Returns the first non-zero
        evaluate code, or 0 when all evaluated models succeed.
        """
        run = self._get_run()
        models = run.entries
        folders = run.compute_output_folders(output_base)

        n_models = len(models)
        logger.trace(f"Generating embeddings for {n_models} models → {output_base}")
        counts = {"total": n_models, "done": 0, "failed": 0, "skipped": 0}
        os.makedirs(output_base, exist_ok=True)
        write_progress(output_base, **counts)
        run_ids = read_run_ids(join(output_base, INPUT_QC_FILENAME))

        failed_models: list[str] = []
        first_failure = 0
        for fold, entry in enumerate(models, start=1):
            region, label, model_path = entry.region, entry.label, entry.path
            epoch = run.epoch_of(entry)
            # Machine-read by champollion_sulcal_mcp (FOLD_RE): one record per model directory.
            logger.trace(f"Fold {fold}/{n_models}: {label}")
            skels_path, subjects_path = self._compute_crop_inputs(crops_2mm_dir, region)
            saving_path = join(folders[model_path], EMBEDDINGS_FILENAME)

            reused, n_dropped = {}, 0
            if exists(saving_path) and not getattr(self.args, "overwrite", False):
                evaluate, reused, n_dropped = plan_existing_file(
                    logger, label, saving_path, subjects_path, self._excluded_subjects, run_ids
                )
                if not evaluate:
                    counts = save_raised_fold_count(output_base, counts, "skipped")
                    continue

            with evaluation_model_dir(model_path, epoch) as eval_model_path:
                os.makedirs(os.path.dirname(saving_path), exist_ok=True)
                # A recompute must never leave the previous run's output behind.
                if exists(saving_path):
                    os.remove(saving_path)
                    log_dropped_rows(logger, saving_path, n_dropped)

                cmd = [
                    sys.executable,
                    evaluate_script,
                    "-m",
                    eval_model_path,
                    "-sk",
                    skels_path,
                    "-i",
                    subjects_path,
                    "-s",
                    saving_path,
                ]

                weights = weights_source(model_path, epoch) or "<none found>"
                logger.trace(f"[Region {label}] weights: {weights}")
                if uses_best_weights_stand_in(model_path, epoch):
                    logger.warning(
                        f"[Region {label}] no epoch={epoch} checkpoint; "
                        f"best_model_weights.pt stands in for epoch {epoch} (interim)"
                    )
                code = self.execute_command(cmd, shell=False)
            if code != 0:
                failed_models.append(label)
                first_failure = first_failure or code
                if exists(saving_path):
                    os.remove(saving_path)
            elif reused:
                write_reused_rows(saving_path, reused)
            counts = save_raised_fold_count(output_base, counts, "done" if code == 0 else "failed")

        if failed_models:
            logger.fail(f"[FAILED] {len(failed_models)} region(s) failed: {', '.join(failed_models)}")
        return first_failure

    def _run_cka_test(self, output_base: str, model_files: dict[str, str] | None = None) -> None:
        """Run CKA coherence test on the generated embeddings.

        ``model_files`` maps each model label to its embeddings file; the matrix then names each model by label.
        None searches output_base for full_embeddings.csv files, named by their parent folder.
        """
        cka_output = join(output_base, "cka_results")
        logger.trace(f"Running CKA coherence test: embeddings {output_base}, output {cka_output}")

        try:
            if model_files is None:
                test_models_coherence_from_directory(
                    models_dir=output_base,
                    embedding_filename="full_embeddings.csv",
                    output_dir=cka_output,
                    subject_column="ID",
                )
            else:
                found = {label: path for label, path in model_files.items() if exists(path)}
                tester = CKACoherenceTester(found, subject_column="ID")
                tester.run_full_analysis()
                tester.save_results(cka_output)
                tester.print_summary()
            logger.output("CKA coherence test completed.")
        except Exception as e:
            logger.warning(f"CKA test failed - {e}", exc_info=True)


def main():
    """Main entry point."""
    init_pipeline_process()
    script = GenerateEmbeddings()
    return script.main()


if __name__ == "__main__":
    exit(main())
