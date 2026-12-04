"""Streaming consumer: embed scans through one resident EmbeddingEngine as their crops arrive.

One call per process (not thread-safe: RunLogCapture redirects fds 1/2 and the readiness
checker re-indexes the tiles tree at each poll). Scans already embedded are skipped; a bad
scan is FAILED, never raised; the loop returns on drain (producers done and nothing ready)
or on stall. While one scan is embedded, CONSUMER_EMBEDDING_MARKER in the log folder names it and
the embeddings files it may append to: after a cancel, the orchestrator deletes that scan's rows.
"""

from __future__ import annotations

import csv
import glob
import logging
import os
import time
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from enum import Enum

import champollion_utils.logger  # noqa: F401 - installs Logger.trace/output
import pandas as pd
from champollion_utils.logger import LOG, OUTPUT
from champollion_utils.run_log import RunLogCapture

from champollion_pipeline.config import DatasetConfig
from champollion_pipeline.derivatives_layout import compute_region_embeddings_dir
from champollion_pipeline.embedding_engine import EmbeddingEngine
from champollion_pipeline.file_indexer import ScanId, SubjectEligibilityChecker
from champollion_pipeline.generate_embeddings import GenerateEmbeddings
from champollion_pipeline.models.cache import write_json_atomic
from champollion_pipeline.models.epoch_spec import parse_epoch_specs, resolve_model_epochs
from champollion_pipeline.process_setup import init_pipeline_process

from .barrier import embeddings_layout, poll_ready_scans, scan_embeddings_exist
from .settings import StreamingSettings
from .stages import SCAN_TILES_DIRNAME, compute_scan_tiles_dir, find_scan_crops_root
from .worker import TILES_COMPLETE_MARKER, tiles_marker_matches

logger = logging.getLogger(__name__)

CONSUMER_LOG_NAME = "consumer.log"


class ConsumerStatus(str, Enum):
    """Outcome of one scan in the consumer."""

    OK = "ok"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class ConsumerResult:
    """Outcome of one scan."""

    scan: ScanId
    status: ConsumerStatus


class _ScanFailure(Exception):
    """A scan cannot be embedded or written; the message says why."""


class _ReadinessChecker(SubjectEligibilityChecker):
    """Ready = completion marker of this masks_version plus every region's crop inputs."""

    def __init__(self, cortical_tiles_output: str, masks_version: str, regions: Sequence[str]) -> None:
        self._cortical_tiles_output = cortical_tiles_output
        self._masks_version = masks_version
        self._region_files: dict[str, tuple[str, str]] = {}
        for region in regions:
            side = "L" if region.endswith("_left") else "R"
            for name in (f"{side}skeleton.npy", f"{side}skeleton_subject.csv"):
                self._region_files[f"{region}/mask/{name}"] = (region, name)
        super().__init__(
            subjects_dir=os.path.join(cortical_tiles_output, SCAN_TILES_DIRNAME),
            required_patterns=[TILES_COMPLETE_MARKER, *self._region_files],
            stage_name="consumer",
        )

    def scan_has_pattern(self, scan_id: ScanId, pattern: str) -> bool:
        tiles = compute_scan_tiles_dir(self._cortical_tiles_output, scan_id)
        if pattern == TILES_COMPLETE_MARKER:
            return super().scan_has_pattern(scan_id, pattern) and tiles_marker_matches(tiles, self._masks_version)
        if pattern in self._region_files:
            region, name = self._region_files[pattern]
            crops = find_scan_crops_root(tiles, self._masks_version)
            if crops is None:
                return False
            crop = GenerateEmbeddings._find_crop_dir(None, crops, region)
            rel = os.path.relpath(os.path.join(crops, crop, "mask", name), tiles)
            return super().scan_has_pattern(scan_id, glob.escape(rel))
        return super().scan_has_pattern(scan_id, pattern)


def _check_inputs(scans: Iterable[ScanId], dataset: DatasetConfig) -> list[ScanId]:
    """The given scans as a list; TypeError / ValueError on unusable scans or dataset layout."""
    if isinstance(scans, str):
        raise TypeError(f"scans must be an iterable of ScanId, not a str: {scans!r}")
    items = list(scans)
    for scan in items:
        if not isinstance(scan, ScanId):
            raise TypeError(f"scans must hold only ScanId, got {type(scan).__name__} {scan!r}")
    for name in ("datasets_root", "cortical_tiles_output"):
        if not getattr(dataset, name):
            raise ValueError(f"DatasetConfig.{name} must not be empty")
    return items


def _skip(results: dict, scan: ScanId, reason: str) -> None:
    logger.log(OUTPUT, "consumer: scan %s skipped (%s)", scan.path_prefix, reason)
    results[scan] = ConsumerResult(scan, ConsumerStatus.SKIPPED)


def _write_rows(
    scan: ScanId, tables: dict[tuple[str, str], pd.DataFrame], layout: dict, dataset: DatasetConfig
) -> None:
    """Append the scan's row to each model's embeddings file (files already holding it are skipped)."""
    base = compute_region_embeddings_dir(dataset.datasets_root, dataset.masks_version)
    paths = {key: os.path.join(base, layout[key]) for key in tables}
    for key, path in paths.items():
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            with open(path, newline="") as handle:
                header = next(csv.reader(handle), [])
            if header != list(tables[key].columns):
                raise _ScanFailure(f"{path} has columns {header}, not {list(tables[key].columns)}")
    for key, table in tables.items():
        if scan_embeddings_exist(scan, dataset.datasets_root, dataset.masks_version, [key[0]], relpaths=[layout[key]]):
            continue
        path = paths[key]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new_file = not os.path.isfile(path) or os.path.getsize(path) == 0
        table.to_csv(path, mode="a", header=new_file, index=False)


def _embed_tables(engine: EmbeddingEngine, models: Sequence[tuple[str, str]], scan: ScanId, crops: str) -> dict:
    """One single-row embedding table per (region, model id), ID set to str(scan)."""
    tables = {}
    for region, model_id in models:
        table = engine.embed_crops(region, crops, model_id=model_id)
        label = f"{region}/{model_id}" if model_id else region
        if len(table) != 1:
            raise _ScanFailure(f"model {label} gave {len(table)} embedding rows, expected 1")
        table["ID"] = str(scan)
        dims = table.drop(columns=["ID"])
        if dims.isna().to_numpy().any():
            logger.warning("consumer: scan %s model %s: embedding holds NaN", scan.path_prefix, label)
        tables[(region, model_id)] = table
    return tables


# Names the scan being embedded and the embeddings files of the run, while that scan is embedded.
CONSUMER_EMBEDDING_MARKER = "consumer_embedding.json"


def _write_embedding_marker(settings: StreamingSettings, layout: dict, scan: ScanId, dataset: DatasetConfig) -> None:
    """Write CONSUMER_EMBEDDING_MARKER: the scan being embedded and every model file of the run; an OSError fails
    the scan (_ScanFailure naming the marker)."""
    path = os.path.join(settings.log_dir, CONSUMER_EMBEDDING_MARKER)
    base = compute_region_embeddings_dir(dataset.datasets_root, dataset.masks_version)
    content = {"scan": str(scan), "files": sorted(os.path.join(base, rel) for rel in layout.values())}
    try:
        write_json_atomic(path, content)
    except OSError as error:
        raise _ScanFailure(f"embedding marker {path} not written: {error}") from error


def remove_embedding_marker(log_dir: str) -> None:
    """Remove CONSUMER_EMBEDDING_MARKER from log_dir; absent: nothing; another OSError: one warning."""
    path = os.path.join(log_dir, CONSUMER_EMBEDDING_MARKER)
    try:
        os.remove(path)
    except FileNotFoundError:
        return
    except OSError as error:
        logger.warning("consumer embedding marker %s not removed: %s", path, error)


def _embed_scan(
    engine: EmbeddingEngine, layout: dict, scan: ScanId, dataset: DatasetConfig, settings: StreamingSettings
) -> ConsumerResult:
    """Embed every model of one ready scan and write its rows, the embedding marker naming the scan meanwhile; never
    raises."""
    logger.log(LOG, "consumer: embedding scan %s", scan.path_prefix)
    tiles = compute_scan_tiles_dir(dataset.cortical_tiles_output, scan)
    try:
        crops = find_scan_crops_root(tiles, dataset.masks_version)
        if crops is None:
            raise _ScanFailure(f"no crops for masks version {dataset.masks_version} under {tiles}")
        _write_embedding_marker(settings, layout, scan, dataset)
        tables = _embed_tables(engine, list(layout), scan, crops)
        _write_rows(scan, tables, layout, dataset)
    except (Exception, SystemExit) as error:
        logger.error("consumer: scan %s failed: %s: %s", scan.path_prefix, type(error).__name__, error, exc_info=error)
        return ConsumerResult(scan, ConsumerStatus.FAILED)
    finally:
        remove_embedding_marker(settings.log_dir)
    logger.log(OUTPUT, "consumer: scan %s embedded (%d models)", scan.path_prefix, len(tables))
    return ConsumerResult(scan, ConsumerStatus.OK)


def _poll_loop(context: dict, pending: list[ScanId], producers_done, results: dict) -> list[ScanId]:
    """Embed scans as they become ready; return the scans still pending at drain or stall."""
    settings, engine, layout, dataset, checker = (
        context["settings"],
        context["engine"],
        context["layout"],
        context["dataset"],
        context["checker"],
    )
    last_progress = None
    while pending:
        draining = producers_done.is_set()
        now = time.monotonic()
        ready = poll_ready_scans(checker, pending)
        for scan in ready:
            results[scan] = _embed_scan(engine, layout, scan, dataset, settings)
        pending = [scan for scan in pending if scan not in ready]
        if ready:
            last_progress = now
        elif draining:
            break
        elif last_progress is None:
            last_progress = now
        elif now - last_progress >= settings.consumer_stall_timeout:
            logger.warning(
                "consumer: stalled %s s with %d scans pending", settings.consumer_stall_timeout, len(pending)
            )
            break
        if not pending:
            break
        time.sleep(settings.poll_interval)
    return pending


def _consume(context: dict, ordered: list[ScanId], producers_done, results: dict) -> None:
    """Resume, then poll and embed; every scan of ``ordered`` ends with a result."""
    dataset, regions, layout = context["dataset"], context["regions"], context["layout"]
    relpaths = list(layout.values())
    pending = []
    for scan in ordered:
        if scan_embeddings_exist(scan, dataset.datasets_root, dataset.masks_version, regions, relpaths=relpaths):
            _skip(results, scan, "embeddings already present")
        else:
            pending.append(scan)
    context["checker"] = _ReadinessChecker(dataset.cortical_tiles_output, dataset.masks_version, regions)
    for scan in _poll_loop(context, pending, producers_done, results):
        logger.error(
            "consumer: scan %s failed: never ready (region inputs or %s completion marker missing)",
            scan.path_prefix,
            dataset.masks_version,
        )
        results[scan] = ConsumerResult(scan, ConsumerStatus.FAILED)


def run_consumer(
    settings: StreamingSettings,
    dataset: DatasetConfig,
    scans: Iterable[ScanId],
    producers_done,
    models_path: str,
) -> list[ConsumerResult]:
    """Embed ``scans`` as their crops arrive; one result per distinct scan, in sorted order.

    ``producers_done`` is any object with ``is_set()``; once set, the first poll that finds no
    ready scan ends the run. ``models_path`` is already fetched.
    """
    init_pipeline_process()
    items = _check_inputs(scans, dataset)
    ordered = sorted(set(items))
    results: dict[ScanId, ConsumerResult] = {}
    if settings.dry_run:
        for scan in ordered:
            _skip(results, scan, "dry run")
        return [results[scan] for scan in ordered]

    log_path = os.path.join(settings.log_dir, CONSUMER_LOG_NAME)
    with ExitStack() as stack:
        try:
            capture = stack.enter_context(RunLogCapture(log_path))
        except OSError as error:
            for scan in ordered:
                logger.error("consumer: scan %s failed: run log %s unusable: %s", scan.path_prefix, log_path, error)
                results[scan] = ConsumerResult(scan, ConsumerStatus.FAILED)
            return [results[scan] for scan in ordered]
        default_epoch, epochs = parse_epoch_specs(dataset.checkpoint_epochs, dataset.checkpoint_epoch)
        engine = EmbeddingEngine(models_path, settings.device, epoch=default_epoch, epochs=epochs)
        regions = engine.regions
        if not regions:
            raise ValueError(f"No region model under models path {models_path}")
        models = engine.models
        resolve_model_epochs(default_epoch, epochs, [model_id for _, model_id in models])
        layout = embeddings_layout(models, dataset.per_model_folders)
        context = {"settings": settings, "engine": engine, "regions": regions, "layout": layout, "dataset": dataset}
        try:
            _consume(context, ordered, producers_done, results)
        finally:
            capture.exit_code = 1 if any(r.status is ConsumerStatus.FAILED for r in results.values()) else 0
    return [results[scan] for scan in ordered]
