"""Stage 4 parse-time check of a local model set against the crops' Mask version: its model_set.json masks, then the
Mask version of each region model name of the run."""

import argparse
import logging
import os
from collections.abc import Mapping
from os.path import join

from champollion_pipeline.models.cache import MODEL_SET_FILE_NAME, read_model_set
from champollion_pipeline.models.checkpoint import find_region_models
from champollion_pipeline.models.region_mask_versions import (
    MASK_CONFLICT,
    MASK_UNRESOLVED,
    RegionMaskVersion,
    resolve_region_mask_versions,
)
from champollion_pipeline.utils.region_masks import REGION_MASKS_DEST

logger = logging.getLogger(__name__)


def find_run_region_names(args: argparse.Namespace) -> tuple[str, ...]:
    """The sorted distinct region model names of the run's models: the regions of find_region_models(models_path),
    only those named by --regions when it is given; () when find_region_models raises ValueError (resolve_model_run
    refuses that run when it starts). O(n log n) in the number of model directories."""
    try:
        entries = find_region_models(args.models_path)
    except ValueError:
        return ()
    regions = getattr(args, "regions", None)
    return tuple(sorted({entry.region for entry in entries if regions is None or entry.region in regions}))


def _read_local_marker_masks(models_dir: str, parser: argparse.ArgumentParser) -> str | None:
    """The masks of models_dir/model_set.json, None when absent; exit 2 naming it when read_model_set refuses it."""
    if not os.path.isfile(join(models_dir, MODEL_SET_FILE_NAME)):
        return None
    try:
        return read_model_set(models_dir).masks
    except ValueError as err:
        parser.error(str(err))


def _describe_region_mismatch(
    name: str, entry: RegionMaskVersion, mapped: str | None, masks: str | None, has_marker: bool
) -> str | None:
    """The mismatch text of one resolved or conflicting region model name, None when it agrees or is not checked.

    masks is --masks without a --region-masks map, None with one (mapped is then the map's value for name)."""
    if entry.status == MASK_CONFLICT:
        return f"{name}: the model set names {' and '.join(repr(value) for value in entry.named)}"
    version = entry.version
    if masks is None and mapped is not None and mapped != version:
        return f"{name}: --region-masks names {mapped!r}, the model set {version!r} ({entry.source})"
    if masks is not None and not has_marker and version != masks:
        return f"{name}: the model set names {version!r} ({entry.source}), --masks {masks!r}"
    return None


def _collect_region_findings(
    args: argparse.Namespace, region_map: Mapping[str, str] | None, has_marker: bool
) -> tuple[list[str], list[str]]:
    """(mismatch texts, unresolved region model names) over the run's region model names, in sorted order."""
    names = find_run_region_names(args)
    if not names:
        return [], []
    entries = resolve_region_mask_versions(args.models_path)
    masks = args.masks if region_map is None else None
    mismatches: list[str] = []
    unresolved: list[str] = []
    for name in names:
        entry = entries.get(name)
        if entry is None or entry.status == MASK_UNRESOLVED:
            unresolved.append(name)
            continue
        mapped = None if region_map is None else region_map.get(name)
        text = _describe_region_mismatch(name, entry, mapped, masks, has_marker)
        if text is not None:
            mismatches.append(text)
    return mismatches, unresolved


def _format_unresolved_record(
    models_dir: str, unresolved: list[str], region_map: Mapping[str, str] | None, masks: str
) -> str:
    """The one WARNING record text naming models_dir, the unresolved region model names and their crops version."""
    if region_map is None:
        names, tail = ", ".join(unresolved), f"from the --masks {masks!r} crops unchecked"
    else:
        names = ", ".join(
            f"{name} (--region-masks {region_map[name]!r})" if name in region_map else f"{name} (not in --region-masks)"
            for name in unresolved
        )
        tail = "from their mapped crops unchecked"
    return (
        f"{models_dir}: no known Mask version for the region model name(s) {names} in model_set.json, "
        f"PROVENANCE.csv or the folder name; embedding them {tail}"
    )


def check_local_model_set(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Check a local model set against the crops' Mask version: its model_set.json masks against --masks (without a
    --region-masks map), then each region model name of the run against --masks or its mapped Mask version.

    Not a local directory: nothing. An invalid model_set.json: exit 2 naming it. Mismatches: one exit 2 naming each,
    or with --allow-version-mismatch one WARNING record per mismatch. Unresolved region model names (and no exit):
    one WARNING record naming them. Never changes the namespace."""
    models_dir, masks = args.models_path, args.masks
    if not os.path.isdir(models_dir):
        return
    path = join(models_dir, MODEL_SET_FILE_NAME)
    marker_masks = _read_local_marker_masks(models_dir, parser)
    region_map = getattr(args, REGION_MASKS_DEST, None)
    mismatches, unresolved = _collect_region_findings(args, region_map, marker_masks is not None)
    is_marker_mismatch = region_map is None and marker_masks is not None and marker_masks != masks
    if (is_marker_mismatch or mismatches) and not args.allow_version_mismatch:
        parts: list[str] = []
        if is_marker_mismatch:
            parts.append(
                f"{path} masks {marker_masks!r} and --masks {masks!r} differ: the local model set was trained on "
                f"{marker_masks!r} crops; pass --masks {marker_masks!r}, or --allow-version-mismatch to run with both"
            )
        if mismatches:
            parts.append(
                f"Mask version mismatch under {models_dir}: {'; '.join(mismatches)}; pass crops of the model's Mask "
                "version, or --allow-version-mismatch to run with both"
            )
        parser.error("; ".join(parts))
    if is_marker_mismatch:
        logger.warning(
            f"{path} masks {marker_masks!r} and --masks {masks!r} differ; running anyway (--allow-version-mismatch): "
            f"crops {masks!r}, models trained on {marker_masks!r}"
        )
    for text in mismatches:
        logger.warning(f"{text}; running anyway (--allow-version-mismatch)")
    if unresolved:
        logger.warning(_format_unresolved_record(models_dir, unresolved, region_map, masks))
