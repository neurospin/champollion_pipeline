import glob
import json
import logging
import os
import shutil
from collections.abc import Collection, Container, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from champollion_pipeline.derivatives_layout import (
    DEFAULT_MASKS_VERSION,
    HEMISPHERES,
    compute_region_model_name,
    compute_region_model_names,
)
from champollion_pipeline.utils.file_backup import replace_keeping_backup
from champollion_pipeline.utils.qc_report import (
    CROP_FILE_STEMS,
    CROP_MASK_FOLDER,
    compute_participant_id,
    read_crop_subjects,
    select_qc_row,
)
from champollion_pipeline.utils.region_masks import REGION_MODEL_NAMES

# Keys an earlier pipeline wrote into <output>/pipeline_loop_2mm.json that cortical_tiles no longer reads.
REMOVED_CROP_CONFIG_KEYS = ("path_to_skeleton_with_hull",)
CROPS_DIRNAME = "crops"
DEFAULT_VOXEL_SIZE = 2.0
INPUT_TYPES_DEFAULT = ("skeleton", "foldlabel")
CROP_MARKER_FILENAME = "crops_complete.marker"
CROP_PASS_SIDES = ("L", "R")  # side of each of HEMISPHERES, in its order
RESOURCES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources")
_CROPPED = "_cropped_"  # separates the subject key from the kind in a cropped file name
_MARKER_ORDER = {name: index for index, name in enumerate(REGION_MODEL_NAMES)}


@dataclass
class CorticalTilesConfig:
    masks_version: str
    out_voxel_size: float


class CorticalTilesConfigFactory:
    @classmethod
    def from_args(cls, args) -> "CorticalTilesConfig":
        masks_version = args.masks if args.masks else DEFAULT_MASKS_VERSION
        return CorticalTilesConfig(masks_version=masks_version, out_voxel_size=2.0)

    @classmethod
    def from_pipeline_json(cls, path: str) -> "CorticalTilesConfig | None":
        if not os.path.exists(path):
            return None
        with open(path) as f:
            config = json.load(f)
        masks_version = config.get("masks_version", DEFAULT_MASKS_VERSION)
        return CorticalTilesConfig(masks_version=masks_version, out_voxel_size=2.0)


def compute_versioned_crops_dir(
    derivatives_dir: str, masks_version: str, voxel_size: float = DEFAULT_VOXEL_SIZE
) -> str:
    """Return <derivatives_dir>/crops/<masks_version>/<int(voxel_size)>mm.

    Pure: no I/O, no existence check, no validation of masks_version. Complexity: O(1).
    """
    return os.path.join(derivatives_dir, CROPS_DIRNAME, masks_version, f"{int(voxel_size)}mm")


def versioned_crops_exist(output_dir: str, masks_version: str, voxel_size: float) -> bool:
    crops_path = compute_versioned_crops_dir(output_dir, masks_version, voxel_size)
    if not os.path.isdir(crops_path):
        return False
    return any(True for _ in os.scandir(crops_path))


@dataclass(frozen=True)
class CropPass:
    """One generate_sulcal_regions.py invocation: the Sulcal regions of one side cropped with one Mask version."""

    version: str
    side: str
    regions: tuple[str, ...]


def compute_crop_targets(
    versions: Mapping[str, str] | None, masks: str, regions: Sequence[str]
) -> dict[str, list[str]]:
    """Mask version -> region model names of ``regions`` (left then right, run order) the run crops with it.

    Without a map (``versions`` None) every name goes to ``masks``; with one, each name to its paired version.
    Keys sorted. Raises KeyError for a name the map does not pair.
    """
    targets: dict[str, list[str]] = {}
    for region in dict.fromkeys(regions):
        for hemisphere in HEMISPHERES:
            name = compute_region_model_name(region, hemisphere)
            targets.setdefault(masks if versions is None else versions[name], []).append(name)
    return dict(sorted(targets.items()))


def compute_missing_hemispheres(wanted: Sequence[str], covered: frozenset[str] | None, is_overwrite: bool) -> list[str]:
    """Names of ``wanted`` to crop: all under ``is_overwrite`` or with no marker, else those ``covered`` lacks."""
    is_all = is_overwrite or covered is None
    result = [name for name in wanted if is_all or name not in covered]
    assert len(result) <= len(wanted), (
        "crop_passes_by_mask_version.compute_missing_hemispheres post: len(result) <= len(wanted)"
    )
    return result


def plan_crop_passes(to_crop: Mapping[str, Sequence[str]], regions: Sequence[str]) -> list[CropPass]:
    """One CropPass per (Mask version, side) holding a region model name of ``to_crop``.

    Versions sorted, L before R, regions in ``regions`` order; a name of no region of ``regions`` is ignored.
    """
    result = []
    for version in sorted(to_crop):
        names = set(to_crop[version])
        for hemisphere, side in zip(HEMISPHERES, CROP_PASS_SIDES, strict=True):
            cropped = tuple(
                region for region in dict.fromkeys(regions) if compute_region_model_name(region, hemisphere) in names
            )
            if cropped:
                result.append(CropPass(version, side, cropped))
    assert len(result) <= 2 * len(to_crop), (
        "crop_passes_by_mask_version.plan_crop_passes post: len(result) <= 2 * len(to_crop)"
    )
    return result


def list_regions_holding(names: Iterable[str], regions: Sequence[str]) -> list[str]:
    """Regions of ``regions`` (in order, once) holding a hemisphere whose region model name is in ``names``."""
    wanted = set(names)
    return [
        region
        for region in dict.fromkeys(regions)
        if any(compute_region_model_name(region, hemisphere) in wanted for hemisphere in HEMISPHERES)
    ]


def plan_unmapped_crop(names: Iterable[str], regions: Sequence[str]) -> tuple[list[str] | None, list[str]]:
    """(-r regions, region model names cropped) of a run without a map that must crop ``names``.

    The regions holding a name are cropped, both hemispheres; -r regions is None (the run's own) when that is
    every region of ``regions``.
    """
    cropped = list_regions_holding(names, regions)
    is_partial = len(cropped) < len(dict.fromkeys(regions))
    return (cropped if is_partial else None), compute_region_model_names(cropped)


def check_version_crops(  # noqa: PLR0913 - lacking added beside the five arguments of earlier calls
    derivatives_dir: str,
    crops: CorticalTilesConfig,
    wanted: Sequence[str],
    is_overwrite: bool,
    stage_logger: logging.Logger,
    lacking: Sequence[str] = (),
) -> list[str]:
    """Names of ``wanted`` to crop into the ``crops`` folder (Mask version, voxel size): all when it holds nothing,
    else those its marker does not list (all under ``is_overwrite``); one WARNING when crops are already there.

    ``lacking``: the scans that passed the input QC and lack a crop there; without ``is_overwrite``, a non-empty
    ``lacking`` crops all of ``wanted`` with one INFO record instead of a WARNING.
    """
    version = crops.masks_version
    if not versioned_crops_exist(derivatives_dir, version, crops.out_voxel_size):
        return list(wanted)
    if lacking and not is_overwrite:
        stage_logger.info(
            f"Crops for mask version '{version}' lack {len(lacking)} scan(s) that passed the input QC: cropping them."
        )
        return list(wanted)
    prior = read_marker_names(compute_versioned_crops_dir(derivatives_dir, version, crops.out_voxel_size))
    missing = compute_missing_hemispheres(wanted, prior, is_overwrite)
    if is_overwrite:
        stage_logger.warning(f"Overwriting existing crops for '{version}'.")
    elif not missing:
        stage_logger.warning(f"Crops for mask version '{version}' already exist. Use --overwrite to regenerate.")
    elif prior is None:
        stage_logger.warning(
            f"Crops for mask version '{version}' hold no {CROP_MARKER_FILENAME}: not complete, regenerating them."
        )
    else:
        stage_logger.warning(
            f"{CROP_MARKER_FILENAME} of mask version '{version}' does not list {', '.join(missing)}: "
            "not complete, cropping them."
        )
    return missing


def read_marker_names(crops_dir: str) -> frozenset[str] | None:
    """Region model names crops_dir's crops_complete.marker lists; None without a marker.

    A marker naming no region model name (written before markers listed names) counts as listing the 56;
    a line that is not a region model name is ignored.
    """
    try:
        with open(os.path.join(crops_dir, CROP_MARKER_FILENAME), encoding="utf-8") as marker:
            lines = marker.read().splitlines()
    except FileNotFoundError:
        return None
    names = frozenset(line.strip() for line in lines if line.strip() in _MARKER_ORDER)
    return names or frozenset(REGION_MODEL_NAMES)


def write_marker_names(crops_dir: str, names: Iterable[str]) -> str | None:
    """Write crops_dir's crops_complete.marker, one name per line in REGION_MODEL_NAMES order; return its path.

    Writes nothing (None) when ``names`` holds no region model name: an empty marker means every name.
    """
    listed = sorted({name for name in names if name in _MARKER_ORDER}, key=_MARKER_ORDER.__getitem__)
    if not listed:
        return None
    os.makedirs(crops_dir, exist_ok=True)
    path = os.path.join(crops_dir, CROP_MARKER_FILENAME)
    with open(path, "w", encoding="utf-8") as marker:
        marker.write("".join(f"{name}\n" for name in listed))
    return path


def remove_marker(crops_dir: str) -> frozenset[str]:
    """Delete crops_dir's crops_complete.marker; return the names it listed (none without a marker)."""
    prior = read_marker_names(crops_dir) or frozenset()
    with suppress(FileNotFoundError):
        os.remove(os.path.join(crops_dir, CROP_MARKER_FILENAME))
    return prior


def merge_skip_lists(merged: dict[str, list[Any]], skips: Mapping[str, Iterable[Any]]) -> None:
    """Append to ``merged`` each entry of ``skips`` its side does not hold yet, in file order."""
    for side, entries in skips.items():
        side_entries = merged.setdefault(side, [])
        side_entries.extend(entry for entry in entries if entry not in side_entries)


def migrate_legacy_crops(
    config_path: str, derivatives_abs: str, vox_str: str, is_overwrite: bool, stage_logger: logging.Logger
) -> bool:
    """Move legacy crops/<vox>/ under the masks version of the pipeline JSON at ``config_path``; False on an
    unresolved conflict. Under ``is_overwrite`` a conflict removes both folders. Records go to ``stage_logger``.
    """
    existing = CorticalTilesConfigFactory.from_pipeline_json(config_path)
    legacy_crops = os.path.join(derivatives_abs, CROPS_DIRNAME, vox_str)
    if existing is None or not os.path.isdir(legacy_crops):
        return True
    existing_masks_version = existing.masks_version
    target = os.path.join(derivatives_abs, CROPS_DIRNAME, existing_masks_version, vox_str)
    if not os.path.isdir(target):
        stage_logger.trace(f"Migrating legacy crops to versioned path: crops/{existing_masks_version}/...")
        shutil.move(legacy_crops, target)
        return True
    if not is_overwrite:
        stage_logger.error(
            f"Legacy crops found at crops/{vox_str}/ but versioned crops already exist "
            f"at crops/{existing_masks_version}/{vox_str}/. Please resolve manually or use --overwrite "
            "to remove both and regenerate."
        )
        return False
    stage_logger.warning(
        f"--overwrite: removing legacy crops/{vox_str}/ and existing crops/{existing_masks_version}/{vox_str}/..."
    )
    shutil.rmtree(legacy_crops)
    shutil.rmtree(target)
    return True


def warn_stale_bids(config_path: str, is_bids: bool, stage_logger: logging.Logger) -> bool:
    """WARNING through ``stage_logger`` when a run without --bids meets a config at ``config_path`` whose top-level
    bids is JSON true (left by an earlier --bids run); True when it warned. A missing or unreadable config: False."""
    if is_bids:
        return False
    try:
        with open(config_path) as f:
            config = json.load(f)
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict) or config.get("bids") is not True:
        return False
    stage_logger.warning(
        f"{config_path} sets bids true, left by an earlier --bids run; this run without --bids sets it to false."
    )
    return True


def settle_removed_crop_keys(config_path: str, is_allowed: bool, stage_logger: logging.Logger) -> dict[str, Any]:
    """Settle the REMOVED_CROP_CONFIG_KEYS that the JSON config at config_path holds; return the kept ones with values.

    is_allowed (--allow-removed-keys): one WARNING per key, the file left as it is, the keys returned. Else the keys
    are taken out of the file, a backup kept beside it, one WARNING per key naming the key, the file and the backup;
    {} returned. A missing or unreadable file, or one that is not a JSON object: {}.
    """
    try:
        with open(config_path) as f:
            config = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(config, dict):
        return {}
    found = [key for key in REMOVED_CROP_CONFIG_KEYS if key in config]
    if is_allowed:
        for key in found:
            stage_logger.warning(
                f"{config_path}: {key} is a removed key; it is left as it is and ignored (--allow-removed-keys)."
            )
        return {key: config[key] for key in found}
    if found:
        kept = {key: value for key, value in config.items() if key not in found}
        backup = replace_keeping_backup(config_path, json.dumps(kept, indent=3).encode())
        for key in found:
            stage_logger.warning(
                f"{config_path}: removed key {key} taken out of the file; its former content is kept in {backup}."
            )
    return {}


def write_crop_config(  # noqa: PLR0913 - kept optional, the five-argument calls unchanged
    path: str,
    input_abs: str,
    derivatives_abs: str,
    args: Any,
    sk_qc_abs: str,
    kept: Mapping[str, Any] | None = None,
) -> None:
    """Set the run's paths and options in the pipeline JSON config at ``path``, when it exists.

    generate_sulcal_regions.py derives graphs_dir and output_dir from -d when they are "$local"; -d being the
    output (not the dataset root), both are set explicitly so outputs land in the derivatives folder.
    ``args.path_to_graph`` None (graphs handed over as a --graphs map) writes no graph folder path (JSON null).
    ``kept``: removed keys settle_removed_crop_keys kept (--allow-removed-keys), set back when the file lacks them.
    """
    if not os.path.exists(path):
        return
    with open(path) as f:
        config = json.load(f)
    config["graphs_dir"] = input_abs
    config["output_dir"] = derivatives_abs
    config["brain_regions_json"] = os.path.join(RESOURCES_DIR, "sulci_regions_champollion_V1.json")
    config["path_to_graph"] = args.path_to_graph
    config["masks_version"] = args.masks if args.masks else DEFAULT_MASKS_VERSION
    config["skel_qc_path"] = sk_qc_abs
    config["bids"] = bool(args.bids)
    config.pop("skip_distbottom", None)
    for key, value in (kept or {}).items():
        config.setdefault(key, value)
    with open(path, "w") as f:
        json.dump(config, f, indent=3)


def list_target_hemispheres(names: Sequence[str], regions: Sequence[str]) -> list[tuple[str, str]]:
    """(Sulcal region, side) of ``regions`` (run order, once) x (L, R) whose region model name is in ``names``."""
    wanted = set(names)
    return [
        (region, side)
        for region in dict.fromkeys(regions)
        for hemisphere, side in zip(HEMISPHERES, CROP_PASS_SIDES, strict=True)
        if compute_region_model_name(region, hemisphere) in wanted
    ]


def list_crop_units(names: Sequence[str], regions: Sequence[str], is_mapped: bool) -> list[list[tuple[str, str]]]:
    """Units of list_target_hemispheres(names, regions): one per hemisphere when ``is_mapped`` (--region-masks),
    else one per Sulcal region holding its hemispheres."""
    hemispheres = list_target_hemispheres(names, regions)
    if is_mapped:
        return [[cell] for cell in hemispheres]
    return [[cell for cell in hemispheres if cell[0] == region] for region in dict.fromkeys(r for r, _ in hemispheres)]


def _judging_row(key: str, row_ids: Container[str], is_bids: bool) -> str | None:
    """The QC row id judging the subject key ``key`` (a Subject cell or the <key> of a cropped file), as the output QC
    matches it: its own row, else with ``is_bids`` the row of its participant_id."""
    return select_qc_row(key, row_ids, compute_participant_id(key, is_bids) if is_bids else None)


def _subject_csv(crops_dir: str, region: str, side: str, kind: str) -> str:
    """Path of the <side><stem>_subject.csv of ``kind`` in the mask folder of ``region``."""
    return os.path.join(crops_dir, region, CROP_MASK_FOLDER, f"{side}{CROP_FILE_STEMS.get(kind, kind)}_subject.csv")


def list_unskipped_passing_scans(rows: Mapping[str, int], skipped: Iterable[str], is_bids: bool) -> list[str]:
    """Row ids of ``rows`` with qc 1, in order, except each row judging a subject key of ``skipped`` (the subjects the
    skip lists of the output name, matched like the output QC): a scan named in a skip list counts as handled."""
    handled = {_judging_row(key, rows, is_bids) for key in skipped}
    return [scan for scan, qc in rows.items() if qc == 1 and scan not in handled]


def find_scans_lacking_crops(
    crops_dir: str,
    units: Sequence[Sequence[tuple[str, str]]],
    kinds: Sequence[str],
    scans: Iterable[str],
    is_bids: bool,
) -> list[str]:
    """Scans of ``scans`` (qc 1 row ids), sorted, once each, that name no key having a crop in some (region, side) cell
    of some unit: the subject CSV of each of ``kinds`` lists such a key. Read-only; an absent file holds no crop."""
    scans = list(dict.fromkeys(scans))
    row_ids = set(scans)
    lacking: set[str] = set()
    for unit in units:
        for region, side in unit:
            judged = [
                {
                    _judging_row(key, row_ids, is_bids)
                    for key in read_crop_subjects(_subject_csv(crops_dir, region, side, kind))
                }
                for kind in kinds
            ]
            covered = set.intersection(*judged) if judged else row_ids
            lacking |= row_ids - covered
    result = sorted(lacking)
    assert set(result) <= set(scans), "crops_match_input_qc.find_scans_lacking_crops post: set(result) <= set(scans)"
    return result


def _list_scope(crops_dir: str, hemispheres: Sequence[tuple[str, str]] | None) -> list[tuple[str, str]]:
    """``hemispheres``, or with None each Sulcal region folder of ``crops_dir`` holding a mask folder, sides L and R."""
    if hemispheres is not None:
        return list(hemispheres)
    if not os.path.isdir(crops_dir):
        return []
    regions = sorted(
        name for name in os.listdir(crops_dir) if os.path.isdir(os.path.join(crops_dir, name, CROP_MASK_FOLDER))
    )
    return [(region, side) for region in regions for side in CROP_PASS_SIDES]


def remove_scan_crop_files(
    crops_dir: str,
    scans: Collection[str],
    rows: Mapping[str, int],
    is_bids: bool,
    hemispheres: Sequence[tuple[str, str]] | None = None,
) -> list[str]:
    """Delete each <region>/mask/<side>*/<key>_cropped_<kind>.nii.gz (and its .minf) whose judging row of ``rows`` is
    in ``scans``, over ``hemispheres`` (None: every Sulcal region folder, L and R); return the paths removed, sorted.
    Subject CSVs and arrays are left as they are."""
    removed = []
    for region, side in _list_scope(crops_dir, hemispheres):
        pattern = os.path.join(
            glob.escape(os.path.join(crops_dir, region, CROP_MASK_FOLDER)), f"{side}*", "*_cropped_*.nii.gz"
        )
        for path in sorted(glob.glob(pattern)):
            key = os.path.basename(path).partition(_CROPPED)[0]
            if _judging_row(key, rows, is_bids) in scans:
                for name in (path, f"{path}.minf"):
                    with suppress(FileNotFoundError):
                        os.remove(name)
                removed.append(path)
    return sorted(removed)


def find_failing_crop_keys(
    crops_dir: str, rows: Mapping[str, int], is_bids: bool, hemispheres: Sequence[tuple[str, str]] | None = None
) -> list[tuple[str, str, list[str]]]:
    """(region, side, keys) per hemisphere of the scope (``hemispheres``; None: every Sulcal region folder, L and R)
    whose subject CSVs list keys judged by a qc 0 row of ``rows``; keys sorted, never empty. Read-only."""
    result = []
    for region, side in _list_scope(crops_dir, hemispheres):
        folder = os.path.join(crops_dir, region, CROP_MASK_FOLDER)
        listed: set[str] = set()
        for path in sorted(glob.glob(os.path.join(glob.escape(folder), f"{side}*_subject.csv"))):
            listed |= read_crop_subjects(path)
        keys = sorted(key for key in listed if rows.get(_judging_row(key, rows, is_bids)) == 0)
        if keys:
            result.append((region, side, keys))
    return result
