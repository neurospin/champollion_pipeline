"""UMAP snapshots: embedding CSV discovery and the matplotlib scatter plots."""

import argparse
import glob
import logging
import os
import os.path as osp
import re
from collections.abc import Callable

import champollion_utils.logger  # noqa: F401 - installs Logger.trace/output/fail (LOG 22, OUTPUT 25, FAIL 45)
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from champollion_utils.script_builder import ScriptBuilder

from champollion_pipeline.flag_aliases import add_kebab_argument

logger = logging.getLogger(__name__)

MODEL_HELP = (
    "Model id whose combined embeddings folder <embeddings_dir>/<id> the UMAP step renders. "
    "Without it a flat folder or the only model id folder is used; several model id folders are refused "
    "unless --auto is given."
)
AUTO_HELP = (
    "Without --model, when --embeddings-dir holds two or more model id folders, render the first model id folder "
    "in sorted order and log the pick at INFO"
)
AUTO_MODEL_PICK = "Model id folder picked by --auto: --model {pick} (candidates: {candidates})"

# Embeddings CSV names accepted by UMAP discovery, tried in order (first match wins).
_EMBEDDING_CSV_PATTERNS = (
    # _{region}--{hemi}--{model}_embeddings.csv
    re.compile(r"^_(?P<region>.+?)--(?P<hemi>left|right)--(?P<suffix>.+)_embeddings\.csv$"),
    # {region}_{hemi}_embeddings.csv (combine stage) and {region}_{hemi}_{suffix}_embeddings.csv
    re.compile(r"^(?P<region>.+?)_(?P<hemi>left|right)(?:_(?P<suffix>.+))?_embeddings\.csv$"),
)


def _parse_embedding_csv_name(name):
    """Parse (region, hemi) from an embeddings CSV filename.

    Accepted naming conventions:
      - Combine stage: {region}_{hemi}_embeddings.csv
      - Suffixed: {region}_{hemi}_{suffix}_embeddings.csv
      - Model: _{region}--{hemi}--{model}_embeddings.csv

    The region is the text before the first ``_left``/``_right`` hemisphere token
    and is kept unchanged (hyphens, underscores and dots), except that ``--`` is
    rewritten to ``_`` in the model naming. Region names must therefore not
    contain ``_left_``/``_right_`` or end with ``_left``/``_right``.

    Returns (region, hemi) or (None, None) if not parseable.
    """
    for index, pattern in enumerate(_EMBEDDING_CSV_PATTERNS):
        match = pattern.match(name)
        if match:
            region = match.group("region")
            if index == 0:
                region = region.replace("--", "_")
            return region, match.group("hemi")
    return None, None


def compute_umap_reference_paths(reference_data_dir, region, hemi):
    """Return (UMAP model path, reference coordinates path) of one region and hemisphere."""
    return (
        osp.join(reference_data_dir, f"umap_{region}_{hemi}.pkl"),
        osp.join(reference_data_dir, f"umap_{region}_{hemi}_coords.npy"),
    )


def compute_umap_snapshot_path(output_path, region, hemi):
    """Return the plot path of one pair: <base>_<region>_<hemi><ext>, ext .png when the path has none."""
    base, ext = osp.splitext(output_path)
    return f"{base}_{region}_{hemi}{ext or '.png'}"


def _iter_embedding_csvs(embeddings_dir):
    """Yield (path, region, hemi) per ``*_embeddings.csv`` in sorted order; (None, None) when unparseable."""
    for csv_path in sorted(glob.glob(osp.join(embeddings_dir, "*_embeddings.csv"))):
        region, hemi = _parse_embedding_csv_name(osp.basename(csv_path))
        yield csv_path, region, hemi


def _holds_embedding_csvs(folder):
    """Return True when ``folder`` holds a ``*_embeddings.csv`` directly."""
    return bool(sorted(glob.glob(osp.join(folder, "*_embeddings.csv"))))


def list_model_id_folders(embeddings_dir):
    """Return the sorted model ids: ``/``-joined folder paths under ``embeddings_dir`` holding ``*_embeddings.csv``."""
    ids = []
    for root, dirs, _files in os.walk(embeddings_dir):
        dirs.sort()
        if root != embeddings_dir and _holds_embedding_csvs(root):
            ids.append(osp.relpath(root, embeddings_dir).replace(os.sep, "/"))
    return sorted(ids)


def add_umap_reference_options(script: ScriptBuilder) -> None:
    """Register --reference-data-dir and --umap-region, the UMAP step's reference and region options, on the parser."""
    add_kebab_argument(
        script.parser,
        "--reference-data-dir",
        type=str,
        default=None,
        help="Path to pre-trained UMAP models and reference coords",
    )
    add_kebab_argument(
        script.parser,
        "--umap-region",
        type=str,
        default=None,
        help=(
            "Comma-separated list of region names to generate UMAP plots for "
            "(e.g. FColl-SRh,S.Or.). Defaults to all regions with available models."
        ),
    )


def add_umap_model_options(script: ScriptBuilder) -> None:
    """Register --model and --auto, the UMAP step's model id folder options, on the stage 6 parser."""
    script.add_optional_argument("--model", MODEL_HELP).add_flag("--auto", AUTO_HELP)


def choose_umap_embeddings_dir(args: argparse.Namespace) -> str | None:
    """Point args.embeddings_dir at the chosen model id folder; return the refusal message when none can be.

    A missing or non-existing --embeddings_dir leaves args unchanged and returns None (nothing to choose).
    """
    embeddings_dir = args.embeddings_dir
    if not (embeddings_dir and osp.isdir(embeddings_dir)):
        return None
    chosen, refusal = resolve_umap_embeddings_dir(embeddings_dir, args.model, auto=args.auto)
    if refusal:
        return refusal
    args.embeddings_dir = chosen
    return None


def resolve_umap_embeddings_dir(embeddings_dir, model_id=None, auto=False):
    """Return (folder to render, None), or (None, refusal message) when the model id folder cannot be chosen.

    With ``model_id``: ``<embeddings_dir>/<model_id>``. Without it: the flat folder when it holds CSV files itself, else
    the only model id folder; several model id folders are refused, naming each one, unless ``auto`` is set: then the
    first model id folder in sorted order is returned and one INFO record names it and every candidate.
    """
    ids = list_model_id_folders(embeddings_dir)
    listing = ", ".join(ids) if ids else "none"
    if model_id:
        chosen = osp.join(embeddings_dir, model_id)
        if osp.isdir(chosen):
            return chosen, None
        return None, f"--model {model_id}: no such model id folder in {embeddings_dir}; model id folders: {listing}"
    if _holds_embedding_csvs(embeddings_dir) or not ids:
        return embeddings_dir, None
    if len(ids) == 1:
        return osp.join(embeddings_dir, ids[0]), None
    if auto:
        logger.info(AUTO_MODEL_PICK.format(pick=ids[0], candidates=listing))
        return osp.join(embeddings_dir, ids[0]), None
    return None, f"{len(ids)} model id folders in {embeddings_dir}, choose one with --model: {listing}"


def list_embedding_csvs(embeddings_dir, regions=None):
    """Return the parseable embeddings CSVs as (path, region, hemi), sorted, kept by the region filter."""
    return [
        (csv_path, region, hemi)
        for csv_path, region, hemi in _iter_embedding_csvs(embeddings_dir)
        if region is not None and (not regions or region in regions)
    ]


def discover_umap_pairs(embeddings_dir, reference_data_dir, regions=None):
    csv_files = list(_iter_embedding_csvs(embeddings_dir))
    if not csv_files:
        logger.warning(f"No *_embeddings.csv files found in: {embeddings_dir}")
        return []
    logger.trace(f"Found {len(csv_files)} embedding CSV file(s)")

    pairs = []
    for csv_path, region, hemi in csv_files:
        if region is None:
            logger.warning(f"Unrecognized filename format: {osp.basename(csv_path)}")
            continue
        if regions and region not in regions:
            continue
        model_path, coords_path = compute_umap_reference_paths(reference_data_dir, region, hemi)
        if osp.exists(model_path) and osp.exists(coords_path):
            pairs.append((csv_path, model_path, coords_path, region, hemi))
        else:
            logger.trace(
                f"UMAP model not found for {region} {hemi} — skipping "
                f"(expected {osp.basename(model_path)} in reference_data_dir)"
            )
    return pairs


def generate_umap_snapshot(  # noqa: PLR0913 - snapshot API; keyword-only QC exclusion set and discovered pairs
    embeddings_dir,
    reference_data_dir,
    output_path,
    size=(800, 600),
    regions=None,
    *,
    exclude_ids=frozenset(),
    pairs=None,
    on_plot: Callable[[str], None] | None = None,
):
    """Generate UMAP scatter plots for embedding regions.

    Discovers embedding CSV files in ``embeddings_dir`` and generates a UMAP
    projection plot for every (region, hemisphere) pair that has both a CSV and
    pre-trained model artefacts in ``reference_data_dir``.

    Args:
        embeddings_dir: Path to pipeline embeddings directory.
        reference_data_dir: Path to pre-trained UMAP models and reference
            coordinate arrays.
        output_path: Base path for output images.  Each plot is saved as
            ``{basename}_{region}_{hemi}{ext}``.
        size: Tuple of (width, height) in pixels.
        regions: Optional list of region names to include.  ``None`` means
            generate plots for all available regions.
        exclude_ids: Subject IDs whose rows are dropped before projection
            (subjects excluded by the stage input QC).
        pairs: Pairs already returned by ``discover_umap_pairs``; ``None``
            discovers them here.
        on_plot: Called with each pair's plot path once its plot returns
            (saved or left out for want of a kept subject); not called for a
            pair whose plot raised.

    Returns:
        List of generated snapshot file paths.
    """
    matplotlib.use("Agg")

    snapshots = []

    pairs = discover_umap_pairs(embeddings_dir, reference_data_dir, regions=regions) if pairs is None else pairs
    if not pairs:
        logger.warning("No matching (embedding CSV, UMAP model) pairs found")
        return snapshots

    for pair in pairs:
        region, hemi = pair[3], pair[4]
        plot_path = compute_umap_snapshot_path(output_path, region, hemi)
        snap = _plot_umap_pair(pair, size, plot_path, exclude_ids)
        if snap:
            snapshots.append(snap)
        if on_plot is not None:
            on_plot(plot_path)

    return snapshots


def _plot_umap_pair(pair, size, snap, exclude_ids):
    """Project one CSV's kept rows onto its UMAP reference and save the plot; None when no row is kept."""
    csv_path, model_path, coords_path, region, hemi = pair
    model = joblib.load(model_path)
    ref_coords = np.load(coords_path)
    logger.trace(f"[{region} {hemi}] Loaded {ref_coords.shape[0]} reference points")

    df = pd.read_csv(csv_path, dtype={"ID": str})
    df = df[~df["ID"].isin(exclude_ids)]
    if df.empty:
        logger.trace(f"[{region} {hemi}] No kept subject to project, skipping")
        return None
    X_new = df.drop(columns=["ID"]).values.astype(np.float32)
    new_coords = model.transform(X_new)
    logger.trace(f"[{region} {hemi}] Projected {X_new.shape[0]} new subject(s)")

    fig, ax = plt.subplots(figsize=(size[0] / 100, size[1] / 100))
    ax.scatter(
        ref_coords[:, 0],
        ref_coords[:, 1],
        s=1,
        c="#4a90d9",
        alpha=0.08,
        label=f"UKB40 (n={ref_coords.shape[0]:,})",
        rasterized=True,
    )
    ax.scatter(
        new_coords[:, 0],
        new_coords[:, 1],
        s=80,
        c="#e74c3c",
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
        label=f"Your subject(s) (n={X_new.shape[0]})",
    )
    ax.set_title(f"{region} \u2014 {hemi}", fontsize=12)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    ax.set_xlabel("UMAP 1", fontsize=9)
    ax.set_ylabel("UMAP 2", fontsize=9)
    ax.tick_params(labelsize=8)
    plt.tight_layout()

    plt.savefig(snap, dpi=150)
    plt.close(fig)
    logger.output(f"Saved: {snap}")
    return snap
