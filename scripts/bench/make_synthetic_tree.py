#!/usr/bin/env python3
"""Build a synthetic Morphologist-layout tree of N subjects, every file empty, for the scaling benchmark.

Layout, per subject (the classic BrainVISA layout the scan and ``--plan`` read)::

    <root>/<subject>/t1mri/default_acquisition/<subject>.nii.gz
    <root>/<subject>/t1mri/default_acquisition/default_analysis/nobias_<subject>.nii.gz
    <root>/<subject>/t1mri/default_acquisition/default_analysis/folds/3.1/{L,R}<subject>.arg (+ .data folder)
    <root>/<subject>/t1mri/default_acquisition/default_analysis/folds/3.1/default_session_auto/
        {L,R}<subject>_default_session_auto.arg (+ .data folder)
    <root>/<subject>/t1mri/default_acquisition/default_analysis/segmentation/{brain,skull_stripped,
        Lskeleton,Rskeleton,voronoi}_<subject>.nii.gz

Subject names are ``sub-<index>`` zero-padded to the width of N, created in sorted order: the same N always gives
the same tree. No real subject id and no data: only names. The target folder must be absent or empty.

Usage:
    make_synthetic_tree.py N [--root DIR]

The default root is below /neurospin/dico/bdrabczuk; --root overrides it (tests, other hosts).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_ROOT = "/neurospin/dico/bdrabczuk/scaling_benchmark/synthetic_tree"
ACQUISITION = "default_acquisition"
SESSION = "default_session_auto"
HEMISPHERES = ("L", "R")
SEGMENTATION_VOLUMES = ("brain", "skull_stripped", "Lskeleton", "Rskeleton", "voronoi")


def subject_names(count: int) -> list[str]:
    """The ``count`` subject names, ``sub-<index>`` zero-padded to the width of ``count``, ascending."""
    width = len(str(count))
    return [f"sub-{index:0{width}d}" for index in range(1, count + 1)]


def subject_names_of_files(subject: str) -> list[str]:
    """Relative names of the files and graph folders of one subject, in sorted order."""
    acquisition = Path(subject, "t1mri", ACQUISITION)
    analysis = acquisition / "default_analysis"
    folds = analysis / "folds" / "3.1"
    paths = [acquisition / f"{subject}.nii.gz", analysis / f"nobias_{subject}.nii.gz"]
    for hemi in HEMISPHERES:
        paths += [folds / f"{hemi}{subject}.arg", folds / SESSION / f"{hemi}{subject}_{SESSION}.arg"]
    paths += [analysis / "segmentation" / f"{volume}_{subject}.nii.gz" for volume in SEGMENTATION_VOLUMES]
    return sorted(path.as_posix() for path in paths)


def build_tree(root: Path, count: int) -> int:
    """Create ``count`` subjects below ``root``; return the number of files created (graph folders not counted).

    Raises:
        ValueError: ``count`` is below 1, or ``root`` exists and is not an empty folder.
    """
    if count < 1:
        raise ValueError(f"N must be at least 1, got {count}")
    if root.exists() and (not root.is_dir() or any(sorted(root.iterdir()))):
        raise ValueError(f"{root} exists and is not an empty folder: refusing to write into it")
    root.mkdir(parents=True, exist_ok=True)
    created = 0
    for subject in subject_names(count):
        for name in subject_names_of_files(subject):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            created += 1
            if path.suffix == ".arg":
                path.with_suffix(".data").mkdir(exist_ok=True)
    return created


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("count", type=int, metavar="N", help="number of subjects to create")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="target folder, absent or empty (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        created = build_tree(Path(args.root), args.count)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{args.count} subjects, {created} files below {args.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
