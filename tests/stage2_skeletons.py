"""Stand-ins for the volumes aims.read returns on a stage 2 skeleton (soma.aims is a MagicMock in the tests).

Also the fixture that lets a test file run the real skeleton check, and the per-scan skeletons a BIDS-mode run needs
once each scan row reads its own skeleton (REQ-ARGDISC-BDRABCZUK-870C19796608).
"""

from pathlib import Path

import numpy as np
import pytest

SIDES = "LR"
SKELETON_FILE = "{side}skeleton_{subject}.nii.gz"  # the name Morphologist gives it, e.g. Lskeleton_sub-002.nii.gz
SKELETON_VOXEL = 30  # a simple surface voxel
SCAN_SKELETON_FILE = "{stem}_stub_hemi-{side}_skeleton.nii.gz"  # a morphologist-cli skeleton name beside a graph


def lay_scan_skeletons(subject_dir: Path) -> None:
    """Lay, beside each .arg graph below ``subject_dir``, a morphologist-cli skeleton per hemisphere.

    Each skeleton path holds the folders and the name stem of its graph, so it gives the scan_key of that graph.
    """
    for graph in sorted(subject_dir.rglob("*.arg")):
        for side in SIDES:
            (graph.parent / SCAN_SKELETON_FILE.format(stem=graph.stem, side=side)).touch()


class SkeletonVolume(np.ndarray):
    """A volume read by aims.read: reachable through numpy and through its ``np`` attribute."""

    @property
    def np(self) -> np.ndarray:  # noqa: V106 - the attribute of an aims.Volume, read by the code under test
        return np.asarray(self)


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage2_skeletons():
    """Run the real skeleton check: a test file importing this overrides the conftest stub and lays its skeletons."""


def skeleton_volume(voxel: int = SKELETON_VOXEL) -> SkeletonVolume:
    """A small volume holding ``voxel`` in each position."""
    return np.full((2, 2, 2, 1), voxel, dtype=np.int16).view(SkeletonVolume)
