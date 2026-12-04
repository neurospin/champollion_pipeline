"""Names-only classic Morphologist scans held in acquisition folders other than default_acquisition.

Shared by the stage 2 pre-check and input-QC tests of TASK-ARGDISC-BDRABCZUK-9B90729D19E2 (SENIOR-like acquisition
folders such as 3TV0 .. 3TV10). Empty files only, made-up subject ids.
"""

from pathlib import Path

SUBJECTS = ("aa01", "aa02")
NAMED_ACQUISITIONS = ("3TV0", "3TV1")
SIDES = "LR"
ANALYSIS = "default_analysis"
SEGMENTATION = f"{ANALYSIS}/segmentation"
DEFAULT_GRAPH_FOLDER = f"{ANALYSIS}/folds/3.3/base"
DISCOVERY_GRAPH_FOLDER = f"{ANALYSIS}/folds/3.1"


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def _add_scan(  # noqa: PLR0913 - one keyword per part of the scan laid
    root: Path,
    subject: str,
    acquisition: str,
    *,
    skeletons: str = SIDES,
    graphs: str = SIDES,
    graph_folder: str = DISCOVERY_GRAPH_FOLDER,
    skeleton_folder: str = SEGMENTATION,
) -> None:
    """Lay the classic scan <subject>/t1mri/<acquisition>: a graph per side of ``graphs``, a skeleton per side of
    ``skeletons``, as empty files named the way Morphologist names them."""
    scan = root / subject / "t1mri" / acquisition
    _touch(scan / f"{subject}.nii.gz")
    for side in graphs:
        _touch(scan / graph_folder / f"{side}{subject}.arg")
    for side in skeletons:
        _touch(scan / skeleton_folder / f"{side}skeleton_{subject}.nii.gz")
