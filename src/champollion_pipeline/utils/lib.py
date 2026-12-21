import argparse
from pathlib import Path

# Version used for derivatives folder naming (e.g., cortical_tiles-2026)
CORTICAL_TILES_VERSION = "2026"
DERIVATIVES_FOLDER = f"cortical_tiles-{CORTICAL_TILES_VERSION}"

# Morphologist labelling sessions searched for a labelled graph, in priority order.
LABELLING_SESSION_CANDIDATES: tuple[str, ...] = ("deepcnn_session_auto", "default_session_auto")

# Stage 1 opt-out of Morphologist sulcal recognition (on by default), and the one hint every unlabelled-graph
# message gives to get labelled graphs.
NO_SULCAL_RECOGNITION_OPTION = "--no-sulcal-recognition"
STAGE1_LABELS_HINT = f"run stage 1 without {NO_SULCAL_RECOGNITION_OPTION} (add --overwrite if the graphs exist)"


class ExplicitLabellingSession(argparse.Action):
    """Store --labelling_session and record that it was given on the command line."""

    def __call__(self, _parser, namespace, values, _option_string=None):
        namespace.labelling_session = values
        namespace.labelling_session_explicit = True


def labelling_session_candidates(args: argparse.Namespace) -> tuple[str, ...]:
    """Sessions to search: only the given --labelling_session, else LABELLING_SESSION_CANDIDATES."""
    if getattr(args, "labelling_session_explicit", False):
        return (args.labelling_session,)
    return LABELLING_SESSION_CANDIDATES


def find_dataset_folder(path: str, dataset_name: str) -> str:
    """Find the dataset_folder by locating dataset_name in the path.

    The dataset_folder is the parent directory of the last component equal to
    dataset_name among the components before the first 'derivatives'
    component (all components when the path has no 'derivatives').
    When dataset_name occurs only after a 'derivatives' component (the dataset
    sits below a derivatives folder), the last occurrence in the whole path is
    used. For example, '/data/TEST01/derivatives/cortical_tiles/crops/2mm' with
    'TEST01' returns '/data', '/data/UKB/runs/UKB/derivatives/x' with 'UKB'
    returns '/data/UKB/runs', and '/x/SENIOR/derivatives/subj/derivatives/y'
    with 'subj' returns '/x/SENIOR/derivatives'.

    Args:
        path: Absolute path containing the dataset name as a component
        dataset_name: Name of the dataset directory to search for

    Returns:
        Absolute path to the parent of the dataset directory

    Raises:
        ValueError: If dataset_name is not found in the path
    """
    all_parts = Path(path).parts
    parts = all_parts
    if "derivatives" in parts:
        parts = parts[: parts.index("derivatives")]
    for candidate in (parts, all_parts):
        for i in range(len(candidate) - 1, -1, -1):
            if candidate[i] == dataset_name:
                return str(Path(*candidate[:i]))
    raise ValueError(f"Dataset name '{dataset_name}' not found in path: {path}")
