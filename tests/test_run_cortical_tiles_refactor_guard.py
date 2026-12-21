"""
Guard for the split of src/champollion_pipeline/run_cortical_tiles.py into modules (TASK-CODE-BDRABCZUK-8B3DA5AC4B20,
refactor, behaviour-preserving; user decision 2026-11-24: the new modules hold the code, run_cortical_tiles.py
delegated and re-exported for one release; TASK-CODE-BDRABCZUK-8636CD45A953 removed the re-exports).

The reference is src/champollion_pipeline/run_cortical_tiles.py at commit 3039b13 (byte-identical at WIP 52d7e16).
Its module-level names are frozen in REFERENCE_NAMES below; the differential tests load that version with git show
and compare the moved helpers against it on generated arguments. Both pass on the reference itself.

TASK-HULLDROP-BDRABCZUK-D7C19452BBC0 removed utils/skeleton_qc.py, which the reference imports. USER DECISION
2026-12-21 13:00: while a reference source loads, sys.modules holds skeleton_qc.py of the same reference commit
(removed_module_stub below, also used by tests/test_pipeline_stages_split.py); every comparison stays as it was.

Requirements:
REQ-RCTSPLIT-BDRABCZUK-620928E02B39 (run_cortical_tiles.py at most 750 lines; budget run_cortical_tiles_source_lines),
REQ-RCTSPLIT-BDRABCZUK-113F898C51D3 (each 3039b13 module-level name importable from its defining module),
REQ-RCTSPLIT-BDRABCZUK-C2EAC9EA65F3 (each listed helper returns the 3039b13 value for equal arguments).
"""

import os
import string
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import champollion_pipeline.run_cortical_tiles as current
import champollion_pipeline.run_cortical_tiles_inputs as inputs
import champollion_pipeline.run_cortical_tiles_whole_brain as whole_brain
from tests.refactor_guard_helpers import load_reference_module, measure_source_lines

SOURCE_PATH = "src/champollion_pipeline/run_cortical_tiles.py"
REFERENCE_COMMIT = "3039b13e36a62ccb0feaa1f2847372f831e6efa7"
MAX_SOURCE_LINES = 750
MEASURE = "run_cortical_tiles_source_lines"
EXCLUSION_REASONS = ("no_graph_folder", "several_graph_folders", "no_labelled_graph")
FS_SETTINGS = settings(max_examples=40, deadline=None)
REMOVED_MODULE = "champollion_pipeline.utils.skeleton_qc"
REMOVED_MODULE_PATH = "src/champollion_pipeline/utils/skeleton_qc.py"


@contextmanager
def removed_module_stub(directory: Path, commit: str) -> Iterator[None]:
    """sys.modules holds skeleton_qc.py of ``commit`` under its old name inside the block, the prior entry after."""
    prior = sys.modules.get(REMOVED_MODULE)
    sys.modules[REMOVED_MODULE] = load_reference_module(directory, commit, REMOVED_MODULE_PATH, "skeleton_qc_reference")
    try:
        yield
    finally:
        if prior is None:
            del sys.modules[REMOVED_MODULE]
        else:
            sys.modules[REMOVED_MODULE] = prior


# Functions, classes and constants defined at module level in run_cortical_tiles.py at commit 3039b13, in file order.
# Names run_cortical_tiles.py still defines, then the names that moved to run_cortical_tiles_inputs and
# run_cortical_tiles_whole_brain (run_cortical_tiles no longer re-exports them).
OWN_NAMES = (
    "logger",
    "LABELLING_SESSION_DEFAULT",
    "TRANSFORM_QC_FILENAME",
    "INPUT_QC_FILENAME",
    "OUTPUT_QC_FILENAME",
    "SkipLists",
    "_ExplicitLabellingSession",
    "ROOT_FORBIDDEN_SUBSTRINGS",
    "RunCorticalTiles",
    "main",
)
INPUTS_NAMES = (
    "GRAPH_WILDCARD",
    "GRAPH_SIDES",
    "SK_QC_TSV_MARK",
    "REASON_MISSING_GRAPH_STEM",
    "REASON_NOT_IN_SK_QC",
    "REASON_EXCLUDED_BY_SK_QC",
    "REASON_NO_SUBJECT_FOLDER",
    "REASON_INVALID_SK_QC",
    "CROP_STATUS_PARTIAL",
    "resolve_graph_paths",
    "resolve_bids_graph_paths",
    "list_input_subjects",
    "fetch_sk_qc_ids",
    "has_hemisphere_graph",
    "compute_sk_qc_reason",
    "compute_end_status",
    "fetch_input_qc_rows",
    "find_dotted_ids",
)
WHOLE_BRAIN_NAMES = (
    "WHOLE_BRAIN_SRC_FILENAME",
    "WHOLE_BRAIN_OUT_FILENAME",
    "EXCLUDED_NO_GRAPH_FOLDER",
    "EXCLUDED_SEVERAL_GRAPH_FOLDERS",
    "EXCLUDED_NO_LABELLED_GRAPH",
    "EXCLUSION_REASONS",
    "LABELLING_QC_FILENAME",
    "LABELLING_QC_EXTRA_COLUMNS",
    "list_side_volumes",
    "call_whole_brain_step",
    "labelled_session_dir",
    "resolve_labelling_session",
    "fetch_labelling_qc_row",
    "exclusion_warning",
)
REFERENCE_NAMES = OWN_NAMES + INPUTS_NAMES + WHOLE_BRAIN_NAMES

ids = st.text(alphabet=string.ascii_letters + string.digits + "._-", min_size=1, max_size=8).filter(
    lambda name: name not in (".", "..")
)
texts = st.text(alphabet=string.ascii_letters + string.digits + "/_-*.", max_size=12)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """run_cortical_tiles.py at REFERENCE_COMMIT, read with git show and loaded as a separate module."""
    directory = tmp_path_factory.mktemp("reference")
    with removed_module_stub(directory, REFERENCE_COMMIT):
        return load_reference_module(directory, REFERENCE_COMMIT, SOURCE_PATH, "run_cortical_tiles_reference")


def _make_folders(root: str, names: list[str]) -> None:
    for name in names:
        os.makedirs(os.path.join(root, name), exist_ok=True)


def test_run_cortical_tiles_source_at_most_750_lines():
    """run_cortical_tiles.py has at most 750 lines; the count goes to $ALM_MEASURES."""
    lines = measure_source_lines(SOURCE_PATH, MEASURE)
    assert lines <= MAX_SOURCE_LINES, f"{SOURCE_PATH} has {lines} lines, over {MAX_SOURCE_LINES}"


def test_reference_module_names_importable():
    """Each 3039b13 module-level name resolves on the module that defines it now."""
    homes = ((current, OWN_NAMES), (inputs, INPUTS_NAMES), (whole_brain, WHOLE_BRAIN_NAMES))
    missing = [f"{module.__name__}.{name}" for module, group in homes for name in group if not hasattr(module, name)]
    assert len(set(REFERENCE_NAMES)) == 42
    assert missing == [], f"names not importable from the module that defines them: {missing}"


@given(subject=ids, sk_qc=st.none() | st.dictionaries(ids, st.integers(0, 1), max_size=4), is_refused=st.booleans())
def test_compute_sk_qc_reason_matches_reference(reference, subject, sk_qc, is_refused):
    expected = reference.compute_sk_qc_reason(subject, sk_qc, is_refused)
    assert inputs.compute_sk_qc_reason(subject, sk_qc, is_refused) == expected


@given(status=st.integers(-3, 10), crop_qc_abs=texts)
def test_compute_end_status_matches_reference(reference, status, crop_qc_abs):
    assert inputs.compute_end_status(status, crop_qc_abs) == reference.compute_end_status(status, crop_qc_abs)


@given(
    excluded=st.dictionaries(st.sampled_from(EXCLUSION_REASONS), st.lists(ids, max_size=3), max_size=3),
    path_to_graph=texts,
    candidates=st.tuples(ids, ids),
)
def test_exclusion_warning_matches_reference(reference, excluded, path_to_graph, candidates):
    expected = reference.exclusion_warning(excluded, path_to_graph, candidates).replace(
        "--path_to_graph", "--path-to-graph"
    )
    assert whole_brain.exclusion_warning(excluded, path_to_graph, candidates) == expected


@given(morpho_dir=texts, path_to_graph=texts, subject=ids, session=ids, bids=st.booleans())
def test_labelled_session_dir_matches_reference(reference, morpho_dir, path_to_graph, subject, session, bids):  # noqa: PLR0913 - one argument per generated value
    args = (morpho_dir, path_to_graph, subject, session, bids)
    assert whole_brain.labelled_session_dir(*args) == reference.labelled_session_dir(*args)


@FS_SETTINGS
@given(
    side=st.sampled_from(["F", "L", "R"]),
    filename=st.sampled_from(["resampled_skeleton", "skeleton", "x"]),
    suffixes=st.lists(ids, max_size=4, unique=True),
    others=st.lists(ids, max_size=3, unique=True),
)
def test_list_side_volumes_matches_reference(reference, side, filename, suffixes, others):
    with tempfile.TemporaryDirectory() as volumes_dir:
        side_dir = os.path.join(volumes_dir, side)
        os.makedirs(side_dir)
        for name in [f"{side}{filename}{suffix}.nii.gz" for suffix in suffixes] + others:
            Path(side_dir, name).touch()
        expected = reference.list_side_volumes(volumes_dir, filename, side)
        assert whole_brain.list_side_volumes(volumes_dir, filename, side) == expected


@FS_SETTINGS
@given(names=st.lists(ids, max_size=6, unique=True))
def test_find_dotted_ids_matches_reference(reference, names):
    with tempfile.TemporaryDirectory() as input_dir:
        _make_folders(input_dir, names)
        assert inputs.find_dotted_ids(input_dir) == reference.find_dotted_ids(input_dir)
