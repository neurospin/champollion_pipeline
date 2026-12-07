"""
Guard for the split of src/champollion_pipeline/generate_labelling_qc.py (TASK-SCANKEY-BDRABCZUK-AC9CE6984FFB,
refactor, behaviour-preserving): the scan-row and graph-discovery functions move to
champollion_pipeline.generate_labelling_qc_rows; the GenerateLabellingQC class and main stay.

The reference is src/champollion_pipeline/generate_labelling_qc.py at commit 13a7b4b (514 lines). Its module-level
names are frozen in REFERENCE_NAMES below; the differential tests load that version with git show as a separate module
and compare each moved function against it on generated arguments (Morphologist trees in a temporary directory). They
pass on the reference itself; the line-count test fails at the reference.

Requirements (area LQCSPLIT, recorded by requirement:red for this Task):
- generate_labelling_qc.py at most 300 lines (budget generate_labelling_qc_source_lines);
- the 14 moved functions defined in champollion_pipeline.generate_labelling_qc_rows;
- each 13a7b4b module-level name importable from generate_labelling_qc or generate_labelling_qc_rows;
- each moved function returns the 13a7b4b value for equal arguments;
- each moved function raises the 13a7b4b exception type for equal arguments;
- save_qc_tsv writes the 13a7b4b bytes for equal arguments.
"""

import os
import string
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import champollion_pipeline.generate_labelling_qc as current
import champollion_pipeline.generate_labelling_qc_rows as rows
from tests.refactor_guard_helpers import load_reference_module, measure_source_lines

SOURCE_PATH = "src/champollion_pipeline/generate_labelling_qc.py"
REFERENCE_COMMIT = "13a7b4b6ff4640fd7e312c94488466d750c36052"
ROWS_MODULE = "champollion_pipeline.generate_labelling_qc_rows"
MAX_SOURCE_LINES = 300
MEASURE = "generate_labelling_qc_source_lines"
FS_SETTINGS = settings(max_examples=30, deadline=None)

# Functions of generate_labelling_qc.py at commit 13a7b4b that move to generate_labelling_qc_rows, in file order.
MOVED_FUNCTIONS = (
    "fetch_subject_names",
    "discover_graph_folder",
    "find_graph_dir",
    "make_graph_filename",
    "compute_reason",
    "find_session",
    "fetch_subject_row",
    "make_scan_path_filter",
    "compute_selected_plan",
    "check_loose_graphs",
    "find_kept_session",
    "fetch_scan_row",
    "_compute_pool_row",
    "save_qc_tsv",
)
# Module-level names of generate_labelling_qc.py at commit 13a7b4b, in file order.
REFERENCE_NAMES = (
    "logger",
    "LABELLING_SESSION_DEFAULT",
    "SIDES",
    "QC_COLUMNS",
    "GRAPH_WILDCARD",
    "REASON_AMBIGUOUS_BIDS_PATH",
    "REASON_NO_SESSION_DIR",
    "REASON_EMPTY_SESSION_DIR",
    "REASON_MISSING_BOTH",
    "REASON_MISSING_L",
    "REASON_MISSING_R",
    "REASON_OK",
    "GRAPH_DIR_AMBIGUOUS",
    *MOVED_FUNCTIONS,
    "GenerateLabellingQC",
    "main",
)

SUBJECTS = ("sub-01", "sub-02", "IXI001")
ACQUISITIONS = ("default_acquisition", "ses-1_run-1", "ses-2")
LOOSE = ""  # acquisition value of a graph written directly in the subject folder
SESSIONS = ("deepcnn_session_auto", "default_session_auto", "sul-0_auto")
FOLDS = "default_analysis/folds/3.1"
PATHS_TO_GRAPH = (None, f"t1mri/ses-2/{FOLDS}", f"t1mri/*/{FOLDS}")
LABELS = ("deepcnn", "default", "sul-0")
_MISSING = object()

ids = st.text(alphabet=string.ascii_letters + string.digits + "._-", min_size=1, max_size=8)
texts = st.text(alphabet=string.ascii_letters + string.digits + "/_-*.", max_size=16)
graphs = st.lists(
    st.tuples(
        st.sampled_from(SUBJECTS),
        st.sampled_from((*ACQUISITIONS, LOOSE)),
        st.sampled_from((*SESSIONS, None)),
        st.sampled_from(("L", "R")),
    ),
    max_size=8,
    unique=True,
)
empty_sessions = st.lists(
    st.tuples(st.sampled_from(SUBJECTS), st.sampled_from(ACQUISITIONS), st.sampled_from(SESSIONS)),
    max_size=2,
    unique=True,
)
session_tuples = st.lists(st.sampled_from(SESSIONS), min_size=1, max_size=3, unique=True).map(tuple)
qc_rows = st.lists(
    st.fixed_dictionaries(
        {
            "participant_id": ids,
            "qc": st.sampled_from(("0", "1")),
            "labelled_L": st.sampled_from(("True", "False")),
            "labelled_R": st.sampled_from(("True", "False")),
            "reason": st.sampled_from(("", "missing_L", "no_session_dir")),
        }
    ),
    max_size=4,
)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """generate_labelling_qc.py at REFERENCE_COMMIT, read with git show and loaded as a separate module."""
    directory = tmp_path_factory.mktemp("reference")
    return load_reference_module(directory, REFERENCE_COMMIT, SOURCE_PATH, "generate_labelling_qc_reference")


def _moved(name):
    """The function ``name`` of generate_labelling_qc_rows; an assertion failure when the module lacks it."""
    function = getattr(rows, name, None)
    assert function is not None, f"{name} is not defined in {ROWS_MODULE}"
    return function


def _outcome(function, *args, **kwargs):
    """('value', returned value) or ('raises', exception type name); the module's ambiguity sentinel by its name."""
    try:
        value = function(*args, **kwargs)
    except Exception as error:
        return ("raises", type(error).__name__)
    if value is function.__globals__.get("GRAPH_DIR_AMBIGUOUS", _MISSING):
        return ("value", "GRAPH_DIR_AMBIGUOUS")
    return ("value", value)


def _assert_same(reference_module, name, *args, **kwargs):
    expected = _outcome(getattr(reference_module, name), *args, **kwargs)
    assert _outcome(_moved(name), *args, **kwargs) == expected


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def _build_tree(root: Path, graph_specs, empty_specs) -> list[str]:
    """Write the generated graphs (each .arg with its .data folder) and empty session folders; return the folds dirs."""
    folds_dirs = set()
    for subject, acquisition, session, side in graph_specs:
        if acquisition == LOOSE:
            _touch(root / subject / f"{side}{subject}.arg")
            continue
        folds = root / subject / "t1mri" / acquisition / FOLDS
        folds_dirs.add(str(folds))
        graph = (
            folds / f"{side}{subject}.arg" if session is None else folds / session / f"{side}{subject}_{session}.arg"
        )
        _touch(graph)
        graph.with_suffix(".data").mkdir(exist_ok=True)
    for subject, acquisition, session in empty_specs:
        folds = root / subject / "t1mri" / acquisition / FOLDS
        folds_dirs.add(str(folds))
        (folds / session).mkdir(parents=True, exist_ok=True)
    return sorted(folds_dirs)


def _subjects_of(graph_specs, empty_specs) -> list[str]:
    return sorted({spec[0] for spec in graph_specs} | {spec[0] for spec in empty_specs})


# ---------------------------------------------------------------------------
# Size and location
# ---------------------------------------------------------------------------


def test_generate_labelling_qc_source_at_most_300_lines():
    """generate_labelling_qc.py has at most 300 lines; the count goes to $ALM_MEASURES."""
    lines = measure_source_lines(SOURCE_PATH, MEASURE)
    assert lines <= MAX_SOURCE_LINES, f"{SOURCE_PATH} has {lines} lines, over {MAX_SOURCE_LINES}"


def test_moved_functions_defined_in_rows_module():
    """Each moved function is defined in generate_labelling_qc_rows (its __module__), not only imported there."""
    misplaced = {
        name: getattr(getattr(rows, name, None), "__module__", None)
        for name in MOVED_FUNCTIONS
        if getattr(getattr(rows, name, None), "__module__", None) != ROWS_MODULE
    }
    assert len(set(MOVED_FUNCTIONS)) == 14
    assert misplaced == {}, f"functions not defined in {ROWS_MODULE}: {misplaced}"


def test_reference_module_names_importable():
    """Each 13a7b4b module-level name resolves on generate_labelling_qc or generate_labelling_qc_rows."""
    missing = [name for name in REFERENCE_NAMES if not (hasattr(current, name) or hasattr(rows, name))]
    assert len(set(REFERENCE_NAMES)) == 29
    assert missing == [], f"names importable from neither module: {missing}"


# ---------------------------------------------------------------------------
# Differential tests: pure functions
# ---------------------------------------------------------------------------


@given(
    has_session_dir=st.booleans(),
    is_session_empty=st.booleans(),
    labelled=st.dictionaries(st.sampled_from(("L", "R")), st.booleans(), max_size=2),
)
def test_compute_reason_matches_reference(reference, has_session_dir, is_session_empty, labelled):
    _assert_same(reference, "compute_reason", has_session_dir, is_session_empty, labelled)


@given(side=st.sampled_from(("L", "R")), subject=ids, session=ids)
def test_make_graph_filename_matches_reference(reference, side, subject, session):
    _assert_same(reference, "make_graph_filename", side, subject, session)


@given(volume_id=ids, folder=st.sampled_from(SUBJECTS), bids=st.booleans(), paths=st.lists(texts, max_size=4))
def test_make_scan_path_filter_matches_reference(reference, volume_id, folder, bids, paths):
    expected = reference.make_scan_path_filter(volume_id, folder, bids)
    actual = _moved("make_scan_path_filter")(volume_id, folder, bids)
    for path in paths:
        assert _outcome(actual, path) == _outcome(expected, path)


@given(
    pools=st.dictionaries(
        st.sampled_from(("L", "R")),
        st.lists(
            st.builds(
                lambda folder, name: f"/data/{folder}/{name}.arg",
                st.sampled_from((*SESSIONS, "3.1", "manual")),
                ids,
            ),
            max_size=3,
        ),
        max_size=2,
    )
)
def test_find_kept_session_matches_reference(reference, pools):
    _assert_same(reference, "find_kept_session", pools)


@FS_SETTINGS
@given(qc=qc_rows)
def test_save_qc_tsv_matches_reference(reference, qc):
    with tempfile.TemporaryDirectory() as out_dir:
        expected_path = os.path.join(out_dir, "reference", "qc.tsv")
        actual_path = os.path.join(out_dir, "moved", "qc.tsv")
        reference.save_qc_tsv(qc, expected_path)
        _moved("save_qc_tsv")(qc, actual_path)
        assert Path(actual_path).read_bytes() == Path(expected_path).read_bytes()


# ---------------------------------------------------------------------------
# Differential tests: functions reading a generated Morphologist tree
# ---------------------------------------------------------------------------


@FS_SETTINGS
@given(graph_specs=graphs, empty_specs=empty_sessions)
def test_fetch_subject_names_matches_reference(reference, graph_specs, empty_specs):
    with tempfile.TemporaryDirectory() as root:
        _build_tree(Path(root), graph_specs, empty_specs)
        _assert_same(reference, "fetch_subject_names", root)


@FS_SETTINGS
@given(graph_specs=graphs, empty_specs=empty_sessions, bids=st.booleans())
def test_discover_graph_folder_matches_reference(reference, graph_specs, empty_specs, bids):
    with tempfile.TemporaryDirectory() as root:
        _build_tree(Path(root), graph_specs, empty_specs)
        for subject in _subjects_of(graph_specs, empty_specs):
            subject_dir = os.path.join(root, subject)
            _assert_same(reference, "discover_graph_folder", subject_dir)
            for acquisition in ACQUISITIONS:
                path_filter = reference.make_scan_path_filter(f"{subject}_{acquisition}", subject, bids)
                _assert_same(reference, "discover_graph_folder", subject_dir, path_filter=path_filter)


@FS_SETTINGS
@given(graph_specs=graphs, empty_specs=empty_sessions, is_bids=st.booleans())
def test_find_graph_dir_matches_reference(reference, graph_specs, empty_specs, is_bids):
    with tempfile.TemporaryDirectory() as root:
        _build_tree(Path(root), graph_specs, empty_specs)
        for subject in _subjects_of(graph_specs, empty_specs):
            for path_to_graph in PATHS_TO_GRAPH:
                _assert_same(reference, "find_graph_dir", os.path.join(root, subject), path_to_graph, is_bids)


@FS_SETTINGS
@given(graph_specs=graphs, empty_specs=empty_sessions, sessions=session_tuples)
def test_find_session_matches_reference(reference, graph_specs, empty_specs, sessions):
    with tempfile.TemporaryDirectory() as root:
        for folds_dir in _build_tree(Path(root), graph_specs, empty_specs):
            _assert_same(reference, "find_session", folds_dir, sessions)


@FS_SETTINGS
@given(graph_specs=graphs, empty_specs=empty_sessions, sessions=session_tuples, is_bids=st.booleans())
def test_fetch_subject_row_matches_reference(reference, graph_specs, empty_specs, sessions, is_bids):
    with tempfile.TemporaryDirectory() as root:
        _build_tree(Path(root), graph_specs, empty_specs)
        for subject in _subjects_of(graph_specs, empty_specs):
            for path_to_graph in PATHS_TO_GRAPH:
                _assert_same(reference, "fetch_subject_row", root, subject, path_to_graph, sessions, is_bids)


@FS_SETTINGS
@given(graph_specs=graphs, empty_specs=empty_sessions)
def test_check_loose_graphs_matches_reference(reference, graph_specs, empty_specs):
    with tempfile.TemporaryDirectory() as root:
        _build_tree(Path(root), graph_specs, empty_specs)
        _assert_same(reference, "check_loose_graphs", root, _subjects_of(graph_specs, empty_specs))


@FS_SETTINGS
@given(
    graph_specs=graphs,
    empty_specs=empty_sessions,
    labels=st.none() | st.lists(st.sampled_from(LABELS), max_size=2, unique=True),
    bids=st.booleans(),
    session=st.sampled_from(("", "ses-1", "ses-2")),
)
def test_compute_selected_plan_matches_reference(reference, graph_specs, empty_specs, labels, bids, session):  # noqa: PLR0913 - one argument per generated value
    with tempfile.TemporaryDirectory() as root:
        _build_tree(Path(root), graph_specs, empty_specs)
        _assert_same(reference, "compute_selected_plan", root, labels, bids=bids, session=session)


def _reference_plan(reference, root, bids):
    """The reference graph plan of root, or None when the reference raises on it."""
    try:
        return reference.compute_selected_plan(root, None, bids=bids)
    except ValueError:
        return None


@FS_SETTINGS
@given(
    graph_specs=graphs,
    empty_specs=empty_sessions,
    explicit=st.sampled_from((None, *SESSIONS)),
    bids=st.booleans(),
)
def test_fetch_scan_row_matches_reference(reference, graph_specs, empty_specs, explicit, bids):
    with tempfile.TemporaryDirectory() as root:
        _build_tree(Path(root), graph_specs, empty_specs)
        plan = _reference_plan(reference, root, bids)
        for key in sorted(plan.pools) if plan else ():
            subject, pools = plan.subjects[key], plan.pools[key]
            _assert_same(reference, "fetch_scan_row", root, subject, key, pools, explicit=explicit, bids=bids)


@FS_SETTINGS
@given(graph_specs=graphs, empty_specs=empty_sessions, bids=st.booleans())
def test_compute_pool_row_matches_reference(reference, graph_specs, empty_specs, bids):
    with tempfile.TemporaryDirectory() as root:
        _build_tree(Path(root), graph_specs, empty_specs)
        plan = _reference_plan(reference, root, bids)
        for key in sorted(plan.pools) if plan else ():
            _assert_same(reference, "_compute_pool_row", key, plan.pools[key])
