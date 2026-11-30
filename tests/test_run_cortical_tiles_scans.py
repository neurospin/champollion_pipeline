"""Stage 2 hands cortical_tiles each scan as its own graphs-map entry (TASK-ARGDISC-BDRABCZUK-A0035E016385).

In BIDS mode every sub/ses/run/ana folder of a Morphologist output is its own scan (REQ-ARGDISC-BDRABCZUK-52734479E227),
so without --path_to_graph run_cortical_tiles writes one --graphs file entry per scan, keyed by the pipeline scan_key,
which is the key cortical_tiles gives the crops of that graph (skip_list.session_key, dev 1d84766). --session, --run and
--analysis narrow the graphs of the subject folders holding no t1mri folder, as the BIDS pre-check does.

- REQ-ARGDISC-BDRABCZUK-4E2278E0C86C: an entry is keyed by the scan_key of its graph's subject and absolute path.
- REQ-ARGDISC-BDRABCZUK-CFAB84A55577: one entry per distinct scan_key of the graphs select_graphs returns.
- REQ-ARGDISC-BDRABCZUK-6C97332ECF9C: at most one graph per hemisphere in an entry.
- REQ-ARGDISC-BDRABCZUK-6A188F8B63EA: --session leaves out the graphs of other ses- folders.
- REQ-ARGDISC-BDRABCZUK-CCA799FB1DEA: --run leaves out the graphs of other run- folders.
- REQ-ARGDISC-BDRABCZUK-BFAFCBD20566: --analysis leaves out the graphs of other ana- folders.

Trees are names only; the crop subprocess is mocked, so no data is read.
"""

from pathlib import Path

import pytest
from cortical_tiles.brainvisa.utils.skip_list import session_key

from champollion_pipeline.file_indexer.scan_id import scan_key
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.test_run_cortical_tiles_graph_discovery import _output, _parsed, _run

pytestmark = pytest.mark.unit  # noqa: V107

SIDES = ("L", "R")
BIDS_OPTION = "--bids"
LABELLED_SET = "sul-0_auto"
CLASSIC_SET = "default_session_auto"
Scan = tuple[str, str, str]  # ses, run and ana folder names of one morphologist-bids scan


def _add_scan(subjects: Path, subject: str, scan: Scan, labelled: bool = False) -> None:
    """One morphologist-bids scan of ``subject``: an unlabelled graph per hemisphere, plus a labelled one when asked."""
    session, run, analysis = scan
    folds = subjects / subject / session / run / analysis / "folds" / "3.1"
    prefix = f"{subject}_{session}_{run}"
    for side in SIDES:
        graphs = [folds / f"{prefix}_hemi-{side}.arg"]
        if labelled:
            graphs.append(folds / LABELLED_SET / f"{prefix}_sul-0_hemi-{side}_auto.arg")
        for graph in graphs:
            graph.parent.mkdir(parents=True, exist_ok=True)
            graph.touch()
            graph.with_suffix(".data").mkdir(exist_ok=True)


def _add_classic_scan(subjects: Path, subject: str, acquisition: str) -> None:
    """One classic t1mri scan of ``subject``: a default_session_auto graph per hemisphere."""
    folds = subjects / subject / "t1mri" / acquisition / "default_analysis" / "folds" / "3.1" / CLASSIC_SET
    folds.mkdir(parents=True)
    for side in SIDES:
        graph = folds / f"{side}{subject}_{CLASSIC_SET}.arg"
        graph.touch()
        graph.with_suffix(".data").mkdir()


def _graphs_below(subjects: Path, subject: str, *parts: str) -> list[Path]:
    """The absolute .arg files below ``subjects/subject/parts``, sorted."""
    return sorted(path.resolve() for path in (subjects / subject).joinpath(*parts).rglob("*.arg"))


def _key(subjects: Path, subject: str, *parts: str) -> str:
    """The pipeline scan_key of the graphs below ``subjects/subject/parts`` (one scan folder)."""
    keys = {scan_key(subject, str(graph), True) for graph in _graphs_below(subjects, subject, *parts)}
    assert len(keys) == 1, keys
    return keys.pop()


def _bids_map(subjects: Path, tmp_path: Path, *extra_args: str) -> dict:
    """The --graphs map of a BIDS-mode run of stage 2 on ``subjects``, without --path_to_graph."""
    return _run(_parsed(subjects, _output(tmp_path), BIDS_OPTION, *extra_args)).single_map()


SCAN_PAIRS = pytest.mark.parametrize(
    ("first", "second"),
    [
        (("ses-1", "run-0", "ana-0"), ("ses-2", "run-0", "ana-0")),
        (("ses-1", "run-0", "ana-0"), ("ses-1", "run-1", "ana-0")),
        (("ses-1", "run-0", "ana-0"), ("ses-1", "run-0", "ana-1")),
    ],
    ids=["session", "run", "analysis"],
)


def test_bids_graphs_map_keys_are_scan_keys(tmp_path: Path) -> None:
    """Each entry is keyed by scan_key(subject folder name, absolute graph path, bids) of the graphs it lists."""
    subjects = tmp_path / "subjects"
    _add_scan(subjects, "sub-01", ("ses-1", "run-0", "ana-0"))
    _add_scan(subjects, "sub-01", ("ses-2", "run-1", "ana-1"))
    graphs = _bids_map(subjects, tmp_path)
    assert graphs, graphs
    for key, sides in graphs.items():
        for side in SIDES:
            for listed in sides[side]:
                assert key == scan_key("sub-01", listed, True), (key, listed)


def test_bids_graphs_map_keys_are_cortical_tiles_crop_keys(tmp_path: Path) -> None:
    """Each key equals cortical_tiles' session_key of the listed graph, the key of that graph's crops."""
    subjects = tmp_path / "subjects"
    _add_scan(subjects, "sub-01", ("ses-1", "run-0", "ana-0"))
    _add_scan(subjects, "sub-01", ("ses-2", "run-0", "ana-0"))
    graphs = _bids_map(subjects, tmp_path)
    expected = {session_key("sub-01", str(graph), True) for graph in _graphs_below(subjects, "sub-01")}
    assert sorted(graphs) == sorted(expected)
    for key, sides in graphs.items():
        for side in SIDES:
            for listed in sides[side]:
                assert key == session_key("sub-01", listed, True), (key, listed)


@SCAN_PAIRS
def test_bids_each_scan_gets_its_own_entry(tmp_path: Path, first: Scan, second: Scan) -> None:
    """Two scans of one subject differing in one of ses, run or ana: two entries, each listing its own scan's graphs."""
    subjects = tmp_path / "subjects"
    _add_scan(subjects, "sub-01", first)
    _add_scan(subjects, "sub-01", second)
    graphs = _bids_map(subjects, tmp_path)
    assert sorted(graphs) == sorted({_key(subjects, "sub-01", *first), _key(subjects, "sub-01", *second)})
    for scan in (first, second):
        below = _graphs_below(subjects, "sub-01", *scan)
        for side in SIDES:
            (listed,) = graphs[_key(subjects, "sub-01", *scan)][side]
            assert Path(listed) in below, (listed, below)


def test_bids_scans_of_two_subjects_get_their_own_entries(tmp_path: Path) -> None:
    """sub-01 with two sessions and sub-02 with one: three entries."""
    subjects = tmp_path / "subjects"
    scans = [("sub-01", "ses-1"), ("sub-01", "ses-2"), ("sub-02", "ses-1")]
    for subject, session in scans:
        _add_scan(subjects, subject, (session, "run-0", "ana-0"))
    graphs = _bids_map(subjects, tmp_path)
    assert sorted(graphs) == sorted(_key(subjects, subject, session) for subject, session in scans)


def test_bids_scan_entry_lists_one_graph_per_hemisphere(tmp_path: Path) -> None:
    """Two scans each holding a labelled and an unlabelled graph per hemisphere: one graph per hemisphere per entry."""
    subjects = tmp_path / "subjects"
    scans = [("ses-1", "run-0", "ana-0"), ("ses-2", "run-0", "ana-0")]
    for scan in scans:
        _add_scan(subjects, "sub-01", scan, labelled=True)
    graphs = _bids_map(subjects, tmp_path)
    for scan in scans:
        entry = graphs[_key(subjects, "sub-01", *scan)]
        for side in SIDES:
            assert len(entry[side]) == 1, entry


def test_bids_session_filter_leaves_out_other_sessions(tmp_path: Path) -> None:
    """--session ses-2 keeps the ses-2 scan of sub-01 and leaves its ses-1 and ses-10 scans out."""
    subjects = tmp_path / "subjects"
    for session in ("ses-1", "ses-10", "ses-2"):
        _add_scan(subjects, "sub-01", (session, "run-0", "ana-0"))
    graphs = _bids_map(subjects, tmp_path, "--session", "ses-2")
    assert sorted(graphs) == [_key(subjects, "sub-01", "ses-2")]


def test_bids_session_filter_keeps_t1mri_subjects(tmp_path: Path) -> None:
    """--session ses-2 leaves the classic t1mri subject sub-03 (acquisition ses-1) in the map."""
    subjects = tmp_path / "subjects"
    _add_scan(subjects, "sub-01", ("ses-1", "run-0", "ana-0"))
    _add_scan(subjects, "sub-01", ("ses-2", "run-0", "ana-0"))
    _add_classic_scan(subjects, "sub-03", "ses-1")
    graphs = _bids_map(subjects, tmp_path, "--session", "ses-2")
    assert sorted(graphs) == sorted([_key(subjects, "sub-01", "ses-2"), _key(subjects, "sub-03", "t1mri", "ses-1")])


def test_bids_run_filter_leaves_out_other_runs(tmp_path: Path) -> None:
    """--run run-1 keeps the run-1 scan of sub-01 and leaves its run-0 scan out."""
    subjects = tmp_path / "subjects"
    for run in ("run-0", "run-1"):
        _add_scan(subjects, "sub-01", ("ses-1", run, "ana-0"))
    graphs = _bids_map(subjects, tmp_path, "--run", "run-1")
    assert sorted(graphs) == [_key(subjects, "sub-01", "ses-1", "run-1")]


def test_bids_analysis_filter_leaves_out_other_analyses(tmp_path: Path) -> None:
    """--analysis ana-1 keeps the ana-1 scan of sub-01 and leaves its ana-0 scan out."""
    subjects = tmp_path / "subjects"
    for analysis in ("ana-0", "ana-1"):
        _add_scan(subjects, "sub-01", ("ses-1", "run-0", analysis))
    graphs = _bids_map(subjects, tmp_path, "--analysis", "ana-1")
    assert sorted(graphs) == [_key(subjects, "sub-01", "ses-1", "run-0", "ana-1")]
