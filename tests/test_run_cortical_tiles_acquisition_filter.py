"""Stage 2 in non-BIDS mode: --session narrows the graphs of a classic subject folder to its matching acquisitions.

TASK-ARGDISC-BDRABCZUK-1975F8F58041 (user rule 2026-11-30 13:35, REQ-ARGDISC-BDRABCZUK-71E60394075A). Task A's design
found that, without a filter, graph selection keeps per hemisphere the first graph in natural path order, so the left
and right graphs of one subject may come from different acquisitions. One chosen acquisition must give both.

- REQ-ARGDISC-BDRABCZUK-2367549859CC (supersedes 0AF32C9D340A, user decision 2026-11-30 14:22 "Exact name wins"): in
  non-BIDS mode, run_cortical_tiles omits from the --graphs file each graph of a classic subject folder whose t1mri
  acquisition folder name differs from --session when an acquisition folder name equals it, or starts with no match of
  it otherwise.

TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F (user decision 2026-12-03 10:45): the classic graphs map is keyed by scan key,
<subject>_<acquisition> for a graph in a named acquisition folder, else the subject folder. The expected keys are
cortical_tiles' skip_list.session_key of the checkout, never restated here.

Trees: names only (tests/classic_acquisition_fixtures.py), made-up subject ids; the crop subprocess is mocked.
"""

from pathlib import Path

import pytest
from cortical_tiles.brainvisa.utils.skip_list import session_key

from tests.acquisition_choice_fixtures import SESSION_OPTION
from tests.classic_acquisition_fixtures import DISCOVERY_GRAPH_FOLDER, _add_scan
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.test_run_cortical_tiles_graph_discovery import _output, _parsed, _run

pytestmark = pytest.mark.unit  # noqa: V107

SIDES = ("L", "R")


def _non_bids_map(subjects: Path, tmp_path: Path, *extra_args: str) -> dict:
    """The --graphs map of a non-BIDS run of stage 2 on ``subjects``, without --path_to_graph."""
    return _run(_parsed(subjects, _output(tmp_path), *extra_args)).single_map()


def _scan_key(subjects: Path, subject: str, acquisition: str) -> str:
    """cortical_tiles' session key of the L graph of the classic scan <subject>/t1mri/<acquisition>."""
    graph = subjects / subject / "t1mri" / acquisition / DISCOVERY_GRAPH_FOLDER / f"{SIDES[0]}{subject}.arg"
    return session_key(subject, str(graph), False)


def _acquisition_of(graph: str) -> str:
    """The acquisition folder name of a classic graph path <subject>/t1mri/<acquisition>/..."""
    parts = Path(graph).parts
    return parts[parts.index("t1mri") + 1]


def test_session_filter_takes_both_hemispheres_from_matching_acquisition(tmp_path):
    """3TV0 holds a left graph only, 3TV1 both: --session 3TV1 lists aa01's left and right graphs from 3TV1."""
    subjects = tmp_path / "subjects"
    _add_scan(subjects, "aa01", "3TV0", graphs="L")
    _add_scan(subjects, "aa01", "3TV1")

    graphs = _non_bids_map(subjects, tmp_path, SESSION_OPTION, "3TV1")

    entry = graphs[_scan_key(subjects, "aa01", "3TV1")]
    for side in SIDES:
        assert [_acquisition_of(graph) for graph in entry[side]] == ["3TV1"], graphs


def test_session_filter_leaves_out_other_acquisitions(tmp_path):
    """3TV0 and 3TV1 both complete: --session 3TV1 leaves every 3TV0 graph out of the map."""
    subjects = tmp_path / "subjects"
    for subject in ("aa01", "aa02"):
        for acquisition in ("3TV0", "3TV1"):
            _add_scan(subjects, subject, acquisition)

    graphs = _non_bids_map(subjects, tmp_path, SESSION_OPTION, "3TV1")

    listed = {_acquisition_of(graph) for entry in graphs.values() for side in SIDES for graph in entry[side]}
    assert listed == {"3TV1"}, graphs


def test_session_equal_to_acquisition_leaves_out_longer_names(tmp_path):
    """aa01 holds 3TV0, 3TV1 and 3TV10: --session 3TV1 equals 3TV1, so the 3TV0 and 3TV10 graphs are left out."""
    subjects = tmp_path / "subjects"
    for acquisition in ("3TV0", "3TV1", "3TV10"):
        _add_scan(subjects, "aa01", acquisition)

    graphs = _non_bids_map(subjects, tmp_path, SESSION_OPTION, "3TV1")

    entry = graphs[_scan_key(subjects, "aa01", "3TV1")]
    for side in SIDES:
        assert [_acquisition_of(graph) for graph in entry[side]] == ["3TV1"], graphs


def test_session_equal_name_applies_across_subjects(tmp_path):
    """aa01 holds 3TV1, aa02 only 3TV10: --session 3TV1 selects 3TV1 alone, so aa02 has no scan in the map."""
    subjects = tmp_path / "subjects"
    _add_scan(subjects, "aa01", "3TV1")
    _add_scan(subjects, "aa02", "3TV10")

    graphs = _non_bids_map(subjects, tmp_path, SESSION_OPTION, "3TV1")

    assert sorted(graphs) == [_scan_key(subjects, "aa01", "3TV1")], graphs
