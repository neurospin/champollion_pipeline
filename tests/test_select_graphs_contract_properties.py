"""Postconditions of FileIndexStageIndexer discover_graphs and select_graphs, over generated filters and one tree.

TASK-ARGDISC-BDRABCZUK-1975F8F58041 changes select_graphs (exact name first); these contract postconditions, accepted
from the invariant candidates INV-D3AD286E8274 and INV-03DACF522FDF, must hold before and after the change.

- REQ-INV-BDRABCZUK-51A961286A32: each select_graphs item has a path no other item has, exactly the attributes
  analysis, hemisphere, labelling_set, run, session and subject, and a subject value other than None.
- REQ-INV-BDRABCZUK-E6CF6C57AE53: each discover_graphs item has a path no other item has, exactly the attributes
  hemisphere, labelling_set and subject, a hemisphere value of L, R or None, and a subject value other than None.

Tree: graph-only BIDS subject folders (tests/test_select_graphs_exact_name.py) beside classic subject folders
(tests/classic_acquisition_fixtures.py), names only, made-up subject ids.
"""

from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer
from tests.classic_acquisition_fixtures import _add_scan
from tests.test_select_graphs_exact_name import FILTER_DICTS, _mixed_tree

pytestmark = pytest.mark.unit  # noqa: V107

SELECT_ATTRIBUTES = ["analysis", "hemisphere", "labelling_set", "run", "session", "subject"]
DISCOVER_ATTRIBUTES = ["hemisphere", "labelling_set", "subject"]
HEMISPHERES = ("L", "R", None)


@pytest.fixture(scope="module")
def mixed_folder(tmp_path_factory) -> Path:
    """Graph-only BIDS scans and classic acquisitions (3TV0, 3TV1, 3TV10) in one subjects folder; read only."""
    root = _mixed_tree(tmp_path_factory.mktemp("contract"))
    for acquisition in ("3TV0", "3TV1", "3TV10"):
        _add_scan(root, "aa01", acquisition)
    _add_scan(root, "aa02", "3TV1", graphs="L")
    return root


@pytest.fixture
def indexer(tmp_path) -> FileIndexStageIndexer:
    return FileIndexStageIndexer(str(tmp_path / "indexes"))


def _assert_unique_paths(items) -> None:
    paths = [item.path for item in items]
    assert len(set(paths)) == len(paths), f"repeated paths: {sorted(paths)}"


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(filters=st.one_of(st.none(), FILTER_DICTS))
def test_select_graphs_items_keep_the_contract(indexer, mixed_folder, filters):
    """Any filters (or none): unique paths, the six attribute names, a subject value."""
    items = indexer.select_graphs(str(mixed_folder), filters)
    _assert_unique_paths(items)
    for item in items:
        assert sorted(item.attributes) == SELECT_ATTRIBUTES, f"{item.path}: {sorted(item.attributes)}"
        assert item.attributes["subject"] is not None, f"{item.path} has no subject"


def test_discover_graphs_items_keep_the_contract(indexer, mixed_folder):
    """Unique paths, the three attribute names, a hemisphere of L, R or None, a subject value."""
    items = indexer.discover_graphs(str(mixed_folder))
    assert items, "discover_graphs found no graph in the mixed tree"
    _assert_unique_paths(items)
    for item in items:
        assert sorted(item.attributes) == DISCOVER_ATTRIBUTES, f"{item.path}: {sorted(item.attributes)}"
        assert item.attributes["hemisphere"] in HEMISPHERES, f"{item.path}: {item.attributes['hemisphere']!r}"
        assert item.attributes["subject"] is not None, f"{item.path} has no subject"
