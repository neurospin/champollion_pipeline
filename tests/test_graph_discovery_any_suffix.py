"""Graph discovery marks a graph labelled for any label suffix of its own folder, not only _auto and _manual.

TASK-ARGDISC-BDRABCZUK-62ACD28D4BFD, user answers 2026-12-02 12:02: "the label is the text after the graph folder's
LAST underscore, for example default_session_auto -> "auto" and default_session_v2 -> "v2". Every distinct suffix
among a subject's graph folders is a candidate." and "supersede REQ-ARGDISC-BDRABCZUK-66E6B1383D2B (hard-coded
_auto/_manual) in this Task."

* REQ-ARGDISC-BDRABCZUK-66E6B1383D2B (root; live revision: labelling_set is the name of the graph's own folder when
  text follows the last underscore of that name, else None) - test_labelling_set_of_any_label_suffix. Its earlier
  tests in tests/test_graph_discovery.py (_auto, _manual, unlabelled) still hold.

Expected values are written out here from the layouts, independently of the code under test.
"""

import pytest

from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer
from tests.morphologist_layout_fixtures import _create

pytestmark = pytest.mark.unit  # noqa: V107

ADAPTERS = (FileIndexStageIndexer,)
# graph path relative to the searched folder -> expected labelling_set attribute
EXPECTED = {
    "sub-01/folds/3.1/default_session_v2/Lsub-01_default_session_v2.arg": "default_session_v2",
    "sub-01/folds/3.1/0_expert/Lsub-01_0_expert.arg": "0_expert",
    "sub-01/folds/3.1/base2018_manual/Lsub-01_base2018_manual.arg": "base2018_manual",
    "sub-01/folds/3.1/deepcnn_session_auto/Lsub-01_deepcnn_session_auto.arg": "deepcnn_session_auto",
    "sub-01/folds/3.1/Lsub-01.arg": None,
    "sub-01/folds/3.1/trailing_/Lsub-01_trailing.arg": None,
}


@pytest.fixture(params=ADAPTERS, ids=lambda adapter: adapter.__name__)
def indexer(request, tmp_path):
    """One StageIndexer adapter; its own index files go to a folder apart from the trees under test."""
    return request.param(str(tmp_path / "indexes"))


def test_labelling_set_of_any_label_suffix(indexer, tmp_path):
    """default_session_v2 and 0_expert are labelled like deepcnn_session_auto; folds/3.1 (no underscore) and trailing_
    (no text after its last underscore) are not."""
    _create(tmp_path / "in", list(EXPECTED))
    items = {item.path: item for item in indexer.discover_graphs(str(tmp_path / "in"))}
    found = {path: items[path].attributes["labelling_set"] for path in EXPECTED if path in items}
    assert found == EXPECTED, f"labelling_set by graph: {found}"
