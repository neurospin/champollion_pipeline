"""The exact name rule of the --session, --run and --analysis filters: an equal folder name wins over a prefix match.

TASK-ARGDISC-BDRABCZUK-1975F8F58041, user decision 2026-11-30 14:22 ("Exact name wins"): when a folder name equals the
--session value exactly, only that folder matches; otherwise the anchored-start regular expression (re.match) applies.
--session ses-1 picks ses-1 and not ses-10, while --session ses- still matches both. The same rule holds for --run
and --analysis (caller, for consistency). The equal name is looked for among the folders of the whole input folder, so
a subject folder holding only ses-10 is left out by --session ses-1 when another subject folder holds ses-1.

- REQ-ARGDISC-BDRABCZUK-1C3BAF7CE827 (supersedes B79A28CE404E): StageIndexer select_graphs.
- REQ-ARGDISC-BDRABCZUK-F55C9D9DB95B, -084B8EBA7826, -03085151C6BC (supersede D6C35A562674, 4E8C7F5A0C5C,
  8B451CE79183): the BIDS pre-check (main.py route cli._default_stage_indexer(config).index_pre).
- REQ-ARGDISC-BDRABCZUK-8D0EA3015B4E, -63317BB0E27E, -9E109AF61A92 (supersede 11895437CCF7, 7792C1C7027E,
  B5A35C139852): the BIDS stage 2 --graphs map.

Trees: names only (tests/acquisition_choice_fixtures.bids_tree), graph-only subject folders sub-01 and sub-02.
"""

import re
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer
from tests.acquisition_choice_fixtures import bids_tree, graph_folders
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.test_pipeline_checks_scans_multi_session import _pre_check_total
from tests.test_run_cortical_tiles_scans import _bids_map

pytestmark = pytest.mark.unit  # noqa: V107

BASE_SCAN = ("ses-1", "run-1", "ana-1")
# entity -> (folder prefix, index in a (ses, run, ana) scan, option of stage 2)
ENTITIES = {"session": ("ses-", 0, "--session"), "run": ("run-", 1, "--run"), "analysis": ("ana-", 2, "--analysis")}
ENTITY_PARAMS = pytest.mark.parametrize("entity", list(ENTITIES))
FILTER_PATTERNS = {
    "subject": ("sub-0", "sub-01", "sub-02$", ".*"),
    "session": ("ses-1", "ses-10", "ses-", "ses-1$", "ses-2", "1", ".*"),
    "run": ("run-1", "run-10", "run-", "run-1.", "0"),
    "analysis": ("ana-1", "ana-10", "ana-", "ana-[12]$"),
}
FILTER_DICTS = st.dictionaries(st.sampled_from(list(FILTER_PATTERNS)), st.just(None)).flatmap(
    lambda chosen: st.fixed_dictionaries({name: st.sampled_from(FILTER_PATTERNS[name]) for name in chosen})
)


def _scan(entity: str, name: str) -> tuple[str, str, str]:
    """BASE_SCAN with the ``entity`` folder named ``name``."""
    index = ENTITIES[entity][1]
    return tuple(name if i == index else part for i, part in enumerate(BASE_SCAN))


def _prefix_tree(root: Path, entity: str) -> Path:
    """sub-01 holds X-1 and X-10 of ``entity``; sub-02 holds X-10 only (X is ses, run or ana)."""
    prefix = ENTITIES[entity][0]
    one, ten = f"{prefix}1", f"{prefix}10"
    return bids_tree(root, {"sub-01": (_scan(entity, one), _scan(entity, ten)), "sub-02": (_scan(entity, ten),)})


def _mixed_tree(root: Path) -> Path:
    """Every entity has an X-1 / X-10 pair somewhere, plus ses-2: the property test's tree."""
    scans = {
        "sub-01": (BASE_SCAN, ("ses-10", "run-1", "ana-1"), ("ses-1", "run-10", "ana-1"), ("ses-1", "run-1", "ana-10")),
        "sub-02": (("ses-10", "run-10", "ana-10"), ("ses-2", "run-1", "ana-1")),
    }
    return bids_tree(root, scans)


@pytest.fixture
def indexer(tmp_path) -> FileIndexStageIndexer:
    return FileIndexStageIndexer(str(tmp_path / "indexes"))


@ENTITY_PARAMS
def test_equal_value_keeps_only_equal_items(indexer, tmp_path, entity):
    """Filter X-1 with X-1 and X-10 present: only the items whose value is X-1 are returned."""
    folder = str(_prefix_tree(tmp_path / "in", entity))
    one = f"{ENTITIES[entity][0]}1"

    items = indexer.select_graphs(folder, {entity: one})

    assert items, f"no item kept by the {entity} filter {one!r}"
    assert {item.attributes[entity] for item in items} == {one}


@ENTITY_PARAMS
def test_equal_value_elsewhere_in_folder_wins(indexer, tmp_path, entity):
    """sub-02 holds only X-10: the filter X-1, equal to a value of sub-01, keeps no item of sub-02."""
    folder = str(_prefix_tree(tmp_path / "in", entity))

    items = indexer.select_graphs(folder, {entity: f"{ENTITIES[entity][0]}1"})

    assert {item.attributes["subject"] for item in items} == {"sub-01"}


@pytest.fixture(scope="module")
def shared_mixed_tree(tmp_path_factory) -> Path:
    """One tree for the property test; select_graphs only reads it."""
    return _mixed_tree(tmp_path_factory.mktemp("exact") / "in")


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(filters=FILTER_DICTS)
def test_selected_items_follow_the_exact_name_rule(indexer, shared_mixed_tree, filters):
    """Per filter: the items whose value equals its text when an item of the folder has that value, else re.match."""
    folder = str(shared_mixed_tree)
    every_item = indexer.select_graphs(folder, None)

    def kept(item) -> bool:
        for name, text in filters.items():
            value = item.attributes[name]
            if value is None:
                return False
            if any(other.attributes[name] == text for other in every_item):
                if value != text:
                    return False
            elif not re.match(text, value):
                return False
        return True

    expected = [item.path for item in every_item if kept(item)]
    assert [item.path for item in indexer.select_graphs(folder, filters)] == expected


@ENTITY_PARAMS
def test_bids_pre_check_equal_value_keeps_only_that_folder(tmp_path, caplog, entity):
    """BIDS pre-check, filter X-1 with sub-01 X-1, sub-01 X-10 and sub-02 X-10: one scan listed (sub-01 X-1)."""
    root = _prefix_tree(tmp_path / "subjects", entity)

    total = _pre_check_total(root, tmp_path / "outputs", caplog, **{entity: f"{ENTITIES[entity][0]}1"})

    assert total == 1


@ENTITY_PARAMS
def test_bids_stage2_equal_value_leaves_out_longer_names(tmp_path, entity):
    """BIDS stage 2, filter X-1 with sub-01 X-1, sub-01 X-10 and sub-02 X-10: the map keeps sub-01's X-1 alone."""
    prefix, index, option = ENTITIES[entity]
    subjects = _prefix_tree(tmp_path / "subjects", entity)

    graphs = _bids_map(subjects, tmp_path, option, f"{prefix}1")

    assert graph_folders(graphs, subjects, index + 1) == {("sub-01", f"{prefix}1")}, graphs
