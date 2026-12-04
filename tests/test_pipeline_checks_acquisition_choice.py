"""Pre-check of main.py on classic subject folders holding more than one t1mri acquisition folder.

TASK-ARGDISC-BDRABCZUK-1975F8F58041 (user rule 2026-11-30 13:35, REQ-ARGDISC-BDRABCZUK-71E60394075A).

- REQ-ARGDISC-BDRABCZUK-544D961D43F6 (supersedes 0C634A0234A6, user decision 2026-11-30 14:22 "Exact name wins"): in
  non-BIDS mode, --session keeps the classic scans whose acquisition folder name equals it when an acquisition folder
  name of the input equals it, else those whose name starts with a match of it (main.py pre-check route:
  cli._default_stage_indexer(config).index_pre).
- REQ-ARGDISC-BDRABCZUK-455E4F7A9EA6: the scans of one subject folder come in natural order of their acquisition
  folder names (3TV2 before 3TV10), the order the acquisition prompt uses.

TASK-SCANKEY-BDRABCZUK-58D45191BC4B (DEF-SCANKEY-BDRABCZUK-7658E53B513E): the pre-check lists the scans stage 2's
selection keeps, --scan-choices lines and --acquisition-default values included, not only those --session keeps.

Trees: names only (tests/classic_acquisition_fixtures.py), made-up subject ids.
"""

from pathlib import Path

import pytest

from champollion_pipeline.cli import _default_stage_indexer
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.file_indexer.pipeline_checks import SubjectEligibilityChecker
from champollion_pipeline.utils.scan_choices import ScanChoice, write_scan_choices
from tests.acquisition_choice_fixtures import classic_tree

pytestmark = pytest.mark.unit  # noqa: V107

_CHECKS_LOGGER = "champollion_pipeline.file_indexer.pipeline_checks"
_STAGE = "run_cortical_tiles"
_ANY_GRAPH = "**/*.arg"
_ABSENT_FILE = "absent_in_every_scan.txt"  # a required pattern no scan holds: the WARNING then names every listed scan


def _pre_check_total(root: Path, outputs: Path, caplog: pytest.LogCaptureFixture, session: str) -> int:
    """Scan total of the pre-check summary record main.py logs for root in non-BIDS mode, with ``session``."""
    config = PipelineConfig(root_path="/r", data_path="/r/data", models_path="/r/models", outputs_path=str(outputs))
    config.dataset.bids = False
    config.dataset.session = session
    with caplog.at_level(1, logger=_CHECKS_LOGGER):
        _default_stage_indexer(config).index_pre(_STAGE, [str(root)], [_ANY_GRAPH])
    summaries = [r for r in caplog.records if r.name == _CHECKS_LOGGER and r.msg.startswith("Pre-check %s: %d of")]
    assert len(summaries) == 1
    return summaries[0].args[2]


def test_non_bids_pre_check_applies_the_session_filter(tmp_path, caplog):
    """--session 3TV1 keeps aa01/t1mri/3TV1 and aa02/t1mri/3TV1, and leaves both 3TV0 scans out."""
    root = classic_tree(tmp_path / "subjects", {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1")})

    assert _pre_check_total(root, tmp_path / "outputs", caplog, session="3TV1") == 2


def test_pre_check_lists_acquisitions_in_natural_order(tmp_path):
    """aa01's acquisitions 3TV1, 3TV10 and 3TV2 are listed 3TV1, 3TV2, 3TV10."""
    root = classic_tree(tmp_path / "subjects", {"aa01": ("3TV10", "3TV2", "3TV1")})

    scans = SubjectEligibilityChecker(str(root), []).list_scans()

    assert [scan.acquisition for scan in scans] == ["3TV1", "3TV2", "3TV10"]


def test_non_bids_pre_check_session_equal_to_an_acquisition_keeps_it_alone(tmp_path, caplog):
    """--session 3TV1 equals an acquisition folder name: aa01/3TV1 and aa02/3TV1 stay, 3TV10 is left out."""
    root = classic_tree(tmp_path / "subjects", {"aa01": ("3TV1", "3TV10"), "aa02": ("3TV1", "3TV10")})

    assert _pre_check_total(root, tmp_path / "outputs", caplog, session="3TV1") == 2


def test_non_bids_pre_check_equal_name_applies_across_subjects(tmp_path, caplog):
    """aa01 holds 3TV1: --session 3TV1 selects 3TV1 alone, so aa02 holding only 3TV10 lists no scan."""
    root = classic_tree(tmp_path / "subjects", {"aa01": ("3TV1", "3TV10"), "aa02": ("3TV10",)})

    assert _pre_check_total(root, tmp_path / "outputs", caplog, session="3TV1") == 1


def test_non_bids_pre_check_session_without_equal_name_matches_start(tmp_path, caplog):
    """No acquisition folder is named 3TV1: --session 3TV1 keeps 3TV10 and 3TV11 (anchored-start match)."""
    root = classic_tree(tmp_path / "subjects", {"aa01": ("3TV10",), "aa02": ("3TV11",), "aa03": ("3TV0",)})

    assert _pre_check_total(root, tmp_path / "outputs", caplog, session="3TV1") == 2


def _listed_scans(root: Path, outputs: Path, caplog: pytest.LogCaptureFixture, **dataset: object) -> list[str]:
    """Names of the scans the non-BIDS pre-check of main.py lists for root, the ``dataset`` fields set, sorted.

    Every listed scan misses _ABSENT_FILE, so the ineligible-scans WARNING names each one (<subject>/t1mri/<acq>).
    """
    config = PipelineConfig(root_path="/r", data_path="/r/data", models_path="/r/models", outputs_path=str(outputs))
    config.dataset.bids = False
    for name, value in dataset.items():
        setattr(config.dataset, name, value)
    with caplog.at_level(1, logger=_CHECKS_LOGGER):
        _default_stage_indexer(config).index_pre(_STAGE, [str(root)], [_ABSENT_FILE])
    warnings = [r for r in caplog.records if r.name == _CHECKS_LOGGER and r.msg.startswith("Pre-check %s: %d inelig")]
    assert len(warnings) == 1
    return sorted(item.split(" missing ")[0] for item in warnings[0].args[2].split("; "))


def _choices_file(folder: Path, acquisitions: dict[str, tuple[str, ...]]) -> str:
    """A --scan-choices file naming, per subject folder, its acquisition folders; return its path."""
    path = folder / "scan_choices.tsv"
    write_scan_choices(str(path), {s: ScanChoice(acquisitions=names) for s, names in acquisitions.items()})
    return str(path)


def test_scan_choices_line_limits_listed_scans(tmp_path, caplog):
    """A --scan-choices line aa01 -> 3TV1 leaves aa01/3TV0 out; aa02, named on no line, keeps both scans."""
    root = classic_tree(tmp_path / "subjects", {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1")})
    choices = _choices_file(tmp_path, {"aa01": ("3TV1",)})

    listed = _listed_scans(root, tmp_path / "outputs", caplog, scan_choices=choices)

    assert listed == ["aa01/t1mri/3TV1", "aa02/t1mri/3TV0", "aa02/t1mri/3TV1"]


def test_session_and_choices_combine_like_stage_2(tmp_path, caplog):
    """--session 3TV keeps 3TV0 and 3TV1 (4TV0 out); the line aa01 -> 3TV1 then keeps aa01/3TV1 alone."""
    root = classic_tree(tmp_path / "subjects", {"aa01": ("3TV0", "3TV1", "4TV0"), "aa02": ("3TV0", "3TV1", "4TV0")})
    choices = _choices_file(tmp_path, {"aa01": ("3TV1",)})

    listed = _listed_scans(root, tmp_path / "outputs", caplog, session="3TV", scan_choices=choices)

    assert listed == ["aa01/t1mri/3TV1", "aa02/t1mri/3TV0", "aa02/t1mri/3TV1"]


def test_acquisition_default_limits_listed_scans(tmp_path, caplog):
    """--acquisition-default 3TV2 3TV1: aa01 keeps 3TV1, aa02 keeps 3TV2 (first value it holds), aa03 holds neither."""
    root = classic_tree(tmp_path / "subjects", {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV1", "3TV2"), "aa03": ("3TV5",)})

    listed = _listed_scans(root, tmp_path / "outputs", caplog, acquisition_default=["3TV2", "3TV1"])

    assert listed == ["aa01/t1mri/3TV1", "aa02/t1mri/3TV2", "aa03/t1mri/3TV5"]
