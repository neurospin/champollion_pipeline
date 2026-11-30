#!/usr/bin/env python3
"""Pre-check of main.py on a morphologist-bids tree: one scan per sub/ses/run/ana (TASK-ARGDISC-BDRABCZUK-E4C5B1274D4B).

USER ANSWER 2026-11-27 (2): without a filter, every sub/ses/run/ana of a Morphologist output is its own scan. In BIDS
mode the pre-check lists, for a subject folder holding no t1mri folder, one scan per (session, run, analysis) that
select_graphs finds, named by scan_key, narrowed by the --session, --run and --analysis values; a classic subject keeps
one scan per t1mri acquisition folder. The filter tests go through the main.py pre-check route
(cli._default_stage_indexer(config).index_pre) and read the scan total of its summary record.
"""

from pathlib import Path

import pytest

from champollion_pipeline.cli import _default_stage_indexer
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.file_indexer.pipeline_checks import SubjectEligibilityChecker
from tests.morphologist_layout_fixtures import build_morphologist_cli_tree

pytestmark = pytest.mark.unit  # noqa: V107

_CHECKS_LOGGER = "champollion_pipeline.file_indexer.pipeline_checks"
_STAGE = "run_cortical_tiles"
_ANY_GRAPH = "**/*.arg"
# The cli fixture gives sub-01 and sub-02 their ses-1/run-0/ana-0 scan; these add three more scans to sub-01.
_EXTRA_SCANS = ("ses-2/run-0/ana-0", "ses-1/run-1/ana-0", "ses-1/run-0/ana-1")
_EXPECTED_SCAN_IDS = [
    "sub-01_ses-1_run-0_ana-0",
    "sub-01_ses-1_run-0_ana-1",
    "sub-01_ses-1_run-1_ana-0",
    "sub-01_ses-2_run-0_ana-0",
    "sub-02_ses-1_run-0_ana-0",
]


def _multi_session_tree(root: Path) -> Path:
    """The morphologist-cli fixture tree plus three sub-01 scans, each holding a graph per hemisphere."""
    build_morphologist_cli_tree(root)
    for scan in _EXTRA_SCANS:
        folds = root / "sub-01" / scan / "folds" / "3.1"
        folds.mkdir(parents=True)
        ses, run, _ = scan.split("/")
        for hemi in ("L", "R"):
            (folds / f"sub-01_{ses}_{run}_hemi-{hemi}.arg").touch()
    return root


def _pre_check_total(root: Path, outputs: Path, caplog: pytest.LogCaptureFixture, **filters: str) -> int:
    """Scan total of the pre-check summary record main.py logs for root in BIDS mode, with the given filter fields."""
    config = PipelineConfig(root_path="/r", data_path="/r/data", models_path="/r/models", outputs_path=str(outputs))
    config.dataset.bids = True
    for name, value in filters.items():
        setattr(config.dataset, name, value)
    with caplog.at_level(1, logger=_CHECKS_LOGGER):
        _default_stage_indexer(config).index_pre(_STAGE, [str(root)], [_ANY_GRAPH])
    summaries = [r for r in caplog.records if r.name == _CHECKS_LOGGER and r.msg.startswith("Pre-check %s: %d of")]
    assert len(summaries) == 1
    return summaries[0].args[2]


def test_bids_pre_check_lists_one_scan_per_session_run_analysis(tmp_path, caplog):
    """Without a filter, each sub/ses/run/ana holding a graph is one scan; two graphs of one scan stay one scan."""
    root = _multi_session_tree(tmp_path / "subjects")

    assert _pre_check_total(root, tmp_path / "outputs", caplog) == len(_EXPECTED_SCAN_IDS)


def test_bids_pre_check_names_each_scan_by_its_scan_key(tmp_path):
    """Each graph-only scan is named by scan_key: the subject then its ses-, run- and ana- entities."""
    root = _multi_session_tree(tmp_path / "subjects")

    scans = SubjectEligibilityChecker(str(root), [], bids=True).list_scans()

    assert sorted(str(scan) for scan in scans) == _EXPECTED_SCAN_IDS


def test_bids_pre_check_applies_the_session_filter(tmp_path, caplog):
    """--session ses-2 keeps the one scan whose session folder starts with ses-2."""
    root = _multi_session_tree(tmp_path / "subjects")

    assert _pre_check_total(root, tmp_path / "outputs", caplog, session="ses-2") == 1


def test_bids_pre_check_applies_the_run_filter(tmp_path, caplog):
    """--run run-1 keeps the one scan whose run folder starts with run-1."""
    root = _multi_session_tree(tmp_path / "subjects")

    assert _pre_check_total(root, tmp_path / "outputs", caplog, run="run-1") == 1


def test_bids_pre_check_applies_the_analysis_filter(tmp_path, caplog):
    """--analysis ana-1 keeps the one scan whose analysis folder starts with ana-1."""
    root = _multi_session_tree(tmp_path / "subjects")

    assert _pre_check_total(root, tmp_path / "outputs", caplog, analysis="ana-1") == 1


def test_bids_pre_check_keeps_one_scan_per_t1mri_acquisition(tmp_path):
    """A classic sub- subject keeps one scan per t1mri acquisition folder, its graphs' ses- folders aside."""
    root = tmp_path / "subjects"
    for acquisition in ("ses-1", "ses-2"):
        folds = root / "sub-03" / "t1mri" / acquisition / "default_analysis" / "folds" / "3.1"
        folds.mkdir(parents=True)
        for hemi in ("L", "R"):
            (folds / f"{hemi}sub-03.arg").touch()

    scans = SubjectEligibilityChecker(str(root), [], bids=True).list_scans()

    assert [(scan.subject, scan.acquisition) for scan in scans] == [("sub-03", "ses-1"), ("sub-03", "ses-2")]
