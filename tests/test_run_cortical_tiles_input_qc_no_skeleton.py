#!/usr/bin/env python3
"""Stage 2 input QC checks no skeleton (TASK-HULLDROP-BDRABCZUK-D7C19452BBC0).

User decision 2026-12-17 17:33 (Feedback FB-FB1DOT1-BDRABCZUK-8394DB719F2E item 5a, verbatim answer "Drop it
entirely"): the skeleton input QC goes, with utils/skeleton_qc.py; baseline 1.0.0 amend approved 17:50. User decision
2026-12-21 10:53: crop_qc.tsv stays for the exclusions that are not skeleton ones.

- REQ-HULLDROP-BDRABCZUK-439CE5087D3E: stage 2 runs on Morphologist outputs that hold no skeleton volume.
- REQ-HULLDROP-BDRABCZUK-CA4987360115: no missing_skeleton_ reason in input_qc.tsv.
- REQ-HULLDROP-BDRABCZUK-D36CD6857497: no unusable_skeleton_ reason in input_qc.tsv.
- REQ-HULLDROP-BDRABCZUK-CE2436D06A48: no module champollion_pipeline.utils.skeleton_qc.
- REQ-HULLDROP-BDRABCZUK-B6F3CB8BE977: docs/usage.md describes no skeleton check of stage 2.
- REQ-PRECHECK-BDRABCZUK-C218627BFB24: outside BIDS mode, no crop_qc.tsv without a morphologist_failed reason.
- REQ-ARGDISC-BDRABCZUK-EFD059DD1804: in BIDS mode, no crop_qc.tsv without an exclusion.

Each run goes through RunCorticalTiles.run() with the crop step mocked, still given --path_sk_with_hull (the option goes
with TASK-HULLDROP-BDRABCZUK-0B7B33D26571), on synthetic trees of names only. tests.stage2_skeletons replaces the
conftest stub that lays skeletons, so the trees hold only the skeletons a test lays.
"""

import importlib.util
import logging
from pathlib import Path

import pytest

from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.morphologist_layout_fixtures import CLI_SUBJECTS, build_morphologist_cli_tree
from tests.stage2_skeletons import _stub_stage2_skeletons  # noqa: F401 - the fixture overrides the conftest stub here
from tests.test_run_cortical_tiles_graph_discovery import _output, _parsed, _run
from tests.test_run_cortical_tiles_input_qc_scans import BIDS_OPTION, SCAN_1, SCAN_2, _add_bids_scan, _bids_rows
from tests.test_run_cortical_tiles_input_qc_skeleton import OTHER_SUBJECT, SUBJECT, _Stage

pytestmark = pytest.mark.unit  # noqa: V107

REPO_DIR = Path(__file__).resolve().parent.parent
USAGE_MD = REPO_DIR / "docs" / "usage.md"
SKELETON_QC_MODULE = "champollion_pipeline.utils.skeleton_qc"
LOGGER_NAME = "champollion_pipeline.run_cortical_tiles"
CROP_QC_FILE = "crop_qc.tsv"
PASSED = (1, "")
SKELETON_CHECK_PHRASES = ("### Skeleton names", "skeleton check", "missing_skeleton", "unusable_skeleton")


@pytest.fixture
def stage(tmp_path) -> _Stage:
    return _Stage(tmp_path)


def _qc(run, subject: str) -> tuple[int, str]:
    return run.qc(subject), run.reason(subject)


# ====================== REQ-HULLDROP-BDRABCZUK-CA4987360115: no missing_skeleton_ reason ======================


def test_scan_without_skeleton_passes_the_input_qc(stage):
    """Two subjects with both graphs and no skeleton file: both rows pass, with no reason."""
    stage.add_subject(SUBJECT, skeletons="")
    stage.add_subject(OTHER_SUBJECT, skeletons="")

    run = stage.run()

    assert (_qc(run, SUBJECT), _qc(run, OTHER_SUBJECT)) == (PASSED, PASSED)


def test_bids_scan_without_skeleton_passes_the_input_qc(tmp_path):
    """In BIDS mode, two scans of sub-01 with both graphs and no skeleton file: each scan row passes."""
    subjects = tmp_path / "subjects"
    _add_bids_scan(subjects, "sub-01", SCAN_1, skeletons="none")
    _add_bids_scan(subjects, "sub-01", SCAN_2, skeletons="none")

    rows = _bids_rows(subjects, tmp_path)

    assert len(rows) == len((SCAN_1, SCAN_2)), rows
    assert {key: (row["qc"], row["reason"] or "") for key, row in rows.items()} == dict.fromkeys(rows, PASSED)


def test_cli_scan_without_skeleton_passes_the_input_qc(tmp_path):
    """A morphologist-cli tree whose *_hemi-<S>_skeleton.nii.gz files are removed: each subject row passes."""
    subjects = build_morphologist_cli_tree(tmp_path / "morphologist")
    for skeleton in sorted(subjects.rglob("*_skeleton.nii.gz")):
        skeleton.unlink()
    output_dir = _output(tmp_path)

    _run(_parsed(subjects, output_dir))

    rows = read_qc_tsv(output_dir / DERIVATIVES_FOLDER / "input_qc.tsv")
    assert len(rows) == len(CLI_SUBJECTS), rows
    assert [(row["qc"], row["reason"] or "") for row in rows] == [PASSED] * len(CLI_SUBJECTS)


def test_run_without_skeleton_ends_with_status_0(stage):
    """REQ-HULLDROP-BDRABCZUK-439CE5087D3E: no subject holds a skeleton; the run crops them all and returns 0."""
    stage.add_subject(SUBJECT, skeletons="")
    stage.add_subject(OTHER_SUBJECT, skeletons="")

    run = stage.run()

    assert (run.status, run.crop_calls) == (0, 1)


def test_run_without_skeleton_logs_no_exclusion_error(stage, pipeline_caplog):
    """A subject without skeleton is not excluded: no ERROR record of stage 2 names it."""
    stage.add_subject(SUBJECT, skeletons="")
    stage.add_subject(OTHER_SUBJECT)

    stage.run()

    errors = [r.getMessage() for r in pipeline_caplog.records if r.name == LOGGER_NAME and r.levelno == logging.ERROR]
    assert [text for text in errors if SUBJECT in text] == []


# ====================== REQ-HULLDROP-BDRABCZUK-D36CD6857497: no unusable_skeleton_ reason ======================


def test_empty_skeletons_give_no_reason(stage):
    """Skeleton files holding only zero voxels do not exclude the subject."""
    stage.add_subject(SUBJECT)
    stage.add_subject(OTHER_SUBJECT)
    stage.empty.update(f"{side}skeleton_{SUBJECT}.nii.gz" for side in "LR")

    run = stage.run()

    assert _qc(run, SUBJECT) == PASSED


def test_unreadable_skeletons_give_no_reason(stage):
    """Skeleton files that aims.read refuses do not exclude the subject."""
    stage.add_subject(SUBJECT)
    stage.add_subject(OTHER_SUBJECT)
    stage.unreadable.update({f"{side}skeleton_{SUBJECT}.nii.gz": OSError("unreadable") for side in "LR"})

    run = stage.run()

    assert _qc(run, SUBJECT) == PASSED


# ====================== REQ-PRECHECK-BDRABCZUK-C218627BFB24: crop_qc.tsv outside BIDS mode ======================


def test_no_crop_qc_without_a_morphologist_failure(stage):
    """Subjects without skeleton and without a Morphologist failure: no crop_qc.tsv, no skel_qc_path."""
    stage.add_subject(SUBJECT, skeletons="")
    stage.add_subject(OTHER_SUBJECT)

    run = stage.run()

    assert not run.crop_qc_path.exists()
    assert run.config["skel_qc_path"] == ""


# ====================== REQ-ARGDISC-BDRABCZUK-EFD059DD1804: crop_qc.tsv in BIDS mode ======================


def test_bids_run_without_skeleton_writes_no_crop_qc(tmp_path):
    """In BIDS mode, scans with both graphs and no skeleton file, no --sk_qc_path file: no crop_qc.tsv."""
    subjects = tmp_path / "subjects"
    _add_bids_scan(subjects, "sub-01", SCAN_1, skeletons="none")
    _add_bids_scan(subjects, "sub-02", SCAN_1)
    output_dir = _output(tmp_path)

    run = _run(_parsed(subjects, output_dir, BIDS_OPTION))

    assert run.commands, f"no crop command, status {run.status}"
    assert not (output_dir / DERIVATIVES_FOLDER / CROP_QC_FILE).exists()


# ====================== REQ-HULLDROP-BDRABCZUK-CE2436D06A48: no skeleton_qc module ======================


def test_skeleton_qc_module_is_gone():
    assert importlib.util.find_spec(SKELETON_QC_MODULE) is None


# ====================== REQ-HULLDROP-BDRABCZUK-B6F3CB8BE977: docs/usage.md ======================


def test_usage_describes_no_skeleton_check():
    """No Skeleton names section, no skeleton check, no skeleton reason in the user guide."""
    text = USAGE_MD.read_text(encoding="utf-8")

    assert [phrase for phrase in SKELETON_CHECK_PHRASES if phrase in text] == []
