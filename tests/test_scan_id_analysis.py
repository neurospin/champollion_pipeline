"""Scan key owner: one rule names a scan by subject plus its ses-, acq-, run- and ana- entities.

TASK-ARGDISC-BDRABCZUK-200E7A0D7B32. USER ANSWER 2026-11-27 (2): every sub/ses/run/ana folder is its own scan, with
its own crops and embedding row, so two analyses of one session need two scan ids. The pipeline scan key must equal
the cortical_tiles session key (crop keys and embedding row ids match): the expected BIDS-mode keys below were
computed with cortical_tiles dev 1d84766 skip_list.session_key (ScanKey), not read from the submodule. Outside BIDS
mode the expected key is read from the submodule's skip_list.session_key: TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F bumps
the gitlink to the classic acquisition key and never restates its spelling.

Covers REQ-ARGDISC-BDRABCZUK-52734479E227 (user rule), REQ-ARGDISC-BDRABCZUK-47337DF19EEE (BIDS-mode key),
REQ-ARGDISC-BDRABCZUK-EC3426D64FE6 (ana- only as an entity), REQ-ARGDISC-BDRABCZUK-8118E158F327 (outside BIDS mode,
supersedes 93856510BA9F), REQ-ARGDISC-BDRABCZUK-51C05987B60A (equals the cortical_tiles session key),
REQ-ARGDISC-BDRABCZUK-0CD91EC76B28 (named set), REQ-STREAMING-BDRABCZUK-4119514ED003 (ScanId string),
REQ-INPUTKIND-BDRABCZUK-D48C09798B28 (stage 1 duplicates) and REQ-INPUTKIND-BDRABCZUK-26C15D7B6599 (prune crop id).
"""

import re

import pandas as pd
import pytest
from cortical_tiles.brainvisa.utils.skip_list import session_key
from hypothesis import assume, given
from hypothesis import strategies as st

from champollion_pipeline.file_indexer.scan_id import SCAN_KEY_PARTS, ScanId, scan_key
from champollion_pipeline.prune_failed_subjects import compute_kept_crop_ids
from champollion_pipeline.utils.qc_report import ACQUISITION_COLUMN, ID_COLUMN, QC_COLUMN
from tests.test_generate_morphologist_graphs import _qc_by_scan, _run_stage, _write_nifti

pytestmark = pytest.mark.unit  # noqa: V107

# (subject, graph path, cortical_tiles 1d84766 session_key(subject, path, True))
_CORTICAL_TILES_KEYS = [
    ("sub-01", "sub-01/t1mri/default_acquisition", "sub-01"),
    ("sub-01", "sub-01/t1mri/ses-1_run-1", "sub-01_ses-1_run-1"),
    ("sub-004", "sub-004/t1mri/run-1_acq-mp_ses-V1", "sub-004_ses-V1_acq-mp_run-1"),
    ("sub-01", "sub-01/ses-1/run-1/ana-2/folds/3.1/Lsub-01.arg", "sub-01_ses-1_run-1_ana-2"),
    ("sub-01", "sub-01/ses-1/run-1/ana-3/folds/3.1/Lsub-01.arg", "sub-01_ses-1_run-1_ana-3"),
    ("sub-01", "sub-01/ses-1/ana-2", "sub-01_ses-1_ana-2"),
    ("sub-01", "sub-01/t1mri/ses-1_ana-2", "sub-01_ses-1_ana-2"),
    ("sub-01", "sub-01/t1mri/ses-1_banana-2", "sub-01_ses-1"),
    ("sub-01", "sub-01/ses-1/banana-2/folds", "sub-01_ses-1"),
    ("sub-01", "ana-2/sub-01", "sub-01_ana-2"),
    ("sub-01", "sub-01/t1mri/xses-1", "sub-01_ses-1"),
    ("sub-01", "sub-01/ses-1/ana-2/ses-9_ana-8", "sub-01_ses-1_ana-2"),
    ("sub-01", "sub-01/ses-1/acq-mp/run-2/ana-1", "sub-01_ses-1_acq-mp_run-2_ana-1"),
]
_CASE_IDS = [path for _, path, _ in _CORTICAL_TILES_KEYS]
# A classic graph in a t1mri acquisition folder: the cortical_tiles checkout keys it by more than the subject once the
# gitlink is bumped to the classic acquisition key.
_CLASSIC_ACQUISITION_GRAPH = "sub-01/t1mri/3TV0/default_analysis/folds/3.1/Lsub-01.arg"
_PATHS = st.text(alphabet="sesacqrun-_/V1ab", max_size=40)
# The ses/acq/run rule ScanId kept before ana: unanchored, first match each, in this order. Test oracle only.
_SES_ACQ_RUN = tuple(re.compile(rf"{part}-[^_/]+") for part in ("ses", "acq", "run"))


def _ses_acq_run_key(subject, path):
    """Subject plus the first ses-, acq- and run- match of path, the rule of the keys without ana."""
    return "_".join([subject, *(match[0] for match in (p.search(path) for p in _SES_ACQ_RUN) if match)])


# --- user rule (stakeholder) ---


def test_two_analyses_of_one_session_get_different_scan_ids():
    """REQ-ARGDISC-BDRABCZUK-52734479E227: ana-2 and ana-3 of one session are two scans."""
    first = scan_key("sub-01", "sub-01/ses-1/run-1/ana-2/folds/3.1/Lsub-01.arg", True)
    second = scan_key("sub-01", "sub-01/ses-1/run-1/ana-3/folds/3.1/Lsub-01.arg", True)
    assert first != second


def test_two_runs_of_one_session_get_different_scan_ids():
    """REQ-ARGDISC-BDRABCZUK-52734479E227: run-1 and run-2 of one session are two scans."""
    first = scan_key("sub-01", "sub-01/ses-1/run-1/ana-1/folds/3.1/Lsub-01.arg", True)
    second = scan_key("sub-01", "sub-01/ses-1/run-2/ana-1/folds/3.1/Lsub-01.arg", True)
    assert first != second


# --- the rule (system) ---


def test_scan_key_parts_named_set():
    """REQ-ARGDISC-BDRABCZUK-0CD91EC76B28: the one named set later Tasks import, in key order."""
    assert SCAN_KEY_PARTS == ("ses", "acq", "run", "ana")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("sub-01/ses-1/acq-mp/run-2/ana-1", "sub-01_ses-1_acq-mp_run-2_ana-1"),
        ("sub-01/ana-1/run-2/acq-mp/ses-1", "sub-01_ses-1_acq-mp_run-2_ana-1"),
        ("sub-01/ses-1/ana-2", "sub-01_ses-1_ana-2"),
        ("sub-01/ses-1/ana-2/ses-9_ana-8", "sub-01_ses-1_ana-2"),
        ("sub-01/t1mri/default_acquisition", "sub-01"),
    ],
    ids=["path_order", "reverse_path_order", "missing_parts_skipped", "first_match_counts", "no_entity"],
)
def test_bids_scan_key_orders_parts_ses_acq_run_ana(path, expected):
    """REQ-ARGDISC-BDRABCZUK-47337DF19EEE: first match of each part, in ses, acq, run, ana order."""
    assert scan_key("sub-01", path, True) == expected


@given(path=_PATHS)
def test_bids_scan_key_without_ana_keeps_the_ses_acq_run_rule(path):
    """REQ-ARGDISC-BDRABCZUK-47337DF19EEE: a path without ana- keeps its key byte for byte."""
    assume("ana-" not in path)
    assert scan_key("sub-01", path, True) == _ses_acq_run_key("sub-01", path)


@pytest.mark.parametrize(
    "path",
    ["sub-01/t1mri/ses-1_banana-2", "sub-01/ses-1/banana-2/folds", "sub-01/ses-1/xana-2"],
    ids=["after_a_letter_in_a_folder_name", "inside_a_folder_name", "after_x"],
)
def test_ana_inside_a_word_is_no_entity(path):
    """REQ-ARGDISC-BDRABCZUK-EC3426D64FE6: ana- right after a letter is part of a word, not an entity."""
    assert scan_key("sub-01", path, True) == "sub-01_ses-1"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("ana-2/sub-01", "sub-01_ana-2"),
        ("sub-01/ses-1/ana-2", "sub-01_ses-1_ana-2"),
        ("sub-01/t1mri/ses-1_ana-2", "sub-01_ses-1_ana-2"),
    ],
    ids=["path_start", "after_slash", "after_underscore"],
)
def test_ana_at_path_start_is_an_entity(path, expected):
    """REQ-ARGDISC-BDRABCZUK-EC3426D64FE6: ana- at the path start or after '/' or '_' is an entity."""
    assert scan_key("sub-01", path, True) == expected


@pytest.mark.parametrize(
    "path",
    [
        "sub-01/ses-1/run-1/ana-2",
        "sub-01/t1mri/ses-1_run-1",
        "sub-01/t1mri/default_acquisition",
        _CLASSIC_ACQUISITION_GRAPH,
    ],
)
def test_scan_key_outside_bids_mode_equals_cortical_tiles_session_key(path):
    """REQ-ARGDISC-BDRABCZUK-8118E158F327: without BIDS mode, the session key of the cortical_tiles checkout."""
    assert session_key("sub-01", _CLASSIC_ACQUISITION_GRAPH, False) != "sub-01", (
        "the cortical_tiles checkout keys a classic acquisition graph by the subject alone: external/cortical_tiles "
        "is not bumped to the classic acquisition key (cortical_tiles TASK-ARGDISC-BDRABCZUK-603F3B14D076)"
    )
    expected = session_key("sub-01", path, False)
    assert scan_key("sub-01", path, False) == expected, f"scan key of {path}, cortical_tiles session key {expected!r}"


@pytest.mark.parametrize(("subject", "path", "expected"), _CORTICAL_TILES_KEYS, ids=_CASE_IDS)
def test_scan_key_equals_cortical_tiles_session_key(subject, path, expected):
    """REQ-ARGDISC-BDRABCZUK-51C05987B60A: crop keys and embedding row ids match."""
    assert scan_key(subject, path, True) == expected


# --- users of the rule ---


def test_scan_id_str_with_bids_ends_with_the_ana_entity():
    """REQ-STREAMING-BDRABCZUK-4119514ED003: an ana- entity of the acquisition folder ends the string."""
    assert str(ScanId("sub-01", "ses-1_ana-2", bids=True)) == "sub-01_ses-1_ana-2"


@pytest.mark.parametrize(
    ("acquisition", "expected"),
    [
        ("default_acquisition", "sub-01"),
        ("ses-1_run-1", "sub-01_ses-1_run-1"),
        ("run-1_acq-mp_ses-V1", "sub-01_ses-V1_acq-mp_run-1"),
        ("ses-1_banana-2", "sub-01_ses-1"),
    ],
)
def test_scan_id_str_with_bids_keeps_classic_ids(acquisition, expected):
    """REQ-STREAMING-BDRABCZUK-4119514ED003: the string is the scan key of subject and path_prefix."""
    scan = ScanId("sub-01", acquisition, bids=True)
    assert str(scan) == scan_key("sub-01", scan.path_prefix, True) == expected


def test_stage1_two_analyses_of_one_session_are_no_duplicate(tmp_path):
    """REQ-INPUTKIND-BDRABCZUK-D48C09798B28: two ana- values make two scans, both kept."""
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    _write_nifti(input_dir / "sub-01_ses-1_ana-1_T1w.nii.gz")
    _write_nifti(input_dir / "sub-01_ses-1_ana-2_T1w.nii.gz")
    _run_stage(input_dir, output_dir, extra_args=["--bids"])
    assert _qc_by_scan(output_dir) == {("sub-01", "ses-1_ana-1"): (1, ""), ("sub-01", "ses-1_ana-2"): (1, "")}


def test_stage1_one_analysis_in_two_entity_orders_is_a_duplicate(tmp_path):
    """REQ-INPUTKIND-BDRABCZUK-D48C09798B28: equal ses and ana in two orders is a duplicate; another ana is not."""
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    (input_dir / "a").mkdir(parents=True)
    output_dir.mkdir()
    _write_nifti(input_dir / "sub-01_ses-1_ana-1_T1w.nii.gz")
    _write_nifti(input_dir / "a" / "sub-01_ana-1_ses-1_T1w.nii.gz")
    _write_nifti(input_dir / "sub-01_ses-1_ana-2_T1w.nii.gz")
    _run_stage(input_dir, output_dir, extra_args=["--bids"])
    assert _qc_by_scan(output_dir) == {
        ("sub-01", "ses-1_ana-1"): (0, "duplicate_subject"),
        ("sub-01", "ana-1_ses-1"): (0, "duplicate_subject"),
        ("sub-01", "ses-1_ana-2"): (1, ""),
    }


def test_prune_crop_id_ends_with_the_ana_entity():
    """REQ-INPUTKIND-BDRABCZUK-26C15D7B6599: the crop id of a row holds its ana- entity."""
    qc_table = pd.DataFrame(
        {ID_COLUMN: ["sub-01", "sub-01"], ACQUISITION_COLUMN: ["ses-1_ana-1", "ses-1_ana-2"], QC_COLUMN: ["1", "0"]}
    )
    assert compute_kept_crop_ids(qc_table) == {"sub-01_ses-1_ana-1"}
