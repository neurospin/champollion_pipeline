"""Stage 2 reads the morphologist-cli Morphologist QC file <input>/qc/qc.tsv (TASK-ARGDISC-BDRABCZUK-06695FC08E7A).

User answers of 2026-12-02 13:55: one file at <input>/qc/qc.tsv; a failed row names one sub/ses/run/ana scan (BIDS scan
ids of TASK-ARGDISC-BDRABCZUK-0223919E520E); the reason is morphologist_failed; no file gives no reason; an unreadable
file gives an ERROR and qc 0 with invalid_morphologist_qc_file on every row; a Morphologist failure writes crop_qc.tsv
and ends with status 3, like a skeleton reason.

- REQ-ARGDISC-BDRABCZUK-21A99467F680: in BIDS mode a morphologist_failed reason makes crop_qc.tsv.
- REQ-ARGDISC-BDRABCZUK-D0EB51DD87E3: the crop step drops that scan and keeps its passing sibling (scan rows of
  TASK-ARGDISC-BDRABCZUK-2360E6CCB5C3, which supersede the subject folder rows of REQ-ARGDISC-BDRABCZUK-130C389843AF).
- REQ-PRECHECK-BDRABCZUK-A65F4DDD9AD5: outside BIDS mode, so does a morphologist_failed reason (follows F350FB5591BD).
- REQ-ARGDISC-BDRABCZUK-1A4E8DDF0C14: a morphologist_failed reason ends the run with status 3.
- REQ-ARGDISC-BDRABCZUK-FB5A80EA2E1E: no qc/qc.tsv, no morphologist_failed reason.
- REQ-ARGDISC-BDRABCZUK-ED4DD55D3B2D: a qc/qc.tsv that cannot be read as UTF-8 text fails each row.
- REQ-ARGDISC-BDRABCZUK-2450FA343772: that file gets one ERROR record naming its path.

User answer of 2026-12-02 14:18 (Q2', the morphologist-6.0 format): columns participant_id, bids and morpho_qc;
morpho_qc Bad fails, OK and Warning pass; a row matches the scans of participant_id whose ses-, acq- and run- entities
equal those of the bids cell (ana- and sul- ignored); a row with a sul- entity wins over the rows without one.

- REQ-ARGDISC-BDRABCZUK-A5AD561BFE3A: in BIDS mode a matching Bad row fails its scan.
- REQ-ARGDISC-BDRABCZUK-11FC2EF8A691: outside BIDS mode a Bad row of the scan read fails the subject row.
- REQ-ARGDISC-BDRABCZUK-06411A038B6D: a row matches by participant_id and the ses-, acq- and run- entities.
- REQ-ARGDISC-BDRABCZUK-4E46875B2610: the labelled (sul-) row wins.
- REQ-ARGDISC-BDRABCZUK-7A2E1A39F9B9: in BIDS mode no matching Bad row, no morphologist_failed reason.
- REQ-ARGDISC-BDRABCZUK-26BF29A11C24: outside BIDS mode the same for the scan read.
- REQ-ARGDISC-BDRABCZUK-46F8ED51417D: one WARNING per subject folder absent from the file.
- REQ-ARGDISC-BDRABCZUK-57AD290D97C0: a file missing a required column fails each row.
- REQ-ARGDISC-BDRABCZUK-5F341CF08893: that file gets one ERROR record naming its path.

The crop-trigger tests put the morphologist_failed reason into the rows RunCorticalTiles._fetch_input_qc_rows returns.
The reader tests lay a synthetic qc/qc.tsv (no row taken from any real dataset). The BIDS reader tests read the
per-scan input_qc.tsv rows of TASK-ARGDISC-BDRABCZUK-0223919E520E. Synthetic trees of names only; the crop subprocess
is mocked, no image is read.
"""

import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from cortical_tiles.brainvisa.utils.crop_subjects import qc_removed_subjects

from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.stage2_layout import (  # noqa: F401 - _stub_whole_brain_functions is an autouse fixture
    GRAPH_DIR,
    _stub_whole_brain_functions,  # noqa: V103 - autouse fixture
    add_graphs,
)
from tests.test_run_cortical_tiles_graph_discovery import CropRun, _output, _parsed, _run
from tests.test_run_cortical_tiles_input_qc_scans import _cortical_tiles_key
from tests.test_run_cortical_tiles_scans import _add_scan, _key

pytestmark = pytest.mark.unit  # noqa: V107

FAILED = "morphologist_failed"
INVALID = "invalid_morphologist_qc_file"
BIDS_OPTION = "--bids"
PATH_TO_GRAPH_OPTION = "--path_to_graph"
SUBJECTS = ("sub-01", "sub-02")
SCAN_1 = ("ses-1", "run-0", "ana-0")
SCAN_2 = ("ses-2", "run-0", "ana-0")
UNDECODABLE = b"participant_id\t\xff\xfe\xfd\nsub-01\t\xc3\x28\n"  # bytes that are not UTF-8
QC_COLUMNS = ("participant_id", "bids", "morpho_qc")
SCAN_ACQ = ("ses-3", "run-0", "ana-0")  # laid by _add_acq_scan: its graph names hold the entity acq-x
SIDES = ("L", "R")


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage2_skeletons(monkeypatch):
    """No skeleton reason in these runs: overrides the conftest fixture of the same name, whose skeleton files a BIDS
    scan would not see as its own."""
    monkeypatch.setattr(
        "champollion_pipeline.run_cortical_tiles_inputs.compute_skeleton_reasons", lambda *_args, **_kwargs: []
    )


def _classic_input(tmp_path: Path) -> Path:
    """A stage 2 input outside BIDS mode: SUBJECTS, each with a graph per hemisphere in GRAPH_DIR."""
    input_dir = tmp_path / "input"
    for subject in SUBJECTS:
        add_graphs(input_dir, subject, GRAPH_DIR)
    return input_dir


def _bids_input(tmp_path: Path, scans: dict[str, tuple[tuple[str, str, str], ...]]) -> Path:
    """A morphologist-bids stage 2 input: for each subject its scans, a graph per hemisphere each."""
    input_dir = tmp_path / "input"
    for subject, subject_scans in scans.items():
        for scan in subject_scans:
            _add_scan(input_dir, subject, scan)
    return input_dir


def _classic_script(tmp_path: Path, input_dir: Path) -> RunCorticalTiles:
    return _parsed(input_dir, _output(tmp_path), PATH_TO_GRAPH_OPTION, GRAPH_DIR)


def _bids_script(tmp_path: Path, input_dir: Path) -> RunCorticalTiles:
    return _parsed(input_dir, _output(tmp_path), BIDS_OPTION)


def _reasons(row: dict) -> list[str]:
    """The reasons of an input_qc.tsv row."""
    return [reason for reason in str(row["reason"] or "").split(";") if reason]


def _run_with_failed_rows(script: RunCorticalTiles, failed_ids: set[str]) -> CropRun:
    """Run ``script`` with the input_qc.tsv rows of ``failed_ids`` given qc 0 and the reason morphologist_failed."""
    fetch_rows = script._fetch_input_qc_rows

    def fetch_with_failures(*args, **kwargs):
        rows = fetch_rows(*args, **kwargs)
        ids = {str(row["participant_id"]) for row in rows}
        assert failed_ids <= ids, f"no input_qc.tsv row for {sorted(failed_ids - ids)}: rows {sorted(ids)}"
        for row in rows:
            if str(row["participant_id"]) in failed_ids:
                row["qc"], row["reason"] = 0, ";".join([*_reasons(row), FAILED])
        return rows

    with patch.object(script, "_fetch_input_qc_rows", side_effect=fetch_with_failures):
        return _run(script)


def _derivatives(script: RunCorticalTiles) -> Path:
    return Path(script.args.output) / DERIVATIVES_FOLDER


def _crop_qc_rows(script: RunCorticalTiles) -> list[tuple[str, int]]:
    """The sorted (participant_id, qc) pairs of the crop_qc.tsv of the run of ``script``."""
    path = _derivatives(script) / "crop_qc.tsv"
    assert path.is_file(), f"{path} was not written"
    return sorted((str(row["participant_id"]), row["qc"]) for row in read_qc_tsv(path))


def _input_qc_rows(script: RunCorticalTiles) -> dict[str, dict]:
    """The input_qc.tsv rows of the run of ``script``, by participant_id."""
    return {str(row["participant_id"]): row for row in read_qc_tsv(_derivatives(script) / "input_qc.tsv")}


def _lay_qc_file(input_dir: Path, content: str) -> Path:
    """Lay <input>/qc/qc.tsv: UNDECODABLE bytes, or a directory standing where the file is read."""
    path = input_dir / "qc" / "qc.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if content == "directory":
        path.mkdir()
    else:
        path.write_bytes(UNDECODABLE)
    return path


# ====================== crop_qc.tsv and status 3 on a morphologist_failed reason ======================


def test_morphologist_failed_row_makes_crop_qc(tmp_path: Path) -> None:
    """REQ-PRECHECK-BDRABCZUK-A65F4DDD9AD5: outside BIDS mode crop_qc.tsv holds the qc 1 rows, sub-02 alone."""
    script = _classic_script(tmp_path, _classic_input(tmp_path))

    _run_with_failed_rows(script, {"sub-01"})

    assert _crop_qc_rows(script) == [("sub-02", 1)]


def test_morphologist_failed_ends_partial(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-1A4E8DDF0C14: a run that would return 0 returns 3."""
    script = _classic_script(tmp_path, _classic_input(tmp_path))

    run = _run_with_failed_rows(script, {"sub-01"})

    assert run.status == 3


def test_bids_morphologist_failed_scan_makes_crop_qc(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-21A99467F680: the second scan of sub-01 failed Morphologist; no skeleton reason, no
    --sk_qc_path file."""
    input_dir = _bids_input(tmp_path, {"sub-01": (SCAN_1, SCAN_2), "sub-02": (SCAN_1,)})
    script = _bids_script(tmp_path, input_dir)

    _run_with_failed_rows(script, {_key(input_dir, "sub-01", *SCAN_2)})

    assert (_derivatives(script) / "crop_qc.tsv").is_file()


def test_bids_crop_qc_keeps_the_passing_sibling_scan(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-21A99467F680 with REQ-ARGDISC-BDRABCZUK-D0EB51DD87E3: the second scan of sub-01 and the
    only scan of sub-02 failed Morphologist; the QC filter of cortical_tiles generate_crops, given the run's
    crop_qc.tsv, removes those two scans and keeps the passing first scan of sub-01 and the scan of sub-03."""
    scans = {"sub-01": (SCAN_1, SCAN_2), "sub-02": (SCAN_1,), "sub-03": (SCAN_1,)}
    input_dir = _bids_input(tmp_path, scans)
    script = _bids_script(tmp_path, input_dir)

    _run_with_failed_rows(script, {_key(input_dir, "sub-01", *SCAN_2), _key(input_dir, "sub-02", *SCAN_1)})

    keys = {
        (subject, scan): _cortical_tiles_key(input_dir, subject, scan) for subject in scans for scan in scans[subject]
    }
    crop_qc = _derivatives(script) / "crop_qc.tsv"
    assert crop_qc.is_file(), f"{crop_qc} was not written"
    removed = qc_removed_subjects(str(crop_qc), sorted(keys.values()))
    assert removed == {keys["sub-01", SCAN_2], keys["sub-02", SCAN_1]}, removed


def test_bids_morphologist_failed_ends_partial(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-1A4E8DDF0C14 in BIDS mode."""
    input_dir = _bids_input(tmp_path, {"sub-01": (SCAN_1, SCAN_2), "sub-02": (SCAN_1,)})
    script = _bids_script(tmp_path, input_dir)

    run = _run_with_failed_rows(script, {_key(input_dir, "sub-01", *SCAN_2)})

    assert run.status == 3


# ====================== Reading <input>/qc/qc.tsv ======================


@pytest.mark.parametrize("mode", ["classic", "bids"])
def test_no_morphologist_qc_file_gives_no_reason(tmp_path: Path, mode: str) -> None:
    """REQ-ARGDISC-BDRABCZUK-FB5A80EA2E1E: an input with no qc folder runs as before."""
    if mode == "classic":
        script = _classic_script(tmp_path, _classic_input(tmp_path))
    else:
        script = _bids_script(tmp_path, _bids_input(tmp_path, {"sub-01": (SCAN_1, SCAN_2), "sub-02": (SCAN_1,)}))

    _run(script)

    rows = _input_qc_rows(script)
    assert rows
    assert [key for key, row in rows.items() if {FAILED, INVALID} & set(_reasons(row))] == []


@pytest.mark.parametrize("content", ["undecodable", "directory"])
def test_unreadable_morphologist_qc_file_fails_each_row(tmp_path: Path, content: str) -> None:
    """REQ-ARGDISC-BDRABCZUK-ED4DD55D3B2D: bytes that are not UTF-8, or a path the system cannot read as a file."""
    input_dir = _classic_input(tmp_path)
    _lay_qc_file(input_dir, content)
    script = _classic_script(tmp_path, input_dir)

    _run(script)

    rows = _input_qc_rows(script)
    assert sorted(rows) == list(SUBJECTS)
    assert {key: (row["qc"], INVALID in _reasons(row)) for key, row in rows.items()} == dict.fromkeys(
        SUBJECTS, (0, True)
    )


def test_unreadable_morphologist_qc_file_logs_one_error(tmp_path: Path, pipeline_caplog) -> None:
    """REQ-ARGDISC-BDRABCZUK-2450FA343772: one ERROR record names the qc/qc.tsv path."""
    input_dir = _classic_input(tmp_path)
    qc_file = _lay_qc_file(input_dir, "undecodable")
    script = _classic_script(tmp_path, input_dir)

    _run(script)

    naming = [
        record
        for record in pipeline_caplog.records
        if record.levelno == logging.ERROR and str(qc_file) in record.getMessage()
    ]
    assert len(naming) == 1, [record.getMessage() for record in pipeline_caplog.records]


# ====================== The morphologist-6.0 qc/qc.tsv: Bad rows, matching, labelled rows ======================


def _write_qc_file(input_dir: Path, rows: list[tuple[str, ...]], columns: tuple[str, ...] = QC_COLUMNS) -> Path:
    """Write the synthetic <input>/qc/qc.tsv: a header of ``columns``, then ``rows``, tab-separated."""
    path = input_dir / "qc" / "qc.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("\t".join(row) + "\n" for row in (columns, *rows)), encoding="utf-8")
    return path


def _add_acq_scan(input_dir: Path, subject: str) -> None:
    """The SCAN_ACQ scan of ``subject``: an unlabelled graph per hemisphere whose name holds acq-x."""
    session, run, analysis = SCAN_ACQ
    folds = input_dir / subject / session / run / analysis / "folds" / "3.1"
    folds.mkdir(parents=True)
    for side in SIDES:
        graph = folds / f"{subject}_{session}_acq-x_{run}_hemi-{side}.arg"
        graph.touch()
        graph.with_suffix(".data").mkdir()


def _outcomes(script: RunCorticalTiles, keys: list[str]) -> dict[str, tuple[object, bool]]:
    """For each input_qc.tsv row of ``keys``: its qc and whether it holds the reason morphologist_failed."""
    rows = _input_qc_rows(script)
    missing = sorted(set(keys) - set(rows))
    assert not missing, f"no input_qc.tsv row for {missing}: rows {sorted(rows)}"
    return {key: (rows[key]["qc"], FAILED in _reasons(rows[key])) for key in keys}


def _expected(keys: list[str], failed: set[str]) -> dict[str, tuple[int, bool]]:
    """qc 0 with morphologist_failed for the ``failed`` keys, qc 1 without it for the others."""
    return {key: ((0, True) if key in failed else (1, False)) for key in keys}


def _scan_tree(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """sub-01 with SCAN_1, SCAN_2 and SCAN_ACQ, sub-02 with SCAN_1; the pipeline scan key of each, by a short name."""
    input_dir = _bids_input(tmp_path, {"sub-01": (SCAN_1, SCAN_2), "sub-02": (SCAN_1,)})
    _add_acq_scan(input_dir, "sub-01")
    keys = {
        "01/ses-1": _key(input_dir, "sub-01", *SCAN_1),
        "01/ses-2": _key(input_dir, "sub-01", *SCAN_2),
        "01/ses-3-acq": _key(input_dir, "sub-01", *SCAN_ACQ),
        "02/ses-1": _key(input_dir, "sub-02", *SCAN_1),
    }
    return input_dir, keys


def _labelled_input(tmp_path: Path, scans: dict[str, tuple[tuple[str, str, str], ...]]) -> Path:
    """Like _bids_input, each scan also holding a labelled graph per hemisphere (no unlabelled-graph WARNING)."""
    input_dir = tmp_path / "input"
    for subject, subject_scans in scans.items():
        for scan in subject_scans:
            _add_scan(input_dir, subject, scan, labelled=True)
    return input_dir


def _read_scan_script(tmp_path: Path, input_dir: Path) -> RunCorticalTiles:
    """Outside BIDS mode, without --path_to_graph: graph discovery lists, per subject, the graphs of its first scan in
    natural path order (REQ-ARGDISC-BDRABCZUK-4D0B8D27B9A6), SCAN_1 here."""
    return _parsed(input_dir, _output(tmp_path))


def test_bids_bad_row_fails_its_scan(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-A5AD561BFE3A: the Bad row of sub-01 ses-2 fails that scan alone."""
    input_dir, keys = _scan_tree(tmp_path)
    _write_qc_file(
        input_dir,
        [("sub-01", "ses-1_run-0", "OK"), ("sub-01", "ses-2_run-0", "Bad"), ("sub-02", "ses-1_run-0", "OK")],
    )
    script = _bids_script(tmp_path, input_dir)

    _run(script)

    assert _outcomes(script, list(keys.values())) == _expected(list(keys.values()), {keys["01/ses-2"]})


@pytest.mark.parametrize(
    ("participant", "bids_cell", "failed"),
    [
        ("sub-01", "ses-2_run-0", ["01/ses-2"]),
        ("sub-01", "ses-2_run-0_ana-7", ["01/ses-2"]),  # ana- ignored
        ("sub-01", "ses-2_run-0_sul-0", ["01/ses-2"]),  # sul- ignored when matching
        ("sub-01", "ses-3_acq-x_run-0", ["01/ses-3-acq"]),
        ("sub-01", "ses-3_run-0", []),  # the scan has acq-x, the cell none
        ("sub-01", "ses-2_acq-x_run-0", []),  # the cell has acq-x, the scan none
        ("sub-01", "ses-2_run-1", []),
        ("sub-01", "ses-2", []),  # the scan has run-0, the cell none
        ("sub-02", "ses-1_run-0", ["02/ses-1"]),  # participant_id names the subject
    ],
)
def test_row_matches_scans_by_ses_acq_run(tmp_path: Path, participant: str, bids_cell: str, failed: list[str]) -> None:
    """REQ-ARGDISC-BDRABCZUK-06411A038B6D: one Bad row; the scans it matches fail, the others pass."""
    input_dir, keys = _scan_tree(tmp_path)
    _write_qc_file(input_dir, [(participant, bids_cell, "Bad")])
    script = _bids_script(tmp_path, input_dir)

    _run(script)

    assert _outcomes(script, list(keys.values())) == _expected(list(keys.values()), {keys[name] for name in failed})


@pytest.mark.parametrize(
    ("unlabelled", "labelled", "is_failed"),
    [("Bad", "OK", False), ("Bad", "Warning", False), ("OK", "Bad", True)],
)
def test_labelled_row_wins(tmp_path: Path, unlabelled: str, labelled: str, is_failed: bool) -> None:
    """REQ-ARGDISC-BDRABCZUK-4E46875B2610: sub-01 ses-1 has an unlabelled and a labelled row; sub-02 ses-1 only an
    unlabelled Bad row, which fails it."""
    input_dir, keys = _scan_tree(tmp_path)
    _write_qc_file(
        input_dir,
        [
            ("sub-01", "ses-1_run-0", unlabelled),
            ("sub-01", "ses-1_run-0_sul-0", labelled),
            ("sub-02", "ses-1_run-0", "Bad"),
        ],
    )
    script = _bids_script(tmp_path, input_dir)

    _run(script)

    checked = [keys["01/ses-1"], keys["02/ses-1"]]
    failed = {keys["02/ses-1"], *([keys["01/ses-1"]] if is_failed else [])}
    assert _outcomes(script, checked) == _expected(checked, failed)


@pytest.mark.parametrize("bad_label", ["sul-0", "sul-1"])
def test_any_bad_labelled_row_fails_its_scan(tmp_path: Path, bad_label: str) -> None:
    """REQ-ARGDISC-BDRABCZUK-4E46875B2610 with REQ-ARGDISC-BDRABCZUK-A5AD561BFE3A: sub-01 ses-1 has an unlabelled OK row
    and two labelled rows, one of them Bad; the Bad labelled row fails the scan, whichever label it holds. sub-01 ses-2
    has only OK rows and passes."""
    input_dir, keys = _scan_tree(tmp_path)
    labelled = [
        ("sub-01", f"ses-1_run-0_{label}", "Bad" if label == bad_label else "OK") for label in ("sul-0", "sul-1")
    ]
    _write_qc_file(
        input_dir,
        [
            ("sub-01", "ses-1_run-0", "OK"),
            *labelled,
            ("sub-01", "ses-2_run-0", "OK"),
            ("sub-01", "ses-2_run-0_sul-0", "OK"),
            ("sub-02", "ses-1_run-0", "OK"),
        ],
    )
    script = _bids_script(tmp_path, input_dir)

    _run(script)

    checked = [keys["01/ses-1"], keys["01/ses-2"], keys["02/ses-1"]]
    assert _outcomes(script, checked) == _expected(checked, {keys["01/ses-1"]})


@pytest.mark.parametrize(
    "sub_01_rows",
    [
        [("sub-01", "ses-1_run-0", "OK")],
        [("sub-01", "ses-1_run-0", "Warning")],
        [("sub-01", "ses-1_run-0_sul-0", "Warning")],
        [],  # sub-01 absent from the file
    ],
    ids=["ok", "warning", "labelled-warning", "absent"],
)
def test_bids_no_bad_row_gives_no_reason(tmp_path: Path, sub_01_rows: list[tuple[str, str, str]]) -> None:
    """REQ-ARGDISC-BDRABCZUK-7A2E1A39F9B9: no Bad row matches the sub-01 scans; the Bad row of sub-02 fails its scan."""
    input_dir, keys = _scan_tree(tmp_path)
    _write_qc_file(input_dir, [*sub_01_rows, ("sub-02", "ses-1_run-0", "Bad")])
    script = _bids_script(tmp_path, input_dir)

    _run(script)

    assert _outcomes(script, list(keys.values())) == _expected(list(keys.values()), {keys["02/ses-1"]})


def test_bad_row_of_the_read_scan_fails_the_subject(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-11FC2EF8A691: outside BIDS mode stage 2 reads SCAN_1; its Bad row fails sub-01."""
    input_dir = _labelled_input(tmp_path, {"sub-01": (SCAN_1, SCAN_2), "sub-02": (SCAN_1,)})
    _write_qc_file(input_dir, [("sub-01", "ses-1_run-0", "Bad"), ("sub-02", "ses-1_run-0", "OK")])
    script = _read_scan_script(tmp_path, input_dir)

    _run(script)

    assert _outcomes(script, list(SUBJECTS)) == _expected(list(SUBJECTS), {"sub-01"})


def test_bad_row_of_an_unread_scan_gives_no_reason(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-26BF29A11C24: the Bad row of sub-01 ses-2, a scan stage 2 does not read, leaves sub-01
    without the reason; the Bad row of the sub-02 scan read fails sub-02."""
    input_dir = _labelled_input(tmp_path, {"sub-01": (SCAN_1, SCAN_2), "sub-02": (SCAN_1,)})
    _write_qc_file(
        input_dir,
        [("sub-01", "ses-1_run-0", "OK"), ("sub-01", "ses-2_run-0", "Bad"), ("sub-02", "ses-1_run-0", "Bad")],
    )
    script = _read_scan_script(tmp_path, input_dir)

    _run(script)

    assert _outcomes(script, list(SUBJECTS)) == _expected(list(SUBJECTS), {"sub-02"})


def test_subject_absent_from_qc_file_gets_no_reason(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-26BF29A11C24: sub-01, absent from the file, keeps qc 1; sub-02's Bad row fails it."""
    input_dir = _labelled_input(tmp_path, {"sub-01": (SCAN_1,), "sub-02": (SCAN_1,)})
    _write_qc_file(input_dir, [("sub-02", "ses-1_run-0", "Bad")])
    script = _read_scan_script(tmp_path, input_dir)

    _run(script)

    assert _outcomes(script, list(SUBJECTS)) == _expected(list(SUBJECTS), {"sub-02"})


@pytest.mark.parametrize("mode", ["classic", "bids"])
def test_subject_absent_from_qc_file_logs_one_warning(tmp_path: Path, pipeline_caplog, mode: str) -> None:
    """REQ-ARGDISC-BDRABCZUK-46F8ED51417D: one WARNING names sub-02, absent from the file; none names sub-01."""
    input_dir = _labelled_input(tmp_path, {"sub-01": (SCAN_1,), "sub-02": (SCAN_1,)})
    _write_qc_file(input_dir, [("sub-01", "ses-1_run-0", "OK")])
    script = _read_scan_script(tmp_path, input_dir) if mode == "classic" else _bids_script(tmp_path, input_dir)

    _run(script)

    warnings = [record.getMessage() for record in pipeline_caplog.records if record.levelno == logging.WARNING]
    assert len([message for message in warnings if "sub-02" in message]) == 1, warnings
    assert [message for message in warnings if "sub-01" in message] == [], warnings


@pytest.mark.parametrize("missing", QC_COLUMNS)
def test_qc_file_missing_a_column_fails_each_row(tmp_path: Path, missing: str) -> None:
    """REQ-ARGDISC-BDRABCZUK-57AD290D97C0: a UTF-8 qc/qc.tsv without one of the three columns."""
    input_dir = _classic_input(tmp_path)
    columns = tuple(column for column in QC_COLUMNS if column != missing)
    _write_qc_file(input_dir, [("sub-01", "OK"), ("sub-02", "OK")], columns)
    script = _classic_script(tmp_path, input_dir)

    _run(script)

    rows = _input_qc_rows(script)
    assert sorted(rows) == list(SUBJECTS)
    assert {key: (row["qc"], INVALID in _reasons(row)) for key, row in rows.items()} == dict.fromkeys(
        SUBJECTS, (0, True)
    )


@pytest.mark.parametrize("missing", QC_COLUMNS)
def test_qc_file_missing_a_column_logs_one_error(tmp_path: Path, pipeline_caplog, missing: str) -> None:
    """REQ-ARGDISC-BDRABCZUK-5F341CF08893: one ERROR record names the qc/qc.tsv path."""
    input_dir = _classic_input(tmp_path)
    columns = tuple(column for column in QC_COLUMNS if column != missing)
    qc_file = _write_qc_file(input_dir, [("sub-01", "OK"), ("sub-02", "OK")], columns)
    script = _classic_script(tmp_path, input_dir)

    _run(script)

    naming = [
        record
        for record in pipeline_caplog.records
        if record.levelno == logging.ERROR and str(qc_file) in record.getMessage()
    ]
    assert len(naming) == 1, [record.getMessage() for record in pipeline_caplog.records]
