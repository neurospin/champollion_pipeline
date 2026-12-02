"""Stage 2 input_qc.tsv holds one row per scan (TASK-ARGDISC-BDRABCZUK-0223919E520E).

User answer of 2026-11-27: each sub/ses/run/ana scan has its own crops and embedding row, so its input QC row is per
scan, the scan's scan_key as participant_id. User answers of 2026-12-02: each scan row reads its own skeleton (Q1); a
BIDS run with --path_to_graph has per-scan rows too (Q2); --sk_qc_path keys are subject ids and scan ids, a scan-id
row applying to that scan only and winning over the subject row (Q3).

- REQ-ARGDISC-BDRABCZUK-D6C5B92AE646: in BIDS mode, one row per distinct scan_key, that key as participant_id.
- REQ-ARGDISC-BDRABCZUK-E0B5F86E6128: a subject folder without graph keeps one row under its folder name.
- REQ-ARGDISC-BDRABCZUK-653CF82335EC: missing_graph_<side> is read per scan.
- REQ-ARGDISC-BDRABCZUK-EF50F692D32A, -5A6B91B8C070, -8C6B0F9D09AB: the same three with --path_to_graph.
- REQ-ARGDISC-BDRABCZUK-870C19796608, -0179125EB0E3: missing_skeleton_<side> and unusable_skeleton_<side> per scan.
- REQ-ARGDISC-BDRABCZUK-CECDCDF7445D: the --sk_qc_path row holding the row's participant_id matches first.
- REQ-ARGDISC-BDRABCZUK-81DA6756472F: else the row holding the scan's subject folder name matches.
- REQ-ARGDISC-BDRABCZUK-39241DB68E73: a matching qc 0 gives excluded_by_sk_qc.
- REQ-ARGDISC-BDRABCZUK-97DB00061CD3: no matching row gives not_in_sk_qc_file.
- REQ-ARGDISC-BDRABCZUK-5E3FD373EC15: a matching qc 1 lets a scan passing the other checks pass.
- REQ-ARGDISC-BDRABCZUK-31CAAA8E05E3: a file id naming a subject folder or a scan gets no no_subject_folder row.
- REQ-NTUI-BDRABCZUK-A115D2C2450E: a file id naming no subject folder and no scan gets a no_subject_folder row.

User answer of 2026-12-02 12:00: a --sk_qc_path file holding a scan-id row makes stage 2 write its own crop_qc.tsv,
and hand that file to cortical_tiles.

- REQ-ARGDISC-BDRABCZUK-B5C63137420B: in BIDS mode a skeleton reason makes crop_qc.tsv.
- REQ-ARGDISC-BDRABCZUK-34319098B888: in BIDS mode a scan-id --sk_qc_path row makes crop_qc.tsv.
- REQ-ARGDISC-BDRABCZUK-C1A43F5C6EA5: in BIDS mode neither trigger makes no crop_qc.tsv.

User answer of 2026-12-02 15:10 (TASK-ARGDISC-BDRABCZUK-2360E6CCB5C3): crop_qc.tsv holds one row per scan, keyed by the
cortical_tiles scan key; this supersedes the subject folder rows of REQ-ARGDISC-BDRABCZUK-4EEAA0EAF370 and
REQ-ARGDISC-BDRABCZUK-130C389843AF.

- REQ-ARGDISC-BDRABCZUK-890D30E22C3C: the BIDS crop_qc.tsv rows are the scans, the cortical_tiles scan key as
  participant_id (more cases in test_run_cortical_tiles_crop_qc_scan_rows).

Synthetic trees of names only (morphologist-bids layout); the crop subprocess is mocked and aims.read is stubbed, so no
data is read.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from cortical_tiles.brainvisa.utils.skip_list import session_key

from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.stage2_skeletons import SIDES, SKELETON_VOXEL, skeleton_volume
from tests.test_run_cortical_tiles_graph_discovery import _option_value, _output, _parsed, _run
from tests.test_run_cortical_tiles_scans import _add_scan, _graphs_below, _key

pytestmark = pytest.mark.unit  # noqa: V107

BIDS_OPTION = "--bids"
SK_QC_OPTION = "--sk_qc_path"
PATH_TO_GRAPH_OPTION = "--path_to_graph"
SCAN_1 = ("ses-1", "run-0", "ana-0")
SCAN_2 = ("ses-2", "run-0", "ana-0")
NO_SKELETON_SUBJECT = "sub-09"  # laid with no skeleton (a skeleton reason makes crop_qc.tsv)
EMPTY_MARK = "_empty"  # a skeleton whose name holds it reads as a volume of zeros
CLI_SKELETON = "{prefix}{mark}_hemi-{side}_skeleton.nii.gz"  # morphologist-cli skeleton name
PATH_TO_GRAPH = "*/anat/graph"  # legacy route: one folder per session, classic L/R graph names
SESSION_KEYS = ("sub-01_ses-1", "sub-01_ses-2")  # scan_key of sub-01/ses-1/anat/graph and of sub-01/ses-2/anat/graph


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage2_skeletons(monkeypatch):
    """Run the real skeleton check on the skeletons each test lays: aims.read gives zeros for an EMPTY_MARK name."""
    module = sys.modules["champollion_pipeline.run_cortical_tiles"]
    write_input_qc = module.RunCorticalTiles._write_input_qc

    def read(path, *args, **kwargs):
        return skeleton_volume(0 if EMPTY_MARK in Path(str(path)).name else SKELETON_VOXEL)

    def write_input_qc_on_stubbed_read(script, *args, **kwargs):
        with patch.object(module.aims, "read", side_effect=read):
            return write_input_qc(script, *args, **kwargs)

    monkeypatch.setattr(module.RunCorticalTiles, "_write_input_qc", write_input_qc_on_stubbed_read)


def _add_skeletons(scan_dir: Path, prefix: str, empty: bool = False) -> None:
    """Both morphologist-cli skeletons of the scan folder ``scan_dir``, in its segmentation folder."""
    folder = scan_dir / "segmentation"
    folder.mkdir(parents=True, exist_ok=True)
    for side in SIDES:
        (folder / CLI_SKELETON.format(prefix=prefix, mark=EMPTY_MARK if empty else "", side=side)).touch()


def _add_bids_scan(subjects: Path, subject: str, scan: tuple[str, str, str], skeletons: str = "usable") -> None:
    """One morphologist-bids scan of ``subject`` with a graph per hemisphere; ``skeletons`` usable, empty or none."""
    _add_scan(subjects, subject, scan)
    if skeletons != "none":
        session, run, _ = scan
        _add_skeletons(subjects.joinpath(subject, *scan), f"{subject}_{session}_{run}", skeletons == "empty")


def _two_scan_subject(tmp_path: Path) -> Path:
    """A morphologist-bids subjects folder: sub-01 with the scans SCAN_1 and SCAN_2, graphs and skeletons each."""
    subjects = tmp_path / "subjects"
    _add_bids_scan(subjects, "sub-01", SCAN_1)
    _add_bids_scan(subjects, "sub-01", SCAN_2)
    return subjects


def _add_session_folder(subjects: Path, subject: str, session: str, sides: str = SIDES) -> None:
    """One <session>/anat folder of ``subject``: a classic <side><subject>.arg graph per side in graph/, skeletons."""
    graphs = subjects / subject / session / "anat" / "graph"
    graphs.mkdir(parents=True)
    for side in sides:
        graph = graphs / f"{side}{subject}.arg"
        graph.touch()
        graph.with_suffix(".data").mkdir()
    _add_skeletons(subjects / subject / session / "anat", f"{subject}_{session}")


def _sk_qc_file(tmp_path: Path, qc_by_id: dict[str, int]) -> Path:
    """A tab-separated --sk_qc_path file holding one row per id."""
    path = tmp_path / "sk_qc.tsv"
    lines = ["participant_id\tqc", *(f"{name}\t{qc}" for name, qc in qc_by_id.items())]
    path.write_text("\n".join(lines) + "\n")
    return path


def _bids_rows(subjects: Path, tmp_path: Path, *extra_args: str) -> dict[str, dict]:
    """input_qc.tsv rows, by participant_id, of a BIDS-mode stage 2 run on ``subjects`` (no --path_to_graph unless
    ``extra_args`` holds one)."""
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION, *extra_args))
    rows = read_qc_tsv(output_dir / DERIVATIVES_FOLDER / "input_qc.tsv")
    return {str(row["participant_id"]): row for row in rows}


def _scan_keys(subjects: Path, subject: str = "sub-01") -> list[str]:
    """The scan_key of SCAN_1 and of SCAN_2 of ``subject``."""
    return [_key(subjects, subject, *SCAN_1), _key(subjects, subject, *SCAN_2)]


def _reasons(row: dict) -> list[str]:
    """The reasons of an input_qc.tsv row."""
    return [reason for reason in str(row["reason"] or "").split(";") if reason]


def _cortical_tiles_key(subjects: Path, subject: str, scan: tuple[str, str, str]) -> str:
    """The scan key cortical_tiles gives the graphs of one scan folder of ``subject`` in BIDS mode."""
    keys = {session_key(subject, str(graph), True) for graph in _graphs_below(subjects, subject, *scan)}
    assert len(keys) == 1, keys
    return keys.pop()


def test_bids_input_qc_has_one_row_per_scan(tmp_path: Path) -> None:
    """sub-01 holding two scans: two rows, each with its scan_key as participant_id."""
    subjects = _two_scan_subject(tmp_path)
    rows = _bids_rows(subjects, tmp_path)
    assert sorted(rows) == sorted(_scan_keys(subjects)), rows


def test_bids_input_qc_rows_of_two_subjects(tmp_path: Path) -> None:
    """sub-01 with two scans and sub-02 with one: three rows keyed by scan_key, all passing."""
    subjects = _two_scan_subject(tmp_path)
    _add_bids_scan(subjects, "sub-02", SCAN_1)
    rows = _bids_rows(subjects, tmp_path)
    expected = [*_scan_keys(subjects), _key(subjects, "sub-02", *SCAN_1)]
    assert sorted(rows) == sorted(expected), rows
    assert {key: rows[key]["qc"] for key in expected} == dict.fromkeys(expected, 1)


def test_bids_subject_folder_without_graph_keeps_its_row(tmp_path: Path) -> None:
    """sub-03 holding no graph: one row under its folder name, beside the scan rows of sub-01."""
    subjects = _two_scan_subject(tmp_path)
    (subjects / "sub-03").mkdir()
    rows = _bids_rows(subjects, tmp_path)
    assert sorted(rows) == sorted([*_scan_keys(subjects), "sub-03"]), rows
    assert rows["sub-03"]["qc"] == 0
    assert _reasons(rows["sub-03"])[:2] == ["missing_graph_L", "missing_graph_R"]


def test_bids_scan_without_right_graph_fails_alone(tmp_path: Path) -> None:
    """SCAN_2 without its right graph gets missing_graph_R; SCAN_1 holding both passes."""
    subjects = _two_scan_subject(tmp_path)
    for graph in subjects.joinpath("sub-01", *SCAN_2).rglob("*hemi-R*.arg"):
        graph.unlink()
    first, second = _scan_keys(subjects)
    rows = _bids_rows(subjects, tmp_path)
    assert second in rows, rows
    assert rows[second]["qc"] == 0
    assert "missing_graph_R" in _reasons(rows[second])
    assert "missing_graph_L" not in _reasons(rows[second])
    assert first in rows, rows
    assert rows[first]["qc"] == 1


def test_path_to_graph_rows_per_scan(tmp_path: Path) -> None:
    """--path_to_graph matching sub-01/ses-1/anat/graph and sub-01/ses-2/anat/graph: one row per session scan_key."""
    subjects = tmp_path / "subjects"
    for session in ("ses-1", "ses-2"):
        _add_session_folder(subjects, "sub-01", session)
    rows = _bids_rows(subjects, tmp_path, PATH_TO_GRAPH_OPTION, PATH_TO_GRAPH)
    assert sorted(rows) == sorted(SESSION_KEYS), rows


def test_path_to_graph_subject_without_match_keeps_its_row(tmp_path: Path) -> None:
    """sub-03, in which --path_to_graph matches no folder: one row under its folder name, beside the scan rows."""
    subjects = tmp_path / "subjects"
    for session in ("ses-1", "ses-2"):
        _add_session_folder(subjects, "sub-01", session)
    (subjects / "sub-03").mkdir()
    rows = _bids_rows(subjects, tmp_path, PATH_TO_GRAPH_OPTION, PATH_TO_GRAPH)
    assert sorted(rows) == sorted([*SESSION_KEYS, "sub-03"]), rows
    assert rows["sub-03"]["qc"] == 0
    assert _reasons(rows["sub-03"])[:2] == ["missing_graph_L", "missing_graph_R"]


def test_path_to_graph_scan_without_right_graph_fails_alone(tmp_path: Path) -> None:
    """ses-2 holding no R*.arg in its --path_to_graph folder gets missing_graph_R; ses-1 holding both passes."""
    subjects = tmp_path / "subjects"
    _add_session_folder(subjects, "sub-01", "ses-1")
    _add_session_folder(subjects, "sub-01", "ses-2", sides="L")
    first, second = SESSION_KEYS
    rows = _bids_rows(subjects, tmp_path, PATH_TO_GRAPH_OPTION, PATH_TO_GRAPH)
    assert second in rows, rows
    assert "missing_graph_R" in _reasons(rows[second])
    assert "missing_graph_L" not in _reasons(rows[second])
    assert first in rows, rows
    assert rows[first]["qc"] == 1, rows[first]


def _assert_second_scan_skeletons_fail_alone(tmp_path: Path, skeletons: str, expected_reasons: list[str]) -> None:
    """sub-01 with SCAN_1 (usable skeletons) and SCAN_2 (``skeletons``): the SCAN_2 row holds exactly
    ``expected_reasons``, the SCAN_1 row passes."""
    subjects = tmp_path / "subjects"
    _add_bids_scan(subjects, "sub-01", SCAN_1)
    _add_bids_scan(subjects, "sub-01", SCAN_2, skeletons=skeletons)
    first, second = _scan_keys(subjects)
    rows = _bids_rows(subjects, tmp_path)
    assert second in rows, rows
    assert _reasons(rows[second]) == expected_reasons
    assert first in rows, rows
    assert rows[first]["qc"] == 1, rows[first]


def test_bids_scan_without_skeleton_fails_alone(tmp_path: Path) -> None:
    """SCAN_2 holding no skeleton of its own gets missing_skeleton_L and _R, though SCAN_1 holds both."""
    _assert_second_scan_skeletons_fail_alone(tmp_path, "none", ["missing_skeleton_L", "missing_skeleton_R"])


def test_bids_scan_with_empty_skeletons_fails_alone(tmp_path: Path) -> None:
    """SCAN_2 whose own skeletons hold no non-zero voxel gets unusable_skeleton_L and _R; SCAN_1 passes."""
    _assert_second_scan_skeletons_fail_alone(tmp_path, "empty", ["unusable_skeleton_L", "unusable_skeleton_R"])


def test_sk_qc_exclusion_reaches_each_scan(tmp_path: Path) -> None:
    """A file giving sub-01 qc 0: both scan rows of sub-01 get qc 0 with excluded_by_sk_qc."""
    subjects = _two_scan_subject(tmp_path)
    _add_bids_scan(subjects, "sub-02", SCAN_1)
    sk_qc = _sk_qc_file(tmp_path, {"sub-01": 0, "sub-02": 1})
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    for key in _scan_keys(subjects):
        assert key in rows, rows
        assert rows[key]["qc"] == 0
        assert _reasons(rows[key]) == ["excluded_by_sk_qc"]


def test_sk_qc_pass_reaches_each_scan(tmp_path: Path) -> None:
    """A file giving sub-01 qc 1: both scan rows of sub-01 pass, with no --sk_qc_path reason."""
    subjects = _two_scan_subject(tmp_path)
    sk_qc = _sk_qc_file(tmp_path, {"sub-01": 1})
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    for key in _scan_keys(subjects):
        assert key in rows, rows
        assert rows[key]["qc"] == 1, rows[key]
        assert _reasons(rows[key]) == []


def test_sk_qc_absent_subject_reaches_each_scan(tmp_path: Path) -> None:
    """A file holding no sub-01 row and no sub-01 scan row: both scan rows get qc 0 with not_in_sk_qc_file."""
    subjects = _two_scan_subject(tmp_path)
    _add_bids_scan(subjects, "sub-02", SCAN_1)
    sk_qc = _sk_qc_file(tmp_path, {"sub-02": 1})
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    for key in _scan_keys(subjects):
        assert key in rows, rows
        assert rows[key]["qc"] == 0
        assert _reasons(rows[key]) == ["not_in_sk_qc_file"]


def test_scan_row_pass_wins_over_subject_exclusion(tmp_path: Path) -> None:
    """sub-01 qc 0 and SCAN_2 qc 1: the SCAN_2 row passes, the SCAN_1 row gets excluded_by_sk_qc."""
    subjects = _two_scan_subject(tmp_path)
    first, second = _scan_keys(subjects)
    sk_qc = _sk_qc_file(tmp_path, {"sub-01": 0, second: 1})
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    assert second in rows, rows
    assert rows[second]["qc"] == 1, rows[second]
    assert _reasons(rows[second]) == []
    assert first in rows, rows
    assert _reasons(rows[first]) == ["excluded_by_sk_qc"]


def test_scan_row_exclusion_beside_subject_pass(tmp_path: Path) -> None:
    """sub-01 qc 1 and SCAN_2 qc 0: the SCAN_2 row gets excluded_by_sk_qc, the SCAN_1 row passes."""
    subjects = _two_scan_subject(tmp_path)
    first, second = _scan_keys(subjects)
    sk_qc = _sk_qc_file(tmp_path, {"sub-01": 1, second: 0})
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    assert second in rows, rows
    assert rows[second]["qc"] == 0
    assert _reasons(rows[second]) == ["excluded_by_sk_qc"]
    assert first in rows, rows
    assert rows[first]["qc"] == 1, rows[first]


def test_scan_rows_only_file_passes_named_scans(tmp_path: Path) -> None:
    """A file holding the two scan_keys of sub-01 with qc 1, not sub-01: both scan rows pass."""
    subjects = _two_scan_subject(tmp_path)
    keys = _scan_keys(subjects)
    sk_qc = _sk_qc_file(tmp_path, dict.fromkeys(keys, 1))
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    for key in keys:
        assert key in rows, rows
        assert rows[key]["qc"] == 1, rows[key]
        assert _reasons(rows[key]) == []


def test_scan_rows_only_file_fails_unnamed_scan(tmp_path: Path) -> None:
    """A file holding the SCAN_1 scan_key alone: the SCAN_2 row gets not_in_sk_qc_file, the SCAN_1 row passes."""
    subjects = _two_scan_subject(tmp_path)
    first, second = _scan_keys(subjects)
    sk_qc = _sk_qc_file(tmp_path, {first: 1})
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    assert second in rows, rows
    assert _reasons(rows[second]) == ["not_in_sk_qc_file"]
    assert first in rows, rows
    assert rows[first]["qc"] == 1, rows[first]


def test_sk_qc_subject_with_scans_gets_no_no_subject_folder_row(tmp_path: Path) -> None:
    """Without --sk_qc_input_only, file id sub-01 names a subject folder: its scans get rows, no_subject_folder none."""
    subjects = _two_scan_subject(tmp_path)
    sk_qc = _sk_qc_file(tmp_path, {"sub-01": 1})
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    assert [name for name, row in rows.items() if "no_subject_folder" in _reasons(row)] == []
    assert sorted(rows) == sorted(_scan_keys(subjects)), rows


def test_sk_qc_scan_ids_get_no_no_subject_folder_row(tmp_path: Path) -> None:
    """Without --sk_qc_input_only, file ids equal to the two scan rows' participant_id: no no_subject_folder row."""
    subjects = _two_scan_subject(tmp_path)
    keys = _scan_keys(subjects)
    sk_qc = _sk_qc_file(tmp_path, dict.fromkeys(keys, 1))
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    assert [name for name, row in rows.items() if "no_subject_folder" in _reasons(row)] == []
    assert sorted(rows) == sorted(keys), rows


def test_crop_qc_keeps_passing_scans_of_subject(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-890D30E22C3C: NO_SKELETON_SUBJECT fails a skeleton check, so crop_qc.tsv is made; the QC
    file the crop command gets gives each passing scan of sub-01, keyed by its cortical_tiles scan key, qc 1."""
    subjects = _two_scan_subject(tmp_path)
    _add_bids_scan(subjects, NO_SKELETON_SUBJECT, SCAN_1, skeletons="none")
    output_dir = _output(tmp_path)
    run = _run(_parsed(subjects, output_dir, BIDS_OPTION))
    assert run.commands, f"no crop command, status {run.status}"
    qc_file = _option_value(run.commands[0], SK_QC_OPTION)
    assert qc_file is not None, run.commands[0]
    kept = {str(row["participant_id"]): row["qc"] for row in read_qc_tsv(qc_file)}
    passing = [_cortical_tiles_key(subjects, "sub-01", scan) for scan in (SCAN_1, SCAN_2)]
    assert [kept.get(key) for key in passing] == [1, 1], kept


def _crop_qc_path(output_dir: Path) -> Path:
    """The crop_qc.tsv stage 2 writes below ``output_dir``."""
    return output_dir / DERIVATIVES_FOLDER / "crop_qc.tsv"


def _crop_qc_ids(output_dir: Path) -> list[str]:
    """The participant_id cells of the crop_qc.tsv below ``output_dir``, sorted."""
    return sorted(str(row["participant_id"]) for row in read_qc_tsv(_crop_qc_path(output_dir)))


def test_sk_qc_unknown_scan_id_gets_no_subject_folder_row(tmp_path: Path) -> None:
    """A file id shaped like a scan_key of sub-01 but naming none of its scans: one no_subject_folder row."""
    subjects = _two_scan_subject(tmp_path)
    _, second = _scan_keys(subjects)
    unknown = second.replace("ses-2", "ses-9")
    assert unknown != second
    sk_qc = _sk_qc_file(tmp_path, {"sub-01": 1, unknown: 1})
    rows = _bids_rows(subjects, tmp_path, SK_QC_OPTION, str(sk_qc))
    assert unknown in rows, rows
    assert rows[unknown]["qc"] == 0
    assert _reasons(rows[unknown]) == ["no_subject_folder"]


def test_bids_skeleton_reason_makes_crop_qc(tmp_path: Path) -> None:
    """NO_SKELETON_SUBJECT fails a skeleton check: the BIDS run writes crop_qc.tsv."""
    subjects = _two_scan_subject(tmp_path)
    _add_bids_scan(subjects, NO_SKELETON_SUBJECT, SCAN_1, skeletons="none")
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION))
    assert _crop_qc_path(output_dir).is_file()


def test_scan_id_sk_qc_row_makes_crop_qc(tmp_path: Path) -> None:
    """A file holding the two scan_keys of sub-01, no skeleton reason: the BIDS run writes crop_qc.tsv."""
    subjects = _two_scan_subject(tmp_path)
    sk_qc = _sk_qc_file(tmp_path, dict.fromkeys(_scan_keys(subjects), 1))
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION, SK_QC_OPTION, str(sk_qc)))
    assert _crop_qc_path(output_dir).is_file()


def test_crop_command_names_crop_qc_on_scan_id_rows(tmp_path: Path) -> None:
    """A file holding scan_keys: the crop command gets crop_qc.tsv as --sk_qc_path, not the user's file."""
    subjects = _two_scan_subject(tmp_path)
    sk_qc = _sk_qc_file(tmp_path, dict.fromkeys(_scan_keys(subjects), 1))
    output_dir = _output(tmp_path)
    run = _run(_parsed(subjects, output_dir, BIDS_OPTION, SK_QC_OPTION, str(sk_qc)))
    assert run.commands, f"no crop command, status {run.status}"
    qc_file = _option_value(run.commands[0], SK_QC_OPTION)
    assert qc_file is not None, run.commands[0]
    assert Path(qc_file).resolve() == _crop_qc_path(output_dir).resolve()


def test_bids_subject_keyed_sk_qc_makes_no_crop_qc(tmp_path: Path) -> None:
    """A file keyed by subject alone, no skeleton reason: no crop_qc.tsv, the crop command gets the user's file."""
    subjects = _two_scan_subject(tmp_path)
    sk_qc = _sk_qc_file(tmp_path, {"sub-01": 1})
    output_dir = _output(tmp_path)
    run = _run(_parsed(subjects, output_dir, BIDS_OPTION, SK_QC_OPTION, str(sk_qc)))
    assert not _crop_qc_path(output_dir).exists()
    assert run.commands, f"no crop command, status {run.status}"
    qc_file = _option_value(run.commands[0], SK_QC_OPTION)
    assert qc_file is not None, run.commands[0]
    assert Path(qc_file).resolve() == sk_qc.resolve()


def test_crop_qc_rows_are_the_scans_on_scan_id_rows(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-890D30E22C3C: a --sk_qc_path file failing the second scan of sub-01 and the only scan of
    sub-02: crop_qc.tsv holds a row per scan of sub-01, sub-02 and sub-03, failed ones included, by scan key."""
    subjects = _two_scan_subject(tmp_path)
    _add_bids_scan(subjects, "sub-02", SCAN_1)
    _add_bids_scan(subjects, "sub-03", SCAN_1)
    _, second = _scan_keys(subjects)
    sub_02_scan = _key(subjects, "sub-02", *SCAN_1)
    sk_qc = _sk_qc_file(tmp_path, {"sub-01": 1, second: 0, "sub-02": 1, sub_02_scan: 0, "sub-03": 1})
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION, SK_QC_OPTION, str(sk_qc)))
    expected = [
        _cortical_tiles_key(subjects, subject, scan)
        for subject, scan in (("sub-01", SCAN_1), ("sub-01", SCAN_2), ("sub-02", SCAN_1), ("sub-03", SCAN_1))
    ]
    assert _crop_qc_path(output_dir).is_file()
    assert _crop_qc_ids(output_dir) == sorted(expected)


def test_crop_qc_rows_on_a_skeleton_exclusion(tmp_path: Path) -> None:
    """REQ-ARGDISC-BDRABCZUK-890D30E22C3C: sub-01 with one scan lacking skeletons, NO_SKELETON_SUBJECT with its only
    scan lacking them: crop_qc.tsv holds the three scans, each by its scan key."""
    subjects = tmp_path / "subjects"
    _add_bids_scan(subjects, "sub-01", SCAN_1)
    _add_bids_scan(subjects, "sub-01", SCAN_2, skeletons="none")
    _add_bids_scan(subjects, NO_SKELETON_SUBJECT, SCAN_1, skeletons="none")
    output_dir = _output(tmp_path)
    _run(_parsed(subjects, output_dir, BIDS_OPTION))
    expected = [
        _cortical_tiles_key(subjects, subject, scan)
        for subject, scan in (("sub-01", SCAN_1), ("sub-01", SCAN_2), (NO_SKELETON_SUBJECT, SCAN_1))
    ]
    assert _crop_qc_path(output_dir).is_file()
    assert _crop_qc_ids(output_dir) == sorted(expected)
