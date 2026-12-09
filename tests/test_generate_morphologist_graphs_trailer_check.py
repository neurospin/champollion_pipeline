"""Stage 1 --trailer-input-check: generate_morphologist_graphs.py judges .nii.gz inputs by their gzip ISIZE trailer.

TASK-NTUI-BDRABCZUK-D4B212B06AC1 (perf, reference d39783b).

REQ-NTUI-BDRABCZUK-F61A3DAED27A: whether --trailer-input-check is given reaches check_nifti_inputs as by_trailer.
REQ-NTUI-BDRABCZUK-7BF11315F3E5: under --trailer-input-check, the same input_qc.tsv rows, in the same order, for
--njobs 4 as for --njobs 1 (the written file, and the rows of compute_input_qc_rows that --plan prints).
REQ-NTUI-BDRABCZUK-C10FDBE2572E: the --help text of --trailer-input-check states that a gzip file damaged before an
intact size trailer gets qc 1.

Synthetic NIfTI files only, built in tmp_path; morphologist-cli is never run.
"""

import gzip
from os.path import basename
from unittest.mock import patch

import pytest

from champollion_pipeline import generate_morphologist_graphs as stage1_module
from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from tests.test_generate_morphologist_graphs_input_qc_parallel import _row_tuples, _script, _written_rows
from tests.test_nifti_check import _nifti1
from tests.test_nifti_check_trailer import _IMAGE, _damaged_middle

FLAG = "--trailer-input-check"

# (participant_id, qc, reason) in the order stage 1 writes them under --trailer-input-check. sub-02's deflate stream is
# damaged before an intact trailer: qc 1 here, truncated under the full check (the documented difference).
EXPECTED_TRAILER_ROWS = [
    ("sub-01", "1", ""),
    ("sub-02", "1", ""),
    ("sub-03", "0", "truncated"),
    ("sub-04", "0", "not_3d"),
    ("sub-05", "0", "unreadable_header"),
    ("sub-06", "1", ""),
    ("sub-07", "1", ""),
]


@pytest.fixture
def trailer_dirs(tmp_path):
    """Return (input_dir, output root of --njobs 1, output root of --njobs 4)."""
    input_dir = tmp_path / "input"
    (input_dir / "nested").mkdir(parents=True)
    files = {
        "sub-01.nii.gz": gzip.compress(_IMAGE),
        "sub-02.nii.gz": _damaged_middle(gzip.compress(_IMAGE, 9)),
        "sub-03.nii.gz": gzip.compress(_nifti1(n_voxels=10)),
        "sub-04.nii": _nifti1(dim=(4, 4, 4, 4, 2, 1, 1, 1), n_voxels=128),
        "sub-05.nii.gz": b"not a nifti file" * 40,
        "sub-06.nii.gz": gzip.compress(_nifti1(n_voxels=64) + b"\x00" * 100),
        "nested/sub-07.nii.gz": gzip.compress(_IMAGE),
    }
    for name, data in files.items():
        (input_dir / name).write_bytes(data)
    outputs = []
    for name in ("out_njobs_1", "out_njobs_4"):
        output = tmp_path / name
        output.mkdir()
        outputs.append(output)
    return input_dir, *outputs


class _FakeCheck:
    """Stand-in for check_nifti_inputs: records the by_trailer value of each call ("absent" when not passed)."""

    def __init__(self):
        self.by_trailer: list[object] = []

    def __call__(self, paths, njobs=None, **kwargs):
        self.by_trailer.append(kwargs.get("by_trailer", "absent"))
        return [() for _ in paths]


@pytest.mark.unit
def test_trailer_input_check_reaches_input_check(trailer_dirs, monkeypatch):
    """REQ-NTUI-BDRABCZUK-F61A3DAED27A: --trailer-input-check reaches check_nifti_inputs as by_trailer=True."""
    input_dir, output_dir, _ = trailer_dirs
    fake = _FakeCheck()
    monkeypatch.setattr(stage1_module, "check_nifti_inputs", fake)

    _script(input_dir, output_dir, FLAG).compute_input_qc_rows()

    assert fake.by_trailer, "check_nifti_inputs was not called"
    assert all(value is True for value in fake.by_trailer), fake.by_trailer


@pytest.mark.unit
def test_absent_trailer_input_check_reaches_input_check_as_false(trailer_dirs, monkeypatch):
    """REQ-NTUI-BDRABCZUK-F61A3DAED27A: no --trailer-input-check reaches check_nifti_inputs as by_trailer=False."""
    input_dir, output_dir, _ = trailer_dirs
    fake = _FakeCheck()
    monkeypatch.setattr(stage1_module, "check_nifti_inputs", fake)

    _script(input_dir, output_dir).compute_input_qc_rows()

    assert fake.by_trailer, "check_nifti_inputs was not called"
    assert all(value is False for value in fake.by_trailer), fake.by_trailer


@pytest.mark.unit
def test_trailer_input_qc_rows_equal_for_njobs_1_and_4(trailer_dirs):
    """REQ-NTUI-BDRABCZUK-7BF11315F3E5: the written input_qc.tsv files hold the same rows in the same order."""
    input_dir, output_1, output_4 = trailer_dirs
    for output_dir, njobs in ((output_1, "1"), (output_4, "4")):
        script = _script(input_dir, output_dir, FLAG, "--njobs", njobs)
        with patch.object(script, "execute_command", return_value=0):
            script.run()

    assert _written_rows(output_1) == EXPECTED_TRAILER_ROWS
    assert _written_rows(output_4) == _written_rows(output_1)


@pytest.mark.unit
def test_trailer_plan_rows_equal_for_njobs_1_and_4(trailer_dirs):
    """REQ-NTUI-BDRABCZUK-7BF11315F3E5: compute_input_qc_rows (read by --plan) gives the same rows in the same order."""
    input_dir, output_1, output_4 = trailer_dirs

    rows_1 = _row_tuples(_script(input_dir, output_1, FLAG, "--njobs", "1").compute_input_qc_rows())
    rows_4 = _row_tuples(_script(input_dir, output_4, FLAG, "--njobs", "4").compute_input_qc_rows())

    assert rows_1 == EXPECTED_TRAILER_ROWS
    assert rows_4 == rows_1


@pytest.mark.unit
def test_help_states_damaged_stream_blind_spot():
    """REQ-NTUI-BDRABCZUK-C10FDBE2572E: the help names the size trailer and the damaged (or corrupt) stream."""
    script = GenerateMorphologistGraphs()
    actions = [action for action in script.parser._actions if FLAG in action.option_strings]
    assert len(actions) == 1, f"{len(actions)} {FLAG} options in {basename(stage1_module.__file__)}"

    help_text = (actions[0].help or "").lower()

    assert "trailer" in help_text, help_text
    assert "damaged" in help_text or "corrupt" in help_text, help_text
