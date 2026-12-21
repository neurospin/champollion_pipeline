#!/usr/bin/env python3
"""
Unit tests for generate_morphologist_graphs.py
"""

import csv
import gzip
import logging
import math
import struct
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs, main
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.log_assertions import FAIL

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
_NIFTI1_VOX_OFFSET = 352
_STAGE_LOGGER = "champollion_pipeline.generate_morphologist_graphs"


def _nifti_bytes(dims=(4, 4, 4), zooms=None, *, sizeof_hdr=348, magic=b"n+1\0", missing_bytes=0):
    """Return the bytes of a single-file little-endian NIfTI-1 image of uint8 zeros.

    Standard library only, so a test can also craft a header the stage must refuse.
    """
    zooms = (1.0,) * len(dims) if zooms is None else tuple(zooms)
    header = bytearray(348)
    struct.pack_into("<i", header, 0, sizeof_hdr)
    struct.pack_into("<8h", header, 40, len(dims), *dims, *([1] * (7 - len(dims))))
    struct.pack_into("<hh", header, 70, 2, 8)  # datatype uint8, bitpix 8
    struct.pack_into("<8f", header, 76, 1.0, *zooms, *([1.0] * (7 - len(zooms))))
    struct.pack_into("<ff", header, 108, float(_NIFTI1_VOX_OFFSET), 1.0)  # vox_offset, scl_slope
    header[344:348] = magic
    n_voxels = math.prod(max(d, 0) for d in dims)
    return bytes(header) + bytes(4) + bytes(max(n_voxels - missing_bytes, 0))


def _write_nifti(path, content=None, **kwargs):
    """Write a NIfTI file (gzip-compressed when the name ends in .gz); return its path."""
    path = Path(path)
    data = _nifti_bytes(**kwargs) if content is None else content
    path.write_bytes(gzip.compress(data) if path.name.endswith(".gz") else data)
    return path


class TestGenerateMorphologistGraphsInit:
    """Test initialization of GenerateMorphologistGraphs."""

    def test_init_creates_script(self):
        """Test that script is initialized correctly."""
        script = GenerateMorphologistGraphs()
        assert script.script_name == "morphologist_graphs_generator"
        assert "morphologist" in script.description.lower()

    def test_init_configures_arguments(self):
        """Test that arguments are configured."""
        script = GenerateMorphologistGraphs()
        # Parse with help to see if arguments are set up
        with pytest.raises(SystemExit):
            script.parse_args([])  # Should fail due to missing required args


class TestGenerateMorphologistGraphsArguments:
    """Test argument parsing."""

    def test_parse_input_output_arguments(self):
        """Test parsing input and output arguments."""
        script = GenerateMorphologistGraphs()
        args = script.parse_args(["/path/to/input", "/path/to/output"])
        assert args.input == "/path/to/input"
        assert args.output == "/path/to/output"

    def test_missing_arguments_raises_error(self):
        """Test that missing arguments raise SystemExit."""
        script = GenerateMorphologistGraphs()
        with pytest.raises(SystemExit):
            script.parse_args([])

    def test_only_one_argument_raises_error(self):
        """Test that providing only one argument raises error."""
        script = GenerateMorphologistGraphs()
        with pytest.raises(SystemExit):
            script.parse_args(["/path/to/input"])

    def test_parallel_flag_default_false(self):
        """Test that --parallel defaults to False."""
        script = GenerateMorphologistGraphs()
        args = script.parse_args(["/input", "/output"])
        assert args.parallel is False

    def test_parallel_flag_can_be_set(self):
        """Test that --parallel can be set to True."""
        script = GenerateMorphologistGraphs()
        args = script.parse_args(["/input", "/output", "--parallel"])
        assert args.parallel is True

    def test_no_sulcal_recognition_default_false(self):
        """Test that the --no-sulcal-recognition opt-out defaults to False (sulcal recognition runs)."""
        script = GenerateMorphologistGraphs()
        args = script.parse_args(["/input", "/output"])
        assert args.no_sulcal_recognition is False

    def test_no_sulcal_recognition_can_be_set(self):
        """Test that --no-sulcal-recognition can be set to True."""
        script = GenerateMorphologistGraphs()
        args = script.parse_args(["/input", "/output", "--no-sulcal-recognition"])
        assert args.no_sulcal_recognition is True

    def test_bids_default_false(self):
        """REQ-BIDS-03: --bids exists on the parser and defaults to False."""
        script = GenerateMorphologistGraphs()
        args = script.parse_args(["/input", "/output"])
        assert args.bids is False

    def test_bids_can_be_set(self):
        """REQ-BIDS-03: --bids is recognized and sets args.bids to True."""
        script = GenerateMorphologistGraphs()
        args = script.parse_args(["/input", "/output", "--bids"])
        assert args.bids is True


class TestGetInputFiles:
    """Test _get_input_files method."""

    def test_get_input_files_with_nii_gz(self, temp_dir):
        """Test getting input files with .nii.gz extension."""
        script = GenerateMorphologistGraphs()
        script.parse_args([temp_dir, temp_dir])

        # Create test files
        (Path(temp_dir) / "test1.nii.gz").touch()
        (Path(temp_dir) / "test2.nii.gz").touch()
        (Path(temp_dir) / "ignore.txt").touch()

        files = script._get_input_files()
        assert len(files) == 2
        assert all(f.endswith((".nii.gz", ".nii")) for f in files)

    def test_get_input_files_with_nii(self, temp_dir):
        """Test getting input files with .nii extension."""
        script = GenerateMorphologistGraphs()
        script.parse_args([temp_dir, temp_dir])

        # Create test files
        (Path(temp_dir) / "test1.nii").touch()
        (Path(temp_dir) / "test2.nii").touch()

        files = script._get_input_files()
        assert len(files) == 2

    def test_get_input_files_mixed_extensions(self, temp_dir):
        """Test getting input files with mixed valid extensions."""
        script = GenerateMorphologistGraphs()
        script.parse_args([temp_dir, temp_dir])

        # Create test files
        (Path(temp_dir) / "test1.nii.gz").touch()
        (Path(temp_dir) / "test2.nii").touch()
        (Path(temp_dir) / "test3.gz").touch()
        (Path(temp_dir) / "ignore.txt").touch()
        (Path(temp_dir) / "ignore.json").touch()

        files = script._get_input_files()
        assert len(files) == 2
        assert "test3.gz" not in files
        assert "ignore.txt" not in files
        assert "ignore.json" not in files

    def test_get_input_files_no_valid_files(self, temp_dir):
        """Test getting input files when no valid files exist."""
        script = GenerateMorphologistGraphs()
        script.parse_args([temp_dir, temp_dir])

        # Create only invalid files
        (Path(temp_dir) / "test.txt").touch()
        (Path(temp_dir) / "test.json").touch()

        files = script._get_input_files()
        assert len(files) == 0

    def test_get_input_files_empty_directory(self, temp_dir):
        """Test getting input files from empty directory."""
        script = GenerateMorphologistGraphs()
        script.parse_args([temp_dir, temp_dir])

        files = script._get_input_files()
        assert len(files) == 0


class TestValidatePaths:
    """Test path validation in run method."""

    def test_validate_paths_success(self, temp_dir):
        """Test successful path validation."""
        script = GenerateMorphologistGraphs()
        input_dir = Path(temp_dir) / "input"
        output_dir = Path(temp_dir) / "output"
        input_dir.mkdir()
        output_dir.mkdir()

        script.parse_args([str(input_dir), str(output_dir)])

        assert script.validate_paths([str(input_dir), str(output_dir)]) is True

    def test_validate_paths_failure_raises_error(self, temp_dir):
        """Test that invalid paths raise ValueError."""
        script = GenerateMorphologistGraphs()
        script.parse_args(["/nonexistent/input", "/nonexistent/output"])

        with (
            patch.object(script, "validate_paths", return_value=False),
            pytest.raises(ValueError, match="Please input valid paths"),
        ):
            script.run()


class TestRunMethod:
    """Test the run method."""

    def test_run_builds_correct_command(self, temp_dir):
        """Test that run builds correct morphologist-cli command."""
        script = GenerateMorphologistGraphs()
        input_dir = temp_dir
        output_dir = str(Path(temp_dir) / "output")
        Path(output_dir).mkdir()

        script.parse_args([input_dir, output_dir])

        test_files = ["subject1.nii.gz", "subject2.nii.gz"]
        for name in test_files:
            _write_nifti(Path(input_dir) / name)

        with (
            patch.object(script, "validate_paths", return_value=True),
            patch.object(script, "_get_input_files", return_value=test_files),
            patch.object(script, "execute_command", return_value=0) as mock_exec,
            patch("champollion_pipeline.generate_morphologist_graphs.getcwd", return_value="/original"),
        ):
            script.run()

            # Check the command
            cmd = mock_exec.call_args[0][0]
            assert "morphologist-cli" in cmd
            assert "subject1.nii.gz" in cmd
            assert "subject2.nii.gz" in cmd
            assert output_dir in cmd
            assert "--" in cmd
            assert "--of" in cmd
            assert "morphologist-auto-nonoverlap-1.0" in cmd

    def test_run_without_shell(self, temp_dir):
        """REQ-PYTHONIC-BDRABCZUK-B5A0F717AB0D: run executes the command with shell=False."""
        script = GenerateMorphologistGraphs()
        script.parse_args([temp_dir, temp_dir])
        _write_nifti(Path(temp_dir) / "test.nii")

        with (
            patch.object(script, "validate_paths", return_value=True),
            patch.object(script, "_get_input_files", return_value=["test.nii"]),
            patch.object(script, "execute_command", return_value=0) as mock_exec,
            patch("champollion_pipeline.generate_morphologist_graphs.getcwd", return_value="/original"),
        ):
            script.run()

            assert mock_exec.call_args.kwargs.get("shell", False) is False

    def test_run_returns_command_result(self, temp_dir):
        """Test that run returns the result from execute_command."""
        script = GenerateMorphologistGraphs()
        script.parse_args([temp_dir, temp_dir])
        _write_nifti(Path(temp_dir) / "test.nii")

        with (
            patch.object(script, "validate_paths", return_value=True),
            patch.object(script, "_get_input_files", return_value=["test.nii"]),
            patch.object(script, "execute_command", return_value=42),
            patch("champollion_pipeline.generate_morphologist_graphs.getcwd", return_value="/original"),
        ):
            result = script.run()
            assert result == 42


class TestMainFunction:
    """Test the main entry point."""

    def test_main_inits_then_returns_script_main(self):
        """main() calls init_pipeline_process(), then returns the script's ScriptBuilder.main() result."""
        calls = []
        with patch(
            "champollion_pipeline.generate_morphologist_graphs.init_pipeline_process",
            side_effect=lambda: calls.append("init"),
        ):
            script_main = {"return_value.main.side_effect": lambda: calls.append("main") or 3}
            with patch(
                "champollion_pipeline.generate_morphologist_graphs.GenerateMorphologistGraphs", **script_main
            ) as MockScript:
                result = main()

        MockScript.assert_called_once_with()
        MockScript.return_value.main.assert_called_once_with()
        assert calls == ["init", "main"]
        assert result == 3


class TestCommandFlags:
    """Test that --parallel and --no-sulcal-recognition affect the command."""

    def test_parallel_adds_swf_to_command(self, temp_dir):
        """Test that --parallel adds --swf to the command."""
        script = GenerateMorphologistGraphs()
        input_dir = Path(temp_dir) / "input"
        output_dir = Path(temp_dir) / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        _write_nifti(input_dir / "subject.nii.gz")

        script.parse_args([str(input_dir), str(output_dir), "--parallel"])

        with patch.object(script, "execute_command", return_value=0) as mock_exec:
            script.run()
            cmd = mock_exec.call_args[0][0]
            assert "--swf" in cmd

    def test_no_parallel_does_not_add_swf(self, temp_dir):
        """Test that without --parallel, --swf is not in the command."""
        script = GenerateMorphologistGraphs()
        input_dir = Path(temp_dir) / "input"
        output_dir = Path(temp_dir) / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        _write_nifti(input_dir / "subject.nii.gz")

        script.parse_args([str(input_dir), str(output_dir)])

        with patch.object(script, "execute_command", return_value=0) as mock_exec:
            script.run()
            cmd = mock_exec.call_args[0][0]
            assert "--swf" not in cmd

    def test_no_sulcal_recognition_disables_labelling_steps(self, temp_dir):
        """REQ-PYTHONIC-BDRABCZUK-6AD5B1EBE6A4 (reworded): the opt-out ends the command with pipeline_steps."""
        input_dir, output_dir = _morphologist_dirs(temp_dir)
        script = GenerateMorphologistGraphs()
        script.parse_args([str(input_dir), str(output_dir), "--no-sulcal-recognition"])

        with patch.object(script, "execute_command", return_value=0) as mock_exec:
            script.run()

        assert mock_exec.call_args[0][0][-1] == _PIPELINE_STEPS_OFF


_PIPELINE_STEPS_OFF = "pipeline_steps=sulci_labelling=False, sulcal_morphometry=False"


def _morphologist_dirs(temp_dir):
    """An input folder holding one NIfTI file and an empty output folder under ``temp_dir``."""
    input_dir = Path(temp_dir) / "input"
    output_dir = Path(temp_dir) / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    _write_nifti(input_dir / "subject.nii.gz")
    return input_dir, output_dir


class TestSulcalRecognitionDefault:
    """REQ-SULCALREC-BDRABCZUK-1F79821E4026 (stakeholder) and REQ-SULCALREC-BDRABCZUK-77C56010D043: on by default."""

    def test_default_passes_no_pipeline_steps(self, temp_dir):
        """Without --no-sulcal-recognition, no morphologist-cli argument starts with pipeline_steps=."""
        input_dir, output_dir = _morphologist_dirs(temp_dir)
        script = GenerateMorphologistGraphs()
        script.parse_args([str(input_dir), str(output_dir)])

        with patch.object(script, "execute_command", return_value=0) as mock_exec:
            script.run()

        assert [arg for arg in mock_exec.call_args[0][0] if arg.startswith("pipeline_steps=")] == []


class TestRemovedEnableOption:
    """USER DECISION 2026-12-17 17:50: --enable-sulcal-recognition is removed; exit 2 with a message."""

    _REMOVED = "--enable-sulcal-recognition"

    def _main_with_removed_option(self, temp_dir, monkeypatch):
        """Run ScriptBuilder.main() on argv holding the removed option; return (SystemExit info, execute_command)."""
        input_dir, output_dir = _morphologist_dirs(temp_dir)
        monkeypatch.setattr("champollion_utils.script_builder.init_process", lambda *a, **k: logging.getLogger())
        monkeypatch.setattr(sys, "argv", ["champollion-morphologist", str(input_dir), str(output_dir), self._REMOVED])
        script = GenerateMorphologistGraphs()
        with (
            patch.object(script, "execute_command", return_value=0) as mock_exec,
            pytest.raises(SystemExit) as excinfo,
        ):
            script.main()
        return excinfo, mock_exec

    def test_exits_2_without_running_morphologist_cli(self, temp_dir, monkeypatch):
        """REQ-SULCALREC-BDRABCZUK-0DC89A076A70: exit status 2, morphologist-cli never run."""
        excinfo, mock_exec = self._main_with_removed_option(temp_dir, monkeypatch)

        assert excinfo.value.code == 2
        mock_exec.assert_not_called()

    def test_one_error_names_the_removed_and_the_opt_out_option(self, temp_dir, monkeypatch, pipeline_caplog):
        """REQ-SULCALREC-BDRABCZUK-1A1786E27754: one ERROR naming the removed option and --no-sulcal-recognition."""
        self._main_with_removed_option(temp_dir, monkeypatch)

        errors = [r.getMessage() for r in pipeline_caplog.records if r.levelno == logging.ERROR]
        naming_both = [m for m in errors if self._REMOVED in m and "--no-sulcal-recognition" in m]
        assert len(naming_both) == 1, errors


class TestBidsFormat:
    """REQ-BIDS-BDRABCZUK-579916807967: the morphologist-cli --if/--of formats, with and without --bids."""

    @staticmethod
    def _run_and_get_cmd(temp_dir, extra_args):
        script = GenerateMorphologistGraphs()
        input_dir = Path(temp_dir) / "input"
        output_dir = Path(temp_dir) / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        # BIDS-named so that the file has a sub-<label> entity with and without --bids
        _write_nifti(input_dir / "sub-01_T1w.nii.gz")

        script.parse_args([str(input_dir), str(output_dir), *extra_args])

        with patch.object(script, "execute_command", return_value=0) as mock_exec:
            script.run()
        return mock_exec.call_args[0][0]

    def test_bids_flag_sets_bids_input_and_output_formats(self, temp_dir):
        """With --bids, both --if and --of are morphologist-auto-nonoverlap-1.0: morphologist-bids-2.0 has no t1mri."""
        cmd = self._run_and_get_cmd(temp_dir, ["--bids"])
        assert cmd[cmd.index("--if") + 1] == "morphologist-auto-nonoverlap-1.0"
        assert cmd[cmd.index("--of") + 1] == "morphologist-auto-nonoverlap-1.0"
        assert "morphologist-bids-2.0" not in cmd

    def test_no_bids_flag_keeps_nonoverlap_formats(self, temp_dir):
        """Regression guard: without --bids, both --if and --of stay morphologist-auto-nonoverlap-1.0."""
        cmd = self._run_and_get_cmd(temp_dir, [])
        assert cmd[cmd.index("--if") + 1] == "morphologist-auto-nonoverlap-1.0"
        assert cmd[cmd.index("--of") + 1] == "morphologist-auto-nonoverlap-1.0"
        assert "morphologist-bids-2.0" not in cmd


@pytest.mark.integration
class TestGenerateMorphologistGraphsIntegration:
    """Integration tests for GenerateMorphologistGraphs."""

    def test_full_workflow_with_valid_files(self, temp_dir):
        """Test complete workflow with valid input files."""
        script = GenerateMorphologistGraphs()
        input_dir = Path(temp_dir) / "input"
        output_dir = Path(temp_dir) / "output"
        input_dir.mkdir()
        output_dir.mkdir()

        # Create test files
        _write_nifti(input_dir / "subject1.nii.gz")
        _write_nifti(input_dir / "subject2.nii.gz")

        script.parse_args([str(input_dir), str(output_dir)])

        with patch.object(script, "execute_command", return_value=0) as mock_exec:
            result = script.run()

            assert result == 0
            mock_exec.assert_called_once()
            # Verify command structure
            cmd = mock_exec.call_args[0][0]
            assert len(cmd) > 0
            assert "morphologist-cli" in cmd


@pytest.mark.smoke
class TestGenerateMorphologistGraphsSmoke:
    """Smoke tests for basic functionality."""

    def test_script_can_be_instantiated(self):
        """Test that script can be created."""
        script = GenerateMorphologistGraphs()
        assert script is not None

    def test_script_has_required_methods(self):
        """Test that script has all required methods."""
        script = GenerateMorphologistGraphs()
        assert hasattr(script, "run")
        assert hasattr(script, "_get_input_files")
        assert callable(script.run)
        assert callable(script._get_input_files)


# ---------------------------------------------------------------------------
# NTUI stage 1 input QC (TASK-NTUI-BDRABCZUK-18A7A8483C9F)
# ---------------------------------------------------------------------------


def _input_qc_path(output_dir):
    """<output>/derivatives/morphologist-6.0/input_qc.tsv."""
    return Path(output_dir) / "derivatives" / "morphologist-6.0" / "input_qc.tsv"


def _qc_by_id(output_dir):
    """Read the stage 1 input QC file back as {participant_id: (qc, reason)}."""
    return {r["participant_id"]: (r["qc"], r["reason"]) for r in read_qc_tsv(_input_qc_path(output_dir))}


def _qc_by_scan(output_dir):
    """Read a --bids input QC file back as {(participant_id, acquisition): (qc, reason)}.

    Not read_qc_tsv: one participant may hold several rows, one per scan.
    """
    with _input_qc_path(output_dir).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    by_scan = {(row["participant_id"], row.get("acquisition")): (int(row["qc"]), row["reason"]) for row in rows}
    assert len(by_scan) == len(rows), "two rows of one scan"
    return by_scan


@pytest.fixture
def qc_dirs(tmp_path):
    """Return (input_dir, output_dir), both existing."""
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    return input_dir, output_dir


def _run_stage(input_dir, output_dir, status=0, extra_args=()):
    """Run the stage with morphologist-cli mocked; return (result, execute_command mock)."""
    script = GenerateMorphologistGraphs()
    script.parse_args([str(input_dir), str(output_dir), *extra_args])
    with patch.object(script, "execute_command", return_value=status) as mock_exec:
        result = script.run()
    return result, mock_exec


def _stage_messages(caplog, level):
    """Messages of the stage logger's records at exactly ``level``."""
    return [r.getMessage() for r in caplog.records if r.name == _STAGE_LOGGER and r.levelno == level]


class TestInputQcFile:
    """The input QC file, one row per participant_id."""

    def test_one_row_per_participant_id(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-3E8C38AF995E, REQ-NTUI-BDRABCZUK-ED91DC3E1027: without --bids, name minus extension."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "sub-a.nii.gz")
        _write_nifti(input_dir / "sub-b.nii")
        _write_nifti(input_dir / "sub-c.gz")
        (input_dir / "notes.txt").write_text("not an image")
        qc_path = _input_qc_path(output_dir)
        seen_at_call = []

        script = GenerateMorphologistGraphs()
        script.parse_args([str(input_dir), str(output_dir)])
        with patch.object(
            script, "execute_command", side_effect=lambda *a, **k: seen_at_call.append(qc_path.exists()) or 0
        ):
            script.run()

        assert seen_at_call == [True], "input_qc.tsv must exist before morphologist-cli runs"
        header = qc_path.read_text(encoding="utf-8").splitlines()[0].split("\t")
        assert header[:2] == ["participant_id", "qc"] and header[-1] == "reason"
        assert _qc_by_id(output_dir) == {"sub-a": (1, ""), "sub-b": (1, "")}

    def test_bids_participant_id_is_subject_entity(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-4D7E056586B4: with --bids, sub-<label> alone.

        Two sessions of one subject: one participant_id, two rows, both kept (REQ-INPUTKIND-BDRABCZUK-541C32F20DBD).
        """
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "sub-01_ses-1_T1w.nii.gz")
        _write_nifti(input_dir / "sub-01_ses-2_T1w.nii.gz")
        _write_nifti(input_dir / "sub-ABC12_acq-mprage_T1w.nii")
        _write_nifti(input_dir / "sub-7.nii.gz")
        _write_nifti(input_dir / "sub-8_ses-pre.nii")
        _run_stage(input_dir, output_dir, extra_args=["--bids"])
        assert _qc_by_scan(output_dir) == {
            ("sub-01", "ses-1"): (1, ""),
            ("sub-01", "ses-2"): (1, ""),
            ("sub-ABC12", "acq-mprage"): (1, ""),
            ("sub-7", "default_acquisition"): (1, ""),
            ("sub-8", "ses-pre"): (1, ""),
        }


class TestInputQcReasons:
    """One reason per failed check; a sibling good file keeps qc 1."""

    @pytest.mark.parametrize(
        "name, content",
        [
            ("bad.nii.gz", b"this is not a NIfTI image"),
            ("bad.nii", b"plain text renamed .nii\n"),
            ("bad.nii", _nifti_bytes(magic=b"ni1\0")),  # two-file header, no data in the .nii
            ("bad.nii.gz", _nifti_bytes(sizeof_hdr=540)),  # NIfTI-2 size with a NIfTI-1 magic
            ("bad.nii.gz", b""),
        ],
        ids=["gz_garbage", "text", "magic_ni1", "size_magic_mismatch", "empty"],
    )
    def test_unreadable_header(self, qc_dirs, name, content):
        """REQ-NTUI-BDRABCZUK-5C5C231009D7."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good.nii.gz")
        (input_dir / name).write_bytes(gzip.compress(content) if name.endswith(".gz") else content)
        _run_stage(input_dir, output_dir)
        assert _qc_by_id(output_dir) == {"good": (1, ""), "bad": (0, "unreadable_header")}

    def test_not_3d(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-390968084904: dim[0] below 3, or more than one volume."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good.nii.gz")
        _write_nifti(input_dir / "single_volume_4d.nii.gz", dims=(4, 4, 4, 1))
        _write_nifti(input_dir / "flat.nii.gz", dims=(4, 4))
        _write_nifti(input_dir / "two_volumes.nii.gz", dims=(4, 4, 4, 2))
        _write_nifti(input_dir / "five_d.nii", dims=(4, 4, 4, 1, 3))
        _run_stage(input_dir, output_dir)
        assert _qc_by_id(output_dir) == {
            "good": (1, ""),
            "single_volume_4d": (1, ""),
            "flat": (0, "not_3d"),
            "two_volumes": (0, "not_3d"),
            "five_d": (0, "not_3d"),
        }

    def test_invalid_geometry(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-CB9D22C84BD3: a spatial dim below 1, or a spatial voxel size not finite above 0."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good.nii.gz", zooms=(0.7, 1.0, 1.3))
        _write_nifti(input_dir / "zero_dim.nii.gz", dims=(4, 0, 4))
        _write_nifti(input_dir / "zero_voxel.nii.gz", zooms=(1.0, 0.0, 1.0))
        _write_nifti(input_dir / "negative_voxel.nii", zooms=(1.0, 1.0, -1.0))
        _write_nifti(input_dir / "nan_voxel.nii.gz", zooms=(math.nan, 1.0, 1.0))
        _write_nifti(input_dir / "inf_voxel.nii", zooms=(1.0, math.inf, 1.0))
        _run_stage(input_dir, output_dir)
        assert _qc_by_id(output_dir) == {
            "good": (1, ""),
            "zero_dim": (0, "invalid_geometry"),
            "zero_voxel": (0, "invalid_geometry"),
            "negative_voxel": (0, "invalid_geometry"),
            "nan_voxel": (0, "invalid_geometry"),
            "inf_voxel": (0, "invalid_geometry"),
        }

    def test_truncated(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-BED9B1143D07: fewer bytes than vox_offset + n_voxels * bitpix / 8."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good.nii.gz")
        _write_nifti(input_dir / "good_plain.nii")
        _write_nifti(input_dir / "short_gz.nii.gz", missing_bytes=1)
        _write_nifti(input_dir / "short_plain.nii", missing_bytes=1)
        _write_nifti(input_dir / "header_only.nii.gz", missing_bytes=64)
        _run_stage(input_dir, output_dir)
        assert _qc_by_id(output_dir) == {
            "good": (1, ""),
            "good_plain": (1, ""),
            "short_gz": (0, "truncated"),
            "short_plain": (0, "truncated"),
            "header_only": (0, "truncated"),
        }

    def test_duplicate_subject(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-6B48AF1E3A51: two files with one participant_id."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good.nii.gz")
        _write_nifti(input_dir / "twice.nii.gz")
        _write_nifti(input_dir / "twice.nii")
        _run_stage(input_dir, output_dir)
        assert _qc_by_id(output_dir) == {"good": (1, ""), "twice": (0, "duplicate_subject")}

    def test_bids_duplicate_subject(self, qc_dirs):
        """REQ-INPUTKIND-BDRABCZUK-185D602AA38D: one scan folder twice is a duplicate, two runs of a session are not."""
        input_dir, output_dir = qc_dirs
        (input_dir / "a").mkdir()
        (input_dir / "b").mkdir()
        _write_nifti(input_dir / "a" / "sub-01_ses-1_T1w.nii.gz")
        _write_nifti(input_dir / "b" / "sub-01_ses-1_T1w.nii.gz")
        _write_nifti(input_dir / "sub-02_ses-1_run-1_T1w.nii.gz")
        _write_nifti(input_dir / "sub-02_ses-1_run-2_T1w.nii.gz")
        _run_stage(input_dir, output_dir, extra_args=["--bids"])
        assert _qc_by_scan(output_dir) == {
            ("sub-01", "ses-1"): (0, "duplicate_subject"),
            ("sub-02", "ses-1_run-1"): (1, ""),
            ("sub-02", "ses-1_run-2"): (1, ""),
        }

    def test_no_bids_subject(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-5B97BBC29725: with --bids, a name not starting with sub-<label> then _ or ."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "sub-01_T1w.nii.gz")
        _write_nifti(input_dir / "T1w.nii.gz")
        _write_nifti(input_dir / "subject01.nii")
        _write_nifti(input_dir / "sub-_T1w.nii.gz")
        _write_nifti(input_dir / "anat_sub-02_T1w.nii.gz")
        _run_stage(input_dir, output_dir, extra_args=["--bids"])
        assert _qc_by_id(output_dir) == {
            "sub-01": (1, ""),
            "T1w": (0, "no_bids_subject"),
            "subject01": (0, "no_bids_subject"),
            "sub-_T1w": (0, "no_bids_subject"),
            "anat_sub-02_T1w": (0, "no_bids_subject"),
        }


class TestInputQcGating:
    """What the stage does with the QC verdicts (user decision 2026-11-04: fail only if nothing usable)."""

    def test_only_qc1_files_in_command(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-7752385F171B."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good1.nii.gz")
        _write_nifti(input_dir / "good2.nii")
        (input_dir / "bad.nii.gz").write_bytes(gzip.compress(b"garbage"))
        _write_nifti(input_dir / "twice.nii.gz")
        _write_nifti(input_dir / "twice.nii")
        _, mock_exec = _run_stage(input_dir, output_dir)
        cmd = mock_exec.call_args[0][0]
        image_args = [a for a in cmd if a.endswith((".nii.gz", ".nii", ".gz"))]
        assert sorted(image_args) == ["good1.nii.gz", "good2.nii"]
        assert _qc_by_id(output_dir)["bad"][0] == 0

    def test_no_qc1_returns_1_without_morphologist(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-770C19BAE210."""
        input_dir, output_dir = qc_dirs
        (input_dir / "bad.nii.gz").write_bytes(gzip.compress(b"garbage"))
        _write_nifti(input_dir / "flat.nii", dims=(4, 4))
        result, mock_exec = _run_stage(input_dir, output_dir, status=9)
        assert _qc_by_id(output_dir) == {"bad": (0, "unreadable_header"), "flat": (0, "not_3d")}
        mock_exec.assert_not_called()
        assert result == 1

    def test_empty_input_returns_1_without_morphologist(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-770C19BAE210: no input image file leaves no participant_id with qc 1."""
        input_dir, output_dir = qc_dirs
        result, mock_exec = _run_stage(input_dir, output_dir, status=9)
        assert _qc_by_id(output_dir) == {}
        mock_exec.assert_not_called()
        assert result == 1

    def test_bids_command_passes_qc1_file_names(self, qc_dirs):
        """REQ-NTUI-BDRABCZUK-7752385F171B under --bids: qc 1 file names only; a no_bids_subject file is left out."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "sub-01_ses-1_T1w.nii.gz")
        _write_nifti(input_dir / "sub-01_ses-2_T1w.nii.gz")
        _write_nifti(input_dir / "sub-02_T1w.nii")
        (input_dir / "sub-03_T1w.nii.gz").write_bytes(gzip.compress(b"garbage"))
        _write_nifti(input_dir / "T1w.nii.gz")
        _, mock_exec = _run_stage(input_dir, output_dir, extra_args=["--bids"])
        cmd = mock_exec.call_args[0][0]
        image_args = [a for a in cmd if a.endswith((".nii.gz", ".nii", ".gz"))]
        assert sorted(image_args) == ["sub-01_ses-1_T1w.nii.gz", "sub-01_ses-2_T1w.nii.gz", "sub-02_T1w.nii"]

    def test_one_error_record_per_excluded_subject(self, qc_dirs, caplog):
        """REQ-NTUI-BDRABCZUK-CD6C22B423A2: one ERROR record per qc 0 row, holding its participant_id and reason."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "sub-good.nii.gz")
        (input_dir / "sub-bad.nii.gz").write_bytes(gzip.compress(b"garbage"))
        _write_nifti(input_dir / "sub-flat.nii", dims=(4, 4))
        with caplog.at_level(logging.WARNING, logger=_STAGE_LOGGER):
            _run_stage(input_dir, output_dir)
        messages = _stage_messages(caplog, logging.ERROR)
        assert len(messages) == 2, messages
        assert len([m for m in messages if "sub-bad" in m and "unreadable_header" in m]) == 1, messages
        assert len([m for m in messages if "sub-flat" in m and "not_3d" in m]) == 1, messages

    def test_no_warning_record_when_all_pass(self, qc_dirs, caplog):
        """REQ-NTUI-BDRABCZUK-CD6C22B423A2: no qc 0 row, no ERROR record, nor any WARNING."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good.nii.gz")
        with caplog.at_level(logging.WARNING, logger=_STAGE_LOGGER):
            _run_stage(input_dir, output_dir)
        assert [r for r in caplog.records if r.name == _STAGE_LOGGER and r.levelno >= logging.WARNING] == []

    def test_no_qc1_emits_one_fail_record(self, qc_dirs, caplog):
        """REQ-NTUI-BDRABCZUK-3378CC0BC420."""
        input_dir, output_dir = qc_dirs
        (input_dir / "bad.nii.gz").write_bytes(gzip.compress(b"garbage"))
        with caplog.at_level(logging.WARNING, logger=_STAGE_LOGGER):
            _run_stage(input_dir, output_dir)
        messages = _stage_messages(caplog, FAIL)
        assert len(messages) == 1, messages
        assert str(_input_qc_path(output_dir)) in messages[0]

    def test_empty_input_emits_one_fail_record(self, qc_dirs, caplog):
        """REQ-NTUI-BDRABCZUK-3378CC0BC420: a run with no input image file also says why it failed."""
        input_dir, output_dir = qc_dirs
        with caplog.at_level(logging.WARNING, logger=_STAGE_LOGGER):
            _run_stage(input_dir, output_dir)
        messages = _stage_messages(caplog, FAIL)
        assert len(messages) == 1, messages
        assert str(_input_qc_path(output_dir)) in messages[0]

    def test_partial_exclusion_emits_no_fail_record(self, qc_dirs, caplog):
        """REQ-NTUI-BDRABCZUK-3378CC0BC420: a qc 1 row left, no FAIL record."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good.nii.gz")
        (input_dir / "bad.nii.gz").write_bytes(gzip.compress(b"garbage"))
        with caplog.at_level(logging.WARNING, logger=_STAGE_LOGGER):
            _run_stage(input_dir, output_dir)
        assert _stage_messages(caplog, FAIL) == []

    @pytest.mark.parametrize("status", [0, 7])
    def test_partial_exclusion_returns_morphologist_status(self, qc_dirs, status):
        """REQ-NTUI-BDRABCZUK-2450607E5A2F."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good.nii.gz")
        (input_dir / "bad.nii.gz").write_bytes(gzip.compress(b"garbage"))
        result, mock_exec = _run_stage(input_dir, output_dir, status=status)
        assert sorted(qc for qc, _ in _qc_by_id(output_dir).values()) == [0, 1]
        mock_exec.assert_called_once()
        assert result == status


class TestInputQcWithoutSoma:
    """REQ-NTUI-BDRABCZUK-4B840E22360B: the input QC needs no BrainVISA Python."""

    def test_qc_file_written_when_soma_unavailable(self, qc_dirs, tmp_path):
        """conftest stubs soma in-process, so this runs in a child where soma is blocked."""
        input_dir, output_dir = qc_dirs
        _write_nifti(input_dir / "good.nii.gz")
        _write_nifti(input_dir / "flat.nii", dims=(4, 4))
        code = textwrap.dedent(
            f"""
            import sys
            sys.path.insert(0, {str(_SRC_DIR)!r})
            sys.modules["soma"] = None
            sys.modules["soma.aims"] = None
            import champollion_utils.script_builder as _sb
            _sb.check_for_updates = lambda *a, **k: None
            from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
            script = GenerateMorphologistGraphs()
            script.parse_args([{str(input_dir)!r}, {str(output_dir)!r}])
            script.execute_command = lambda *a, **k: 0
            sys.exit(script.run())
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=str(tmp_path), capture_output=True, text=True, timeout=120
        )
        assert proc.returncode == 0, proc.stderr
        assert _qc_by_id(output_dir) == {"good": (1, ""), "flat": (0, "not_3d")}
