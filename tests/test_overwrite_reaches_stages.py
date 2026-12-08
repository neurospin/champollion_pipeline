"""main.py --overwrite reaches every stage that runs (TASK-OVERWRITE-BDRABCZUK-483718D21D07).

User decisions of 2026-12-07: Morphologist outputs are recomputed under --overwrite, --overwrite is recorded in the
replay config, and no stage opts out. --overwrite and --auto are independent: nothing here reads or sets --auto.

The stage tests call build_args() on a stage object directly (no script runs) and, where the script parser is
cheap to import, hand the argv to the real parser. The stage 1 script tests run GenerateMorphologistGraphs with
morphologist-cli mocked (execute_command patched), over an output folder that already holds graphs of some scans.

User decisions of 2026-12-08: training is out of scope (main.py runs no training stage); without --overwrite,
stage 1 skips the scans whose graphs exist at <participant>/t1mri/<acquisition folder>, the acquisition folder name
kept verbatim; stages 3, 5 and 6 rewrite their outputs on every run (their scripts run here on tmp_path inputs, the
snapshot renderer mocked).
"""

import csv
import json
import logging
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from champollion_pipeline.config import ConfigLoader, PipelineConfig
from champollion_pipeline.generate_champollion_config import GenerateChampollionConfig
from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from champollion_pipeline.generate_snapshots import GenerateSnapshots
from champollion_pipeline.pipeline_stages import (
    GenerateEmbeddingsStage,
    GenerateMorphologistGraphsStage,
    RunCorticalTilesStage,
)
from champollion_pipeline.put_together_embeddings import PutTogetherEmbeddings
from champollion_pipeline.replay_config import write_replay_config
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.stage_progress import SubjectCounts, read_progress
from champollion_pipeline.utils.input_kind import stage1_subjects_dir
from tests.log_assertions import LOG
from tests.test_generate_champollion_config_internals import fake_execute_command, make_crop
from tests.test_generate_morphologist_graphs import _write_nifti
from tests.test_generate_snapshots import _RENDER_SULCAL, _one_subject_args

pytestmark = pytest.mark.unit  # noqa: V107

OVERWRITE = "--overwrite"
_LOGGER = logging.getLogger("test_overwrite_reaches_stages")


def _morphologist_stage(is_overwrite):
    """GenerateMorphologistGraphsStage over a config whose dataset.overwrite is ``is_overwrite``."""
    config = PipelineConfig()
    config.dataset.input_path = "/raw"  # noqa: V101
    config.dataset.datasets_root = "/data/MYDATASET"  # noqa: V101
    config.dataset.overwrite = is_overwrite
    return GenerateMorphologistGraphsStage("generate_morphologist_graphs", config, _LOGGER)


def _tiles_stage(is_overwrite):
    """RunCorticalTilesStage over a config whose dataset.overwrite is ``is_overwrite``."""
    config = PipelineConfig()
    config.dataset.morphologist_graphs = "/graphs"  # noqa: V101
    config.dataset.cortical_tiles_output = "/tiles"  # noqa: V101
    config.dataset.overwrite = is_overwrite
    return RunCorticalTilesStage("run_cortical_tiles", config, _LOGGER)


def _parse_or_fail(script, argv):
    """Parse argv with the real parser of script; a refused argv fails the test instead of exiting."""
    try:
        return script.parse_args(argv)
    except SystemExit as error:
        pytest.fail(f"{script.script_name} refuses {argv}: exit {error.code}")


def test_morphologist_stage_forwards_overwrite():
    """dataset.overwrite true -> stage 1 hands --overwrite to generate_morphologist_graphs.py.

    REQ-OVERWRITE-BDRABCZUK-DE5CE1DF667B.
    """
    argv = _morphologist_stage(True).build_args()
    assert OVERWRITE in argv, f"stage 1 argv lacks {OVERWRITE}: {argv}"
    assert _parse_or_fail(GenerateMorphologistGraphs(), argv).overwrite is True


def test_morphologist_stage_omits_overwrite_by_default():
    """dataset.overwrite false -> stage 1 hands no --overwrite to generate_morphologist_graphs.py.

    REQ-OVERWRITE-BDRABCZUK-E9E083CC655E.
    """
    argv = _morphologist_stage(False).build_args()
    assert OVERWRITE not in argv


def test_morphologist_script_reruns_existing_graphs_under_overwrite(tmp_path):
    """with --overwrite, a QC-kept input file whose graphs already exist still goes to morphologist-cli.

    REQ-OVERWRITE-BDRABCZUK-B1DC9C0CE373.
    """
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    _write_nifti(input_dir / "sub-a.nii.gz")
    folds = Path(
        output_dir, "derivatives", "morphologist-6.0", "sub-a", "t1mri", "default_acquisition", "default_analysis"
    )
    graphs_dir = folds / "folds" / "3.1"
    graphs_dir.mkdir(parents=True)
    for side in ("L", "R"):
        (graphs_dir / f"{side}sub-a.arg").write_text("existing graph\n", encoding="utf-8")

    script = GenerateMorphologistGraphs()
    _parse_or_fail(script, [str(input_dir), str(output_dir), OVERWRITE])
    with patch.object(script, "execute_command", return_value=0) as mock_exec:
        result = script.run()

    assert result == 0
    mock_exec.assert_called_once()
    command = list(mock_exec.call_args[0][0])
    assert command[0] == "morphologist-cli"
    assert "sub-a.nii.gz" in command, f"existing-graph scan not handed to morphologist-cli: {command}"


def test_tiles_stage_forwards_overwrite():
    """dataset.overwrite true -> stage 2 hands --overwrite to run_cortical_tiles.py.

    REQ-OVERWRITE-BDRABCZUK-0ED6E5C7C4B7.
    """
    argv = _tiles_stage(True).build_args()
    assert OVERWRITE in argv, f"stage 2 argv lacks {OVERWRITE}: {argv}"
    assert _parse_or_fail(RunCorticalTiles(), argv).overwrite is True


def test_tiles_stage_omits_overwrite_by_default():
    """dataset.overwrite false -> stage 2 hands no --overwrite to run_cortical_tiles.py.

    REQ-OVERWRITE-BDRABCZUK-8559BDCF3182.
    """
    argv = _tiles_stage(False).build_args()
    assert OVERWRITE not in argv


def test_embeddings_stage_forwards_overwrite():
    """dataset.overwrite true -> stage 4 hands --overwrite to generate_embeddings.py.

    REQ-OVERWRITE-BDRABCZUK-829AA017B3CD.
    """
    config = PipelineConfig(models_path="/models", outputs_path="/outputs")
    config.dataset.datasets_root = "/data/MYDATASET"  # noqa: V101
    config.dataset.overwrite = True
    argv = GenerateEmbeddingsStage("generate_embeddings", config, _LOGGER).build_args()
    assert OVERWRITE in argv


def test_replay_config_keeps_overwrite(tmp_path):
    """the replay config of an overwrite run loads back with dataset.overwrite true.

    REQ-OVERWRITE-BDRABCZUK-DA0E41726540.
    """
    config = PipelineConfig(outputs_path=str(tmp_path / "outputs"))
    config.log_dir = str(tmp_path / "logs")  # noqa: V101
    config.dataset.overwrite = True
    replay_path = write_replay_config(config)
    assert Path(replay_path).is_file()
    assert ConfigLoader.load_from_yaml(replay_path).dataset.overwrite is True


# --- Stage 1 without --overwrite: skip the scans whose graphs exist (user decision 2026-12-08) ---------------------


def _write_graphs(output_dir, participant_id, acquisition, sides=("L", "R")):
    """Write the Morphologist graphs of sides at derivatives/morphologist-6.0/<participant>/t1mri/<acquisition>."""
    graphs_dir = Path(
        output_dir,
        "derivatives",
        "morphologist-6.0",
        participant_id,
        "t1mri",
        acquisition,
        "default_analysis",
        "folds",
        "3.1",
    )
    graphs_dir.mkdir(parents=True, exist_ok=True)
    for side in sides:
        (graphs_dir / f"{side}{participant_id}.arg").write_text("existing graph\n", encoding="utf-8")


def _morphologist_dirs(tmp_path, names):
    """Input folder holding one NIfTI file per name, and an empty output folder."""
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    for name in names:
        _write_nifti(input_dir / name)
    return input_dir, output_dir


def _run_morphologist_script(input_dir, output_dir, *flags):
    """Run GenerateMorphologistGraphs with morphologist-cli mocked; return (exit value, execute_command mock)."""
    script = GenerateMorphologistGraphs()
    _parse_or_fail(script, [str(input_dir), str(output_dir), *flags])
    with patch.object(script, "execute_command", return_value=0) as mock_exec:
        result = script.run()
    return result, mock_exec


def _cli_command(mock_exec):
    """The one morphologist-cli command handed to execute_command."""
    mock_exec.assert_called_once()
    command = list(mock_exec.call_args[0][0])
    assert command[0] == "morphologist-cli"
    return command


def test_morphologist_script_skips_scans_with_existing_graphs(tmp_path):
    """no --overwrite -> an input file whose two graphs exist stays out of the morphologist-cli command.

    REQ-OVERWRITE-BDRABCZUK-95C2FDF70179.
    """
    input_dir, output_dir = _morphologist_dirs(tmp_path, ["sub-a.nii.gz", "sub-b.nii.gz"])
    _write_graphs(output_dir, "sub-a", "default_acquisition")

    result, mock_exec = _run_morphologist_script(input_dir, output_dir)

    assert result == 0
    command = _cli_command(mock_exec)
    assert "sub-b.nii.gz" in command, f"scan without graphs not handed to morphologist-cli: {command}"
    assert "sub-a.nii.gz" not in command, f"scan with existing graphs handed to morphologist-cli: {command}"


def test_morphologist_script_bids_graph_check_uses_acquisition_folder_verbatim(tmp_path):
    """--bids, no --overwrite -> graphs count only in the acquisition folder named verbatim by input_qc.tsv.

    sub-b's graphs sit in acq-x_ses-1, the same entities as its acquisition ses-1_acq-x in another order: not its
    folder, so sub-b is computed. REQ-OVERWRITE-BDRABCZUK-B96B8763C0A7.
    """
    input_dir, output_dir = _morphologist_dirs(
        tmp_path, ["sub-a_ses-1_acq-x_T1w.nii.gz", "sub-b_ses-1_acq-x_T1w.nii.gz"]
    )
    _write_graphs(output_dir, "sub-a", "ses-1_acq-x")
    _write_graphs(output_dir, "sub-b", "acq-x_ses-1")

    result, mock_exec = _run_morphologist_script(input_dir, output_dir, "--bids")

    assert result == 0
    command = _cli_command(mock_exec)
    assert "sub-b_ses-1_acq-x_T1w.nii.gz" in command, f"graphs found outside the verbatim folder: {command}"
    assert "sub-a_ses-1_acq-x_T1w.nii.gz" not in command, f"graphs in the verbatim folder not found: {command}"


def test_morphologist_script_graph_check_uses_default_acquisition_without_bids(tmp_path):
    """no --bids, no --overwrite -> graphs count only in default_acquisition.

    REQ-OVERWRITE-BDRABCZUK-20F10604CD25.
    """
    input_dir, output_dir = _morphologist_dirs(tmp_path, ["sub-a.nii.gz", "sub-b.nii.gz"])
    _write_graphs(output_dir, "sub-a", "default_acquisition")
    _write_graphs(output_dir, "sub-b", "ses-1")

    result, mock_exec = _run_morphologist_script(input_dir, output_dir)

    assert result == 0
    command = _cli_command(mock_exec)
    assert "sub-b.nii.gz" in command, f"graphs found outside default_acquisition: {command}"
    assert "sub-a.nii.gz" not in command, f"graphs in default_acquisition not found: {command}"


def test_morphologist_script_reruns_scan_missing_one_graph(tmp_path):
    """no --overwrite -> an input file with only its left graph still goes to morphologist-cli.

    REQ-OVERWRITE-BDRABCZUK-D39D74B3F62C.
    """
    input_dir, output_dir = _morphologist_dirs(tmp_path, ["sub-a.nii.gz"])
    _write_graphs(output_dir, "sub-a", "default_acquisition", sides=("L",))

    result, mock_exec = _run_morphologist_script(input_dir, output_dir)

    assert result == 0
    assert "sub-a.nii.gz" in _cli_command(mock_exec)


def test_morphologist_script_skips_cli_when_each_scan_has_graphs(tmp_path):
    """no --overwrite, the graphs of each kept input file exist -> exit 0, morphologist-cli not started.

    REQ-OVERWRITE-BDRABCZUK-BAD2458CDC58.
    """
    input_dir, output_dir = _morphologist_dirs(tmp_path, ["sub-a.nii.gz", "sub-b.nii.gz"])
    _write_graphs(output_dir, "sub-a", "default_acquisition")
    _write_graphs(output_dir, "sub-b", "default_acquisition")

    result, mock_exec = _run_morphologist_script(input_dir, output_dir)

    assert result == 0
    mock_exec.assert_not_called()


# --- Stage 1 scans left out without --overwrite: progress, input QC, exit status, log (user decision 2026-12-08) ---
# A left-out scan counts as skipped in progress.json (never done or failed), keeps qc 1 in input_qc.tsv, leaves the
# exit status 0 and gets one [SKIP] record: the stage 4 convention (generate_embeddings.py, existing fold skipped).

PROGRESS_SEARCH_SECONDS = 0.02  # the shortened graph search interval of the running-count test
PROGRESS_WAIT_SECONDS = 3.0  # longest wait for one expected progress.json content
GRAPH_WRITE_DELAY = 0.05  # keeps a fake graph's mtime clear of the run start on coarse file system clocks
EARLIER_RUN_SECONDS = 3600.0  # age given to the graphs of an earlier run


def _three_scans(tmp_path):
    """Inputs giving three input_qc.tsv rows: sub-a and sub-b kept, sub-c excluded (duplicate_subject)."""
    return _morphologist_dirs(tmp_path, ["sub-a.nii.gz", "sub-b.nii.gz", "sub-c.nii.gz", "sub-c.nii"])


def _write_earlier_graphs(output_dir, participant_id):
    """Write both default_acquisition graphs of one scan, last modified an hour before the run."""
    _write_graphs(output_dir, participant_id, "default_acquisition")
    earlier = time.time() - EARLIER_RUN_SECONDS
    subjects_dir = Path(stage1_subjects_dir(str(output_dir)))
    for path in (subjects_dir / participant_id / "t1mri" / "default_acquisition").rglob("*.arg"):
        os.utime(path, (earlier, earlier))


def _progress(output_dir):
    """The subject counts in the stage 1 progress.json, None when the file is missing."""
    return read_progress(stage1_subjects_dir(str(output_dir)))


def _counts(total, done, failed, skipped):
    return SubjectCounts(total=total, done=done, failed=failed, skipped=skipped)


def _run_with_cli(input_dir, output_dir, fake_cli, *flags):
    """Run GenerateMorphologistGraphs with morphologist-cli replaced by ``fake_cli()`` (its exit code); return run()."""
    script = GenerateMorphologistGraphs()
    _parse_or_fail(script, [str(input_dir), str(output_dir), *flags])
    with patch.object(script, "execute_command", side_effect=lambda *args, **kwargs: fake_cli()):
        return script.run()


def test_progress_start_counts_left_out_scan_as_skipped(tmp_path):
    """sub-a's graphs exist: the write after the input QC counts it skipped with sub-c (qc 0), not as to do.

    REQ-RUNSTATUS-BDRABCZUK-04DD2293484B (revised by this Task).
    """
    input_dir, output_dir = _three_scans(tmp_path)
    _write_earlier_graphs(output_dir, "sub-a")
    seen_at_start = []

    _run_with_cli(input_dir, output_dir, lambda: seen_at_start.append(_progress(output_dir)) or 0)

    assert seen_at_start == [_counts(3, 0, 0, 2)]


def test_progress_failed_leaves_out_left_out_scan(tmp_path):
    """sub-a left out, morphologist-cli fails writing nothing: only sub-b, handed to it, counts as failed.

    REQ-RUNSTATUS-BDRABCZUK-2613E698B778 (revised by this Task).
    """
    input_dir, output_dir = _three_scans(tmp_path)
    _write_earlier_graphs(output_dir, "sub-a")

    result = _run_with_cli(input_dir, output_dir, lambda: 1)

    assert result == 1
    counts = _progress(output_dir)
    assert counts is not None and counts.failed == 1, f"left-out scan counted failed: {counts}"


def test_progress_rewrites_keep_left_out_scan_skipped(tmp_path, monkeypatch):
    """sub-a left out, morphologist-cli writes sub-b's graphs: the running and the final rewrites keep skipped 2."""
    monkeypatch.setattr(
        "champollion_pipeline.generate_morphologist_graphs.PROGRESS_SCAN_SECONDS", PROGRESS_SEARCH_SECONDS
    )
    input_dir, output_dir = _three_scans(tmp_path)
    _write_earlier_graphs(output_dir, "sub-a")
    seen_running = []

    def fake_cli():
        time.sleep(GRAPH_WRITE_DELAY)
        _write_graphs(output_dir, "sub-b", "default_acquisition")
        deadline = time.monotonic() + PROGRESS_WAIT_SECONDS
        counts = _progress(output_dir)
        while (counts is None or counts.done != 1) and time.monotonic() < deadline:
            time.sleep(0.01)
            counts = _progress(output_dir)
        seen_running.append(counts)
        return 0

    _run_with_cli(input_dir, output_dir, fake_cli)

    assert seen_running == [_counts(3, 1, 0, 2)]
    assert _progress(output_dir) == _counts(3, 1, 0, 2)


def test_progress_when_morphologist_cli_not_started(tmp_path):
    """Both kept scans have their graphs: progress.json ends with done 0, failed 0, skipped = total."""
    input_dir, output_dir = _three_scans(tmp_path)
    _write_earlier_graphs(output_dir, "sub-a")
    _write_earlier_graphs(output_dir, "sub-b")

    _run_with_cli(input_dir, output_dir, lambda: 0)

    assert _progress(output_dir) == _counts(3, 0, 0, 3)


def test_input_qc_row_of_left_out_scan_keeps_qc_1(tmp_path):
    """sub-a left out because its graphs exist: its input_qc.tsv row keeps qc 1 and an empty reason."""
    input_dir, output_dir = _morphologist_dirs(tmp_path, ["sub-a.nii.gz", "sub-b.nii.gz"])
    _write_graphs(output_dir, "sub-a", "default_acquisition")

    _run_morphologist_script(input_dir, output_dir)

    qc_path = Path(output_dir, "derivatives", "morphologist-6.0", "input_qc.tsv")
    with qc_path.open(encoding="utf-8", newline="") as handle:
        rows = {row["participant_id"]: row for row in csv.DictReader(handle, delimiter="\t")}
    assert (rows["sub-a"]["qc"], rows["sub-a"]["reason"]) == ("1", "")


def test_exit_zero_with_left_out_scan(tmp_path):
    """sub-a left out, morphologist-cli returns 0 for sub-b: the script returns 0."""
    input_dir, output_dir = _morphologist_dirs(tmp_path, ["sub-a.nii.gz", "sub-b.nii.gz"])
    _write_graphs(output_dir, "sub-a", "default_acquisition")

    result, _ = _run_morphologist_script(input_dir, output_dir)

    assert result == 0


def test_skip_logged_once_per_left_out_scan(tmp_path, pipeline_caplog):
    """sub-a left out: one [SKIP] record at LOG naming sub-a and default_acquisition, none for sub-b."""
    input_dir, output_dir = _morphologist_dirs(tmp_path, ["sub-a.nii.gz", "sub-b.nii.gz"])
    _write_graphs(output_dir, "sub-a", "default_acquisition")

    _run_morphologist_script(input_dir, output_dir)

    skips = [record.getMessage() for record in pipeline_caplog.records if "[SKIP]" in record.getMessage()]
    assert len(skips) == 1, f"expected one [SKIP] record, for sub-a: {skips}"
    assert "sub-a" in skips[0] and "default_acquisition" in skips[0], skips[0]
    pipeline_caplog.assert_logged(LOG, "[SKIP]")


# --- Stages 3, 5 and 6 rewrite their outputs on every run (user decision 2026-12-08) ------------------------------

STALE = "stale output of an earlier run\n"


def _files_below(folder):
    """The files below folder, sorted."""
    return sorted(path for path in Path(folder).rglob("*") if path.is_file())


def _run_config_script(tmp_path, crops, configs_root):
    """Run GenerateChampollionConfig on crops into configs_root (mkdir in-process, dataset folder tmp_path)."""
    script = GenerateChampollionConfig()
    _parse_or_fail(script, [str(crops), "--dataset", "test_dataset", "--output", str(configs_root)])
    with (
        patch.object(script, "execute_command", side_effect=fake_execute_command),
        patch("champollion_pipeline.generate_champollion_config.find_dataset_folder", return_value=str(tmp_path)),
    ):
        script.run()


def test_config_stage_rewrites_existing_configs(tmp_path):
    """stage 3 replaces each file an earlier run left at a configuration path of the current run.

    REQ-OVERWRITE-BDRABCZUK-65FEBE96997F.
    """
    crops = tmp_path / "crops"
    make_crop(crops, "S.C.-sylv.", "L")
    configs_root = tmp_path / "configs"
    _run_config_script(tmp_path, crops, configs_root)
    first_run = {path: path.read_text(encoding="utf-8") for path in _files_below(configs_root)}
    names = {path.name for path in first_run}
    assert "reference.yaml" in names, f"first run wrote no reference.yaml: {sorted(names)}"
    assert any(path.parent.name == "dataset_localization" for path in first_run), sorted(names)
    for path in first_run:
        path.write_text(STALE, encoding="utf-8")

    _run_config_script(tmp_path, crops, configs_root)

    kept_stale = [str(path) for path in first_run if path.read_text(encoding="utf-8") == STALE]
    assert kept_stale == [], f"stage 3 kept earlier files: {kept_stale}"


def test_combine_stage_rewrites_existing_embeddings(tmp_path):
    """stage 5 replaces a <region>_embeddings.csv already in --output_path with the current copy.

    REQ-OVERWRITE-BDRABCZUK-4912746CF857.
    """
    source = tmp_path / "source"
    region_dir = source / "SC-sylv_left"
    region_dir.mkdir(parents=True)
    fresh = "ID,dim1\nsub-01,0.5\n"
    (region_dir / "full_embeddings.csv").write_text(fresh, encoding="utf-8")
    output = tmp_path / "output"
    output.mkdir()
    combined = output / "SC-sylv_left_embeddings.csv"
    combined.write_text(STALE, encoding="utf-8")

    script = PutTogetherEmbeddings()
    _parse_or_fail(script, [str(source), "--output_path", str(output)])
    script.run()

    assert combined.read_text(encoding="utf-8") == fresh


def _run_snapshots_rendering(args, content):
    """Run GenerateSnapshots with the sulcal renderer writing content; return the renderer mock."""

    def _render(graph_path, out, *rest, **kwargs):
        Path(out).write_bytes(content)
        return out

    script = GenerateSnapshots()
    _parse_or_fail(script, args)
    with patch(_RENDER_SULCAL, side_effect=_render) as render:
        script.run()
    return render


def test_snapshots_stage_rerenders_existing_snapshots(tmp_path):
    """stage 6 renders again each snapshot an earlier run left at a snapshot path of the current run.

    REQ-OVERWRITE-BDRABCZUK-58B81CFBA0F2.
    """
    args = [*_one_subject_args(str(tmp_path)), "--sulcal-only"]
    output_dir = Path(args[args.index("--output_dir") + 1])
    _run_snapshots_rendering(args, b"earlier run")
    manifest = json.loads((output_dir / "snapshots_manifest.json").read_text(encoding="utf-8"))
    earlier = [Path(path) for path in manifest["snapshots"]]
    assert earlier, "first run rendered no snapshot"

    render = _run_snapshots_rendering(args, b"current run")

    assert render.call_count == len(earlier)
    assert [path.read_bytes() for path in earlier] == [b"current run"] * len(earlier)
