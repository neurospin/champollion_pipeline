"""Stage 6 with graphs that carry no labelling_set (Task TASK-SNAPUNLAB-BDRABCZUK-E9F961603AD0).

Defect DEF-SNAPUNLAB-BDRABCZUK-439D6935A3F7: a default run calls Morphologist without sulcal recognition, the input QC
gives every scan qc 0 with missing_sulcal_graph_<hemisphere> (REQ-SCANKEY-BDRABCZUK-48D01FCA4B54, kept), and stage 6
failed with exit 1 although the tiles snapshots were rendered.

USER DECISION 2026-12-10: labels are optional for the sulcal snapshots (REQ-SNAPUNLAB-BDRABCZUK-872127F49D92). Those
reasons alone no longer fail stage 6: the scan's sulcal snapshots are skipped with one WARNING, the tiles and UMAP
snapshots are made, and the stage succeeds when it rendered at least one snapshot. Other qc 0 reasons keep their effect.
"""

import logging
import os
from pathlib import Path

import pytest

from champollion_pipeline.generate_snapshots import FAILED_STATUS, PARTIAL_STATUS
from champollion_pipeline.snapshot_types.input_qc import (
    SnapshotsInputQC,
    report_exclusions,
)
from tests.log_assertions import FAIL
from tests.test_generate_snapshots import _embeddings_csv, _umap_reference
from tests.test_generate_snapshots_output_qc import (
    SULCAL_LEFT,
    TILES_LEFT,
    UMAP_PLOT,
    _messages_at,
    _run_stage,
)
from tests.test_generate_snapshots_scan_key import _unlabelled_graphs

pytestmark = pytest.mark.unit  # noqa: V107

BOTH_MISSING = ("missing_sulcal_graph_left", "missing_sulcal_graph_right")
# REQ-SNAPUNLAB-BDRABCZUK-AE8FA747307B lineage, reworded (USER DECISION 2026-12-21 10:53): the shared hint text of both
# unlabelled-graph warnings (stage 6 input QC, stage 2 whole-brain step).
HINT = "run stage 1 without --no-sulcal-recognition (add --overwrite if the graphs exist)"


def _write_report(output_dir, rows):
    """Write input_qc.tsv holding ``rows`` ({subject: reasons}; no reason = qc 1); return its path."""
    report = SnapshotsInputQC()
    for subject, reasons in rows.items():
        report.add_subject(subject)
        for reason in reasons:
            report.add_reason(subject, reason)
    os.makedirs(output_dir, exist_ok=True)
    return report.write(output_dir)


def _report_status(temp_dir, rows, _capture):
    """report_exclusions of a QC file holding ``rows`` (the capture fixture records its logs); return its status."""
    return report_exclusions(_write_report(os.path.join(temp_dir, "out"), rows), rows_expected=True)


def _warnings_with_hint(capture):
    return [message for message in _messages_at(capture, logging.WARNING) if HINT in message]


class TestReportExclusions:
    """REQ-SNAPUNLAB-BDRABCZUK-B0C7712A450C, 08FE984D058A, 42E213D71687: the QC report reading."""

    def test_only_missing_graph_reasons_give_status_0_without_fail(self, temp_dir, pipeline_caplog):
        status = _report_status(temp_dir, {"sub-01": BOTH_MISSING, "sub-02": BOTH_MISSING}, pipeline_caplog)

        assert status == 0
        assert not _messages_at(pipeline_caplog, FAIL)
        assert not _messages_at(pipeline_caplog, logging.ERROR)

    def test_one_warning_names_every_scan_and_the_stage_1_option(self, temp_dir, pipeline_caplog):
        _report_status(
            temp_dir, {"sub-01": BOTH_MISSING, "sub-02_3TV1": BOTH_MISSING[:1], "sub-03": ()}, pipeline_caplog
        )

        (message,) = _warnings_with_hint(pipeline_caplog)
        assert "sub-01" in message
        assert "sub-02_3TV1" in message
        assert "sub-03" not in message
        assert "champollion-morphologist" in message

    def test_no_warning_when_no_scan_misses_a_labelled_graph(self, temp_dir, pipeline_caplog):
        status = _report_status(temp_dir, {"sub-01": ()}, pipeline_caplog)

        assert status == 0
        assert not _warnings_with_hint(pipeline_caplog)

    def test_kept_and_missing_graph_scans_give_status_0(self, temp_dir, pipeline_caplog):
        assert _report_status(temp_dir, {"sub-01": (), "sub-02": BOTH_MISSING}, pipeline_caplog) == 0

    def test_other_reason_keeps_its_error_and_partial_status(self, temp_dir, pipeline_caplog):
        status = _report_status(
            temp_dir, {"sub-01": (), "sub-02": ("nonfinite_embedding_S.Or._left",)}, pipeline_caplog
        )

        assert status == PARTIAL_STATUS
        (error,) = _messages_at(pipeline_caplog, logging.ERROR)
        assert "sub-02" in error

    def test_other_reasons_alone_still_fail(self, temp_dir, pipeline_caplog):
        status = _report_status(temp_dir, {"sub-01": ("no graph found",)}, pipeline_caplog)

        assert status == FAILED_STATUS
        assert _messages_at(pipeline_caplog, FAIL)

    def test_missing_graph_reason_mixed_with_another_reason_is_excluded(self, temp_dir, pipeline_caplog):
        rows = {"sub-01": (*BOTH_MISSING[:1], "nonfinite_embedding_S.Or._left")}
        status = _report_status(temp_dir, rows, pipeline_caplog)

        assert status == FAILED_STATUS
        assert not _warnings_with_hint(pipeline_caplog)


def _crops(temp_dir):
    """One S.Or. crop region with both masks; return the cortical_tiles root."""
    crops = Path(temp_dir) / "cortical_tiles" / "crops" / "2mm"
    (crops / "S.Or." / "mask").mkdir(parents=True)
    for side in "LR":
        (crops / "S.Or." / "mask" / f"{side}mask_skeleton.nii.gz").touch()
    return str(crops.parent.parent)


def _unlabelled_run_args(temp_dir, *extra):
    """Unlabelled graphs of sub-01 and valid crops; return the command line."""
    morph = os.path.join(temp_dir, "morphologist")
    _unlabelled_graphs(morph, "sub-01", "default_acquisition")
    return [
        "--output_dir",
        os.path.join(temp_dir, "out"),
        "--morphologist_dir",
        morph,
        "--cortical_tiles_dir",
        _crops(temp_dir),
        *extra,
    ]


class TestRunWithUnlabelledGraphs:
    """REQ-SNAPUNLAB-BDRABCZUK-B0C7712A450C, 7B3687BC4801, 08FE984D058A, 42E213D71687: the generate_snapshots run."""

    def test_status_0_tiles_made_sulcal_skipped_one_warning(self, temp_dir, pipeline_caplog):
        status = _run_stage(_unlabelled_run_args(temp_dir))

        out = Path(temp_dir) / "out"
        assert status == 0
        assert (out / TILES_LEFT).is_file()
        assert not (out / SULCAL_LEFT).exists()
        (message,) = _warnings_with_hint(pipeline_caplog)
        assert "sub-01" in message
        assert not _messages_at(pipeline_caplog, FAIL)

    def test_input_qc_keeps_the_user_rule_row(self, temp_dir):
        _run_stage(_unlabelled_run_args(temp_dir))

        text = (Path(temp_dir) / "out" / "input_qc.tsv").read_text()
        assert "sub-01" in text
        assert ";".join(BOTH_MISSING) in text

    def test_umap_of_the_scan_is_still_made(self, temp_dir):
        embeddings = os.path.join(temp_dir, "embeddings")
        _embeddings_csv(embeddings, "S.Or.", "left", [("sub-01", 0.1, 0.2)])
        reference = os.path.join(temp_dir, "reference")
        _umap_reference(reference, "S.Or.", "left")

        status = _run_stage(
            _unlabelled_run_args(temp_dir, "--embeddings_dir", embeddings, "--reference_data_dir", reference)
        )

        assert status == 0
        assert (Path(temp_dir) / "out" / UMAP_PLOT).is_file()

    def test_nothing_rendered_still_fails(self, temp_dir, pipeline_caplog):
        args = _unlabelled_run_args(temp_dir, "--sulcal-only")

        assert _run_stage(args) == FAILED_STATUS
        assert _messages_at(pipeline_caplog, FAIL)
