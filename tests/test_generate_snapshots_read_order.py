"""Snapshots stage read order and the subject and graph each sulcal snapshot shows.

TASK-SNAPSHOTS-BDRABCZUK-868D84676983, Defect DEF-SNAPSHOTS-BDRABCZUK-DF2FB7B0B0B0 (user decision 2026-11-27).
"""

import os
from pathlib import Path
from unittest.mock import patch

from champollion_pipeline.generate_snapshots import GenerateSnapshots, find_completed_regions
from tests.log_assertions import OUTPUT

_RENDER_SULCAL = "champollion_pipeline.generate_snapshots.generate_sulcal_graph_snapshot"
_TILES_LISTDIR = "champollion_pipeline.snapshot_types.tiles.os.listdir"
SNAPSHOTS_LOGGER = "champollion_pipeline.generate_snapshots"


def _subject(morph_dir, subject, graphs=("L", "R")):
    """Create one Morphologist subject with the given labelled sulcal graph sides and both white meshes; return the
    graphs (unlabelled graphs are missing for the input QC, REQ-SCANKEY-BDRABCZUK-2645540071B8)."""
    analysis = Path(morph_dir) / subject / "t1mri" / "default_acquisition" / "0"
    (analysis / "folds" / "3.1" / "default_session_auto").mkdir(parents=True)
    (analysis / "segmentation" / "mesh").mkdir(parents=True)
    for side in ("L", "R"):
        (analysis / "segmentation" / "mesh" / f"{subject}_{side}white.gii").touch()
    paths = {}
    for side in graphs:
        paths[side] = analysis / "folds" / "3.1" / "default_session_auto" / f"{side}sulci_{subject}.arg"
        paths[side].touch()
    return {side: str(path) for side, path in paths.items()}


def _write_snapshot(graph_path, out, *args, **kwargs):
    """Render stand-in writing a non-empty file, so the stage output QC finds the snapshot."""
    Path(out).write_bytes(b"png")
    return out


def _run_sulcal_only(morph_dir, output_dir):
    """Run the sulcal step without --subject; return the graph paths rendered, in call order."""
    script = GenerateSnapshots()
    script.parse_args(["--output_dir", str(output_dir), "--morphologist_dir", str(morph_dir), "--sulcal-only"])
    with patch(_RENDER_SULCAL, side_effect=_write_snapshot) as render:
        script.run()
    return [str(call.args[0]) for call in render.call_args_list]


class TestSulcalSubjectOrder:
    """REQ (system): without --subject, the first kept subject in natural order of subject names is rendered."""

    def test_first_kept_subject_in_natural_order(self, tmp_path):
        morph = tmp_path / "morphologist"
        _subject(morph, "sub-1", graphs=("L",))  # excluded by the input QC: no right graph
        _subject(morph, "sub-10")
        kept_first = _subject(morph, "sub-2")

        rendered = _run_sulcal_only(morph, tmp_path / "out")

        assert sorted(rendered) == sorted(kept_first.values())


class TestCompletedRegionsOrder:
    """REQ (system): find_completed_regions sorts the region names, whatever the listing order."""

    def test_regions_sorted_whatever_the_listing_order(self, tmp_path):
        for name in ("alpha", "middle", "zebra"):
            mask_dir = tmp_path / name / "mask"
            mask_dir.mkdir(parents=True)
            (mask_dir / "Lmask_skeleton.nii.gz").touch()
            (mask_dir / "Rmask_skeleton.nii.gz").touch()
        listdir = os.listdir

        with patch(_TILES_LISTDIR, side_effect=lambda path: sorted(listdir(path), reverse=True)):
            result = find_completed_regions(str(tmp_path))

        assert result == {"left": ["alpha", "middle", "zebra"], "right": ["alpha", "middle", "zebra"]}


class TestSulcalSnapshotNaming:
    """REQ (system): one OUTPUT record per rendered sulcal snapshot names the subject, the graph and the snapshot."""

    def test_each_sulcal_snapshot_names_subject_and_graph(self, tmp_path, pipeline_caplog):
        morph = tmp_path / "morphologist"
        graphs = _subject(morph, "sub-01")
        output_dir = tmp_path / "out"

        _run_sulcal_only(morph, output_dir)

        for side, hemi in (("L", "left"), ("R", "right")):
            snapshot = str(output_dir / f"sulcal_graph_{hemi}.png")
            records = [
                record
                for record in pipeline_caplog.records
                if record.levelno == OUTPUT and graphs[side] in record.getMessage()
            ]
            assert len(records) == 1, f"expected one OUTPUT record naming {graphs[side]}"
            message = records[0].getMessage()
            assert records[0].name == SNAPSHOTS_LOGGER
            assert snapshot in message
            assert "sub-01" in message.replace(graphs[side], "").replace(snapshot, "")
