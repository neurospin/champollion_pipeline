"""Snapshots stage 6 reports its progress by snapshot file (TASK-GUI-BDRABCZUK-862560C4AE24).

User answers 2026-12-03: stage 6 has no per-subject loop, so it counts snapshot files (one unit per plot), not
subjects; the counts go in a separate snapshots object of its run_status.json row, like stage 4 folds; the expected
file list and the total are fixed before the first render. The counts travel through the stage progress file
(progress.json in the stage output folder, stage_progress.py): total = expected snapshot files plus skipped UMAP
plots, done = written files, failed = lost files (output QC qc 0), skipped = UMAP plots of an embeddings CSV with no
UMAP reference model.

No Anatomist and no fitted UMAP: the sulcal and tiles renders are stand-ins writing their files, the UMAP model load
returns a stand-in model. Each stand-in takes a snapshot of progress.json when its render starts. The run_status.json
row tests live in tests/test_run_status_snapshots.py.
"""

import os
from pathlib import Path
from unittest.mock import patch

from champollion_pipeline.generate_snapshots import find_completed_regions
from champollion_pipeline.stage_progress import read_progress
from tests.test_generate_snapshots import (
    _LOAD_UMAP_MODEL,
    _RENDER_SULCAL,
    _RENDER_TILES,
    _all_steps_args,
    _embeddings_csv,
    _RecordingUmapModel,
    _run_snapshots,
    _umap_reference,
)

PNG_BYTES = b"\x89PNG"
SULCAL_LEFT = "sulcal_graph_left.png"
SULCAL_RIGHT = "sulcal_graph_right.png"
TILES_LEFT = "tiles_masks_left.png"
UMAP_PLOT = "umap"


def _counts(total: int, done: int, failed: int, skipped: int) -> dict[str, int]:
    return {"total": total, "done": done, "failed": failed, "skipped": skipped}


def _as_dict(counts) -> dict[str, int] | None:
    return None if counts is None else counts.as_dict()


class _Renders:
    """Render stand-ins writing each snapshot file, except those named in gone (none) or hollow (zero bytes).

    seen keeps, in render order, (file name, progress.json counts found when the render of that file starts).
    """

    def __init__(self, output: Path, gone=(), hollow=(), raising=False):
        self.output = output
        self.gone = set(gone)
        self.hollow = set(hollow)
        self.raising = raising
        self.seen: list[tuple[str, dict[str, int] | None]] = []

    def _see(self, name: str) -> None:
        self.seen.append((name, _as_dict(read_progress(self.output))))

    def _write(self, path: str) -> str:
        name = os.path.basename(path)
        if name not in self.gone:
            Path(path).write_bytes(b"" if name in self.hollow else PNG_BYTES)
        return path

    def sulcal(self, graph_path, out, *args, **kwargs):
        self._see(os.path.basename(out))
        if self.raising:
            raise RuntimeError("synthetic render failure")
        return self._write(out)

    def tiles(self, crops_dir, out, size, **kwargs):
        base = os.path.splitext(out)[0]
        completed = find_completed_regions(crops_dir)
        paths = [f"{base}_{hemi}.png" for hemi in ("left", "right") if completed[hemi]]
        for path in paths:
            self._see(os.path.basename(path))
        return [self._write(path) for path in paths]

    def umap(self) -> None:
        self._see(UMAP_PLOT)


def _run(temp_dir, args, **renders_options) -> tuple[_Renders, dict[str, int] | None]:
    """Run GenerateSnapshots with the render stand-ins; return them and the progress.json counts after the run."""
    output = Path(temp_dir) / "out"
    renders = _Renders(output, **renders_options)
    with (
        patch(_RENDER_SULCAL, side_effect=renders.sulcal),
        patch(_RENDER_TILES, side_effect=renders.tiles),
        patch(_LOAD_UMAP_MODEL, return_value=_RecordingUmapModel(on_transform=renders.umap)),
    ):
        _run_snapshots(args)
    return renders, _as_dict(read_progress(output))


def _add_umap_csv(temp_dir, region: str, hemi: str, *, reference: bool) -> None:
    """Add a region and hemisphere embeddings CSV holding sub-01, with or without its UMAP reference model."""
    _embeddings_csv(os.path.join(temp_dir, "embeddings"), region, hemi, [("sub-01", 0.3, 0.4)])
    if reference:
        _umap_reference(os.path.join(temp_dir, "reference"), region, hemi)


def _umap_only_args(temp_dir) -> list[str]:
    """The UMAP inputs of _all_steps_args (S.Or. left, with its reference model) and --umap-only."""
    return [*_all_steps_args(temp_dir), "--umap-only"]


def _seen_counts(renders: _Renders) -> list[dict[str, int] | None]:
    return [counts for _, counts in renders.seen]


# --- total fixed before the first render (REQ-RUNSTATUS-BDRABCZUK-01C3B33EF155) ---


def test_progress_total_before_first_render(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-01C3B33EF155: 2 sulcal, 1 tiles and 1 UMAP files expected."""
    renders, _ = _run(temp_dir, _all_steps_args(temp_dir))

    assert renders.seen[0] == (SULCAL_LEFT, _counts(4, 0, 0, 0))


def test_progress_total_counts_skipped_umap_plot(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-01C3B33EF155: a CSV with no UMAP reference model adds one skipped plot to total."""
    args = _all_steps_args(temp_dir)
    _add_umap_csv(temp_dir, "S.Or.", "right", reference=False)

    renders, _ = _run(temp_dir, args)

    assert renders.seen[0] == (SULCAL_LEFT, _counts(5, 0, 0, 0))


# --- done raised per written file (REQ-RUNSTATUS-BDRABCZUK-C59B8921DBFC) ---


def test_done_raised_after_each_written_file(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-C59B8921DBFC."""
    renders, final = _run(temp_dir, _all_steps_args(temp_dir))

    assert [name for name, _ in renders.seen] == [SULCAL_LEFT, SULCAL_RIGHT, TILES_LEFT, UMAP_PLOT]
    assert _seen_counts(renders) == [_counts(4, 0, 0, 0), _counts(4, 1, 0, 0), _counts(4, 2, 0, 0), _counts(4, 3, 0, 0)]
    assert final == _counts(4, 4, 0, 0)


def test_done_raised_between_umap_plots(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-C59B8921DBFC: each UMAP plot raises done before the next plot is projected."""
    args = _umap_only_args(temp_dir)
    _add_umap_csv(temp_dir, "S.Or.", "right", reference=True)

    renders, final = _run(temp_dir, args)

    assert _seen_counts(renders) == [_counts(2, 0, 0, 0), _counts(2, 1, 0, 0)]
    assert final == _counts(2, 2, 0, 0)


# --- failed raised per lost file (REQ-RUNSTATUS-BDRABCZUK-A76BAC216E3F) ---


def test_failed_raised_for_missing_file(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-A76BAC216E3F: a render that writes no file."""
    renders, final = _run(temp_dir, _all_steps_args(temp_dir), gone=(SULCAL_LEFT,))

    assert _seen_counts(renders) == [_counts(4, 0, 0, 0), _counts(4, 0, 1, 0), _counts(4, 1, 1, 0), _counts(4, 2, 1, 0)]
    assert final == _counts(4, 3, 1, 0)


def test_failed_raised_for_empty_file(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-A76BAC216E3F: a render that writes a zero-byte file."""
    renders, final = _run(temp_dir, _all_steps_args(temp_dir), hollow=(TILES_LEFT,))

    assert renders.seen[-1] == (UMAP_PLOT, _counts(4, 2, 1, 0))
    assert final == _counts(4, 3, 1, 0)


def test_failed_raised_for_raising_render(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-A76BAC216E3F: a render that raises loses its file."""
    renders, final = _run(temp_dir, [*_all_steps_args(temp_dir), "--sulcal-only"], raising=True)

    assert _seen_counts(renders) == [_counts(2, 0, 0, 0), _counts(2, 0, 1, 0)]
    assert final == _counts(2, 0, 2, 0)


# --- skipped raised per UMAP plot without reference model (REQ-RUNSTATUS-BDRABCZUK-941B8FA10798) ---


def test_skipped_raised_for_umap_plot_without_reference_model(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-941B8FA10798."""
    args = _umap_only_args(temp_dir)
    _add_umap_csv(temp_dir, "S.Or.", "right", reference=False)

    _, final = _run(temp_dir, args)

    assert final == _counts(2, 1, 0, 1)


# --- total unchanged, counts sum to total (REQ-RUNSTATUS-BDRABCZUK-4F28ACD67F6E, -7286A97133A6) ---


def _run_mixed(temp_dir) -> tuple[_Renders, dict[str, int] | None]:
    """All steps, the right sulcal file lost, one UMAP CSV with no reference model: 4 files and 1 skipped plot."""
    args = _all_steps_args(temp_dir)
    _add_umap_csv(temp_dir, "S.Or.", "right", reference=False)
    return _run(temp_dir, args, gone=(SULCAL_RIGHT,))


def test_total_unchanged_after_first_write(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-4F28ACD67F6E."""
    renders, final = _run_mixed(temp_dir)

    observed = [*_seen_counts(renders), final]
    assert None not in observed, "stage 6 wrote no progress.json before a render or after the run"
    assert {counts["total"] for counts in observed} == {5}


def test_counts_sum_to_total_after_run(temp_dir):
    """REQ-RUNSTATUS-BDRABCZUK-7286A97133A6."""
    _, final = _run_mixed(temp_dir)

    assert final is not None, "stage 6 wrote no progress.json"
    assert final["done"] + final["failed"] + final["skipped"] == final["total"]
    assert final == _counts(5, 3, 1, 1)
