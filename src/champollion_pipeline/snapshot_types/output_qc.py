"""Stage 6 output QC: the snapshot files one run expects, checked on the disk after the snapshot steps.

Each step registers its files before its render; ``compute_rows`` then gives one row per
expected file for ``output_qc.tsv``. The same expected files, plus the UMAP plots left out for want of a reference
model, are counted for the stage progress file ``progress.json`` (``SnapshotFileProgress``). Nothing here logs:
reporting sits in ``generate_snapshots`` (and the progress file writer in ``stage_progress``).
"""

import os
import os.path as osp
from collections.abc import Iterable, Sequence

from champollion_pipeline.stage_progress import write_progress

OUTPUT_QC_FILENAME = "output_qc.tsv"
MISSING_SNAPSHOT = "missing_snapshot"
EMPTY_SNAPSHOT = "empty_snapshot"


def _find_gap(path: str) -> str:
    """Return the reason the snapshot file ``path`` is unusable, empty text when it holds one or more bytes."""
    if not osp.isfile(path):
        return MISSING_SNAPSHOT
    return EMPTY_SNAPSHOT if osp.getsize(path) == 0 else ""


class SnapshotsOutputQC:
    """Expected snapshot files of one run, each file once, in expectation order."""

    def __init__(self) -> None:
        self._paths: dict[str, str] = {}

    def expect(self, path: str) -> None:
        """Register the snapshot file ``path``; a file name already registered is a no-op."""
        self._paths.setdefault(osp.basename(path), path)

    def expect_each(self, paths: Iterable[str]) -> list[str]:
        """Register each of ``paths`` in order (``expect``); return them as a list. O(n)."""
        paths = list(paths)
        for path in paths:
            self.expect(path)
        return paths

    def expected_paths(self) -> list[str]:
        """Return the registered paths in expectation order, one per file name."""
        return list(self._paths.values())

    def compute_rows(self) -> list[dict[str, object]]:
        """Return one {check, qc, reason} row per expected file, from the disk at call time."""
        rows = []
        for check, path in self._paths.items():
            reason = _find_gap(path)
            rows.append({"check": check, "qc": 0 if reason else 1, "reason": reason})
        return rows


class SnapshotFileProgress:
    """Snapshot file counts of one stage 6 run in <folder>/progress.json; idle until start.

    Idle (before ``start``), every method writes nothing and returns the zero counts, so a step run on its own leaves
    no progress.json. After ``start``, each write raises exactly one count by one and total never changes.
    """

    def __init__(self) -> None:
        self._folder: str | os.PathLike | None = None
        self._expected: dict[str, str] = {}
        self._settled: set[str] = set()
        self._skipped_plots = 0
        self._counts = {"total": 0, "done": 0, "failed": 0, "skipped": 0}

    @property
    def skipped_plots(self) -> int:
        """The planned number of UMAP plots left out (0 while idle)."""
        return self._skipped_plots

    def counts(self) -> dict[str, int]:
        """Return a copy of the counts {"total", "done", "failed", "skipped"}."""
        return dict(self._counts)

    def start(self, folder: str | os.PathLike, expected: Sequence[str], skipped_plots: int) -> dict[str, int]:
        """Fix total = expected file names + skipped_plots, write it with done, failed and skipped at 0; return counts.

        ``expected`` is keyed by file name, the first path kept (as ``SnapshotsOutputQC.expect``). Called once per run.
        """
        assert skipped_plots >= 0, "SnapshotFileProgress.start pre: skipped_plots >= 0"
        self._folder = folder
        self._expected = {}
        for path in expected:
            self._expected.setdefault(osp.basename(path), path)
        self._settled = set()
        self._skipped_plots = skipped_plots
        self._counts = {"total": len(self._expected) + skipped_plots, "done": 0, "failed": 0, "skipped": 0}
        self._write()
        result = self.counts()
        assert result["done"] == 0, 'SnapshotFileProgress.start post: result["done"] == 0'
        assert result["failed"] == 0, 'SnapshotFileProgress.start post: result["failed"] == 0'
        assert result["skipped"] == 0, 'SnapshotFileProgress.start post: result["skipped"] == 0'
        assert result["total"] >= skipped_plots, 'SnapshotFileProgress.start post: result["total"] >= skipped_plots'
        return result

    def settle(self, paths: Iterable[str]) -> dict[str, int]:
        """Count each expected, not yet settled file of ``paths``: done when it holds bytes, else failed; one write
        each. Other paths, or an idle counter: nothing. Return the counts. O(len(paths))."""
        if self._folder is not None:
            for path in paths:
                self._settle_one(path)
        result = self.counts()
        assert result["done"] + result["failed"] + result["skipped"] <= result["total"], (
            'SnapshotFileProgress.settle post: result["done"] + result["failed"] + result["skipped"] <= result["total"]'
        )
        return result

    def skip_plots(self) -> dict[str, int]:
        """Raise skipped one by one up to the planned skipped plots, one write each; later calls: nothing."""
        while self._folder is not None and self._counts["skipped"] < self._skipped_plots:
            self._counts["skipped"] += 1
            self._write()
        result = self.counts()
        assert result["done"] + result["failed"] + result["skipped"] <= result["total"], (
            "SnapshotFileProgress.skip_plots post: "
            'result["done"] + result["failed"] + result["skipped"] <= result["total"]'
        )
        return result

    def finish(self) -> dict[str, int]:
        """Settle every expected file still open, then the skipped plots, so done + failed + skipped == total."""
        self.settle(list(self._expected.values()))
        self.skip_plots()
        result = self.counts()
        assert result["done"] + result["failed"] + result["skipped"] == result["total"], (
            'SnapshotFileProgress.finish post: result["done"] + result["failed"] + result["skipped"] == result["total"]'
        )
        return result

    def _settle_one(self, path: str) -> None:
        """Count one file when it is expected and not yet settled, and write the counts."""
        name = osp.basename(path)
        if name not in self._expected or name in self._settled:
            return
        self._settled.add(name)
        self._counts["failed" if _find_gap(path) else "done"] += 1
        self._write()

    def _write(self) -> None:
        """Write the counts to the progress file; a failed write (logged by write_progress) changes nothing."""
        write_progress(self._folder, **self._counts)
