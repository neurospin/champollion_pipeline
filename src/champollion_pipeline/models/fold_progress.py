"""Fold counts of the embeddings stage: raise one count of <folder>/progress.json by one."""

import os

from champollion_pipeline.stage_progress import write_progress


def save_raised_fold_count(folder: str | os.PathLike, counts: dict[str, int], key: str) -> dict[str, int]:
    """A copy of counts with key raised by one, written to <folder>/progress.json; counts itself is left unchanged."""
    assert key in ("done", "failed", "skipped"), (
        'EmbeddingsFoldProgress.save_raised_fold_count pre: key in ("done", "failed", "skipped")'
    )
    assert counts[key] >= 0, "EmbeddingsFoldProgress.save_raised_fold_count pre: counts[key] >= 0"
    result = {**counts, key: counts[key] + 1}
    write_progress(folder, **result)
    assert result[key] == counts[key] + 1, (
        "EmbeddingsFoldProgress.save_raised_fold_count post: result[key] == counts[key] + 1"
    )
    assert all(result[k] == counts[k] for k in counts if k != key), (
        "EmbeddingsFoldProgress.save_raised_fold_count post: all(result[k] == counts[k] for k in counts if k != key)"
    )
    return result
