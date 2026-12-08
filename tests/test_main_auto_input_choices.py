"""main.py --auto on the input kind and subjects folder choices: a mixed input takes the Morphologist outputs, T1 files
below sourcedata with no graph take t1, several subjects folders take the first one in sorted order.

Task TASK-AUTO-BDRABCZUK-C7506867BC58; user decision 2026-12-07 (plan question 2): any .arg anywhere means
Morphologist. Each case runs without a terminal on one stream and on a terminal that has no answer to give.
Requirements: one per test below (alm links on the Task root).
Harness: tests/main_input_autodetect_harness.py.
"""

import os

import pytest

from tests.main_input_autodetect_harness import (
    INPUT_KIND_OPTION,
    _both_dataset,
    _candidates,
    _config,
    _effective_config,
    _main_module_under_test,
    _sourcedata_dataset,
    _streams,
    _two_outputs_dataset,
)

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
AUTO_TTYS = pytest.mark.parametrize(
    "ttys",
    [(False, True), (True, False), (True, True)],
    ids=["stdin_not_tty", "stdout_not_tty", "terminal"],
)


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


@AUTO_TTYS
def test_auto_mixed_input_takes_morphologist(main_module, monkeypatch, tmp_path, ttys):
    """--auto, T1 files and Morphologist outputs: dataset.input_kind is morphologist
    (REQ-AUTO-BDRABCZUK-A33341AC9ABA)."""
    _streams(monkeypatch, *ttys)
    config = _config(main_module, tmp_path, _both_dataset(tmp_path))
    effective = _effective_config(main_module, monkeypatch, config, AUTO_OPTION)
    assert effective.dataset.input_kind == "morphologist", f"input kind {effective.dataset.input_kind!r}"


@AUTO_TTYS
@pytest.mark.parametrize("kind", [None, "morphologist"], ids=["kind_unset", "kind_morphologist"])
def test_auto_several_subjects_folders_take_first(main_module, monkeypatch, tmp_path, ttys, kind):
    """--auto, two Morphologist outputs: dataset.morphologist_graphs is the first subjects folder in sorted order
    (REQ-AUTO-BDRABCZUK-CAE4296D88F7)."""
    _streams(monkeypatch, *ttys)
    root = _two_outputs_dataset(tmp_path)
    first_folder = _candidates(root)[0]
    assert first_folder == sorted(_candidates(root))[0]
    args = (INPUT_KIND_OPTION, kind, AUTO_OPTION) if kind else (AUTO_OPTION,)
    effective = _effective_config(main_module, monkeypatch, _config(main_module, tmp_path, root), *args)
    assert effective.dataset.morphologist_graphs == os.path.abspath(first_folder), (
        f"subjects folder {effective.dataset.morphologist_graphs!r}, expected {first_folder!r}"
    )


@AUTO_TTYS
def test_auto_sourcedata_input_takes_t1(main_module, monkeypatch, tmp_path, ttys):
    """--auto, T1 files below sourcedata and no Morphologist output: dataset.input_kind is t1
    (REQ-AUTO-BDRABCZUK-BBE9EB7C59C4)."""
    _streams(monkeypatch, *ttys)
    config = _config(main_module, tmp_path, _sourcedata_dataset(tmp_path))
    effective = _effective_config(main_module, monkeypatch, config, AUTO_OPTION)
    assert effective.dataset.input_kind == "t1", f"input kind {effective.dataset.input_kind!r}"
