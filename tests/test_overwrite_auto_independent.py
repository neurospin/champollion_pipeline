"""main.py --overwrite and --auto are independent options (TASK-OVERWRITE-BDRABCZUK-483718D21D07).

User decision 2026-12-08: the independence Requirement goes in this Task after TASK-AUTO landed (WIP 084c212).
REQ-OVERWRITE-BDRABCZUK-F9563FCC1142 is stated over the stage command lines main.py builds. The change one option
makes is the arguments it adds to and removes from a stage command line, counted with their repeats; it must be the
same whether or not the other option is given.

Two views of the same rule: main() run end to end with stages 1 and 2 enabled and their scripts mocked (the harness
of the --auto tests), and the build_args of each of the six stage classes called on one configuration inside and
outside an --auto block. Both may pass today: they pin the rule for later changes of either option.
"""

import copy
import logging
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import pytest

from champollion_pipeline.cli import PipelineOrchestrator
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.input_kind_choice import auto_choices
from tests.main_input_autodetect_harness import (
    MORPHOLOGIST_6,
    STAGE1,
    STAGE2,
    _batch,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _write_t1,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

OVERWRITE = "--overwrite"
AUTO = "--auto"
STAGES_RUN = (STAGE1, STAGE2)
_LOGGER = logging.getLogger("test_overwrite_auto_independent")


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _change(without, with_option):
    """The arguments an option adds to and removes from one command line, counted with their repeats."""
    before, after = Counter(without), Counter(with_option)
    return (sorted((after - before).elements()), sorted((before - after).elements()))


def _assert_independent(argv_of, names):
    """argv_of(is_overwrite, is_auto)[name] is a stage command line; each option makes the same change either way."""
    lines = {
        (is_overwrite, is_auto): argv_of(is_overwrite, is_auto)
        for is_overwrite in (False, True)
        for is_auto in (False, True)
    }
    for name in names:
        overwrite_alone = _change(lines[(False, False)][name], lines[(True, False)][name])
        overwrite_with_auto = _change(lines[(False, True)][name], lines[(True, True)][name])
        assert overwrite_alone == overwrite_with_auto, (name, OVERWRITE, overwrite_alone, overwrite_with_auto)
        auto_alone = _change(lines[(False, False)][name], lines[(False, True)][name])
        auto_with_overwrite = _change(lines[(True, False)][name], lines[(True, True)][name])
        assert auto_alone == auto_with_overwrite, (name, AUTO, auto_alone, auto_with_overwrite)


def test_main_overwrite_and_auto_change_stage_command_lines_independently(main_module, monkeypatch, tmp_path):
    """REQ-OVERWRITE-BDRABCZUK-F9563FCC1142: main() on a T1 input, stages 1 and 2, each option with and without the
    other; each option changes the stage 1 and stage 2 command lines in the same way."""
    _batch(monkeypatch)
    raw = tmp_path / "raw"
    _write_t1(raw / "sub-01.nii.gz")
    # The stage 1 script is mocked: the subjects folder it would write must exist for stage 2 to pass validation.
    # A config-less run writes stage 1 below <data_path>/<input folder name>, not below the input
    # (REQ-OUTDEFAULT-BDRABCZUK-C0786A4E9D4E).
    Path(_stop_config(main_module, tmp_path, raw).data_path, raw.name).joinpath(*MORPHOLOGIST_6).mkdir(parents=True)

    def argv_of(is_overwrite, is_auto):
        options = [OVERWRITE] * is_overwrite + [AUTO] * is_auto
        status, argv = _run_stages(main_module, monkeypatch, _stop_config(main_module, tmp_path, raw), *options)
        assert status == 0, (options, status)
        assert sorted(argv) == sorted(STAGES_RUN), (options, sorted(argv))
        return argv

    _assert_independent(argv_of, STAGES_RUN)


def _stage_config(tmp_path: Path) -> PipelineConfig:
    """One configuration whose six stages all build a command line (explicit models path, no Hugging Face)."""
    config = PipelineConfig(models_path=str(tmp_path / "models"), outputs_path=str(tmp_path / "outputs"))
    dataset = config.dataset
    dataset.input_path = str(tmp_path / "raw")  # noqa: V101
    dataset.datasets_root = str(tmp_path / "DS")  # noqa: V101
    dataset.name = "DS"  # noqa: V101
    dataset.hf_enabled = False  # noqa: V101
    return config


def test_stage_build_args_overwrite_and_auto_independent(tmp_path):
    """REQ-OVERWRITE-BDRABCZUK-F9563FCC1142: build_args of each stage class, dataset.overwrite false and true, outside
    and inside an --auto block (auto_choices); each option changes each stage command line in the same way."""
    base = _stage_config(tmp_path)
    registry = PipelineOrchestrator.STAGE_REGISTRY

    def argv_of(is_overwrite, is_auto):
        config = copy.deepcopy(base)
        config.dataset.overwrite = is_overwrite
        with auto_choices() if is_auto else nullcontext():
            return {
                name: list(cls(name, copy.deepcopy(config), _LOGGER).build_args()) for name, cls in registry.items()
            }

    _assert_independent(argv_of, sorted(registry))
