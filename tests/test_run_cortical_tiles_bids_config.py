"""The bids key of the output-directory pipeline_loop_2mm.json follows the --bids flag of the current stage 2 run.

Finding F6 of the cortical_tiles bug-class audit (2026-12-09): a value left by an earlier --bids run on the same
output must not stick. Synthetic one-subject layout, crop step mocked.
"""

import json
import logging
from unittest.mock import patch

from tests.stage2_layout import (  # noqa: F401
    _stub_whole_brain_functions,  # noqa: V103 - autouse fixture
    parsed_script,
    stage_dirs_on_template,
)

_MODULE = "champollion_pipeline.run_cortical_tiles"


def _bids_at_launch(temp_dir, seeded_bids, *extra_args):
    """Run stage 2 on a config seeded with ``seeded_bids``; return the bids values read at each crop launch."""
    input_dir, output_dir, config_path = stage_dirs_on_template(temp_dir, {"bids": seeded_bids})
    script = parsed_script(input_dir, output_dir, *extra_args)
    seen = []

    def launch(*_args, **_kwargs):
        seen.append(json.loads(config_path.read_text()).get("bids"))
        return 0

    with (
        patch.object(script, "validate_paths", return_value=True),
        patch.object(script, "execute_command", side_effect=launch),
    ):
        script.run()
    assert seen, "generate_sulcal_regions.py was never launched"
    return seen


def test_plain_run_on_bids_true_config_sets_bids_false(temp_dir):
    """REQ-CTOPTS-BDRABCZUK-CAFD2BB17176: plain run: bids false at launch, though an earlier --bids run left true."""
    seen = _bids_at_launch(temp_dir, True)
    assert all(value is False for value in seen), seen


def test_bids_run_on_bids_false_config_sets_bids_true(temp_dir):
    """REQ-CTOPTS-BDRABCZUK-F5BBF8415E8E: with --bids: bids true at launch, though the existing config holds false."""
    seen = _bids_at_launch(temp_dir, False, "--bids")
    assert all(value is True for value in seen), seen


def test_plain_run_on_bids_true_config_warns_about_bids(temp_dir, pipeline_caplog):
    """REQ-CTOPTS-BDRABCZUK-3E886E8ED3E4: plain run on a config holding bids true: a WARNING naming bids."""
    _bids_at_launch(temp_dir, True)
    record = pipeline_caplog.assert_logged(logging.WARNING, "bids")
    assert record.name == _MODULE
