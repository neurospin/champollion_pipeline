"""Stage 2 receives the graph selection values of the dataset (TASK-ARGDISC-BDRABCZUK-A0035E016385).

REQ-ARGDISC-BDRABCZUK-DA716F81250C: champollion-pipeline passes run_cortical_tiles each non-empty value of the
DatasetConfig fields session, run and analysis as the value of the run_cortical_tiles option of the same name.

RunCorticalTiles is replaced by a MagicMock in its own module, so RunCorticalTilesStage.execute() only builds the
argv; the test reads that argv in either the '--opt=V' or the '--opt V' form.
"""

import pytest

from tests.main_stage_helpers import load_main_module, option_values, tiles_config, tiles_stage_argv

pytestmark = pytest.mark.unit  # noqa: V107

# One distinct regex per graph selection field, each matching its own folder prefix.
SELECTION_VALUES = {"session": "ses-1", "run": "run-0[12]", "analysis": "ana-a"}


@pytest.fixture(scope="module")
def main_module():
    return load_main_module("_champollion_main_stage2_graph_selection_under_test")


@pytest.mark.parametrize("field_name", sorted(SELECTION_VALUES))
def test_stage2_passes_graph_selection_value(main_module, field_name):
    """A non-empty dataset.<field> reaches run_cortical_tiles once, as the value of its --<field> option."""
    config = tiles_config(main_module)
    value = SELECTION_VALUES[field_name]
    setattr(config.dataset, field_name, value)

    argv = tiles_stage_argv(main_module, config, "test_main_stage2_graph_selection")

    assert option_values(argv, f"--{field_name}") == [value], (
        f"REQ-ARGDISC-BDRABCZUK-DA716F81250C: dataset.{field_name}={value!r} must reach run_cortical_tiles as "
        f"--{field_name} {value!r}; stage argv was {argv!r}"
    )
