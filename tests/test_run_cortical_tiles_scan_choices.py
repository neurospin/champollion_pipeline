"""Stage 2 --scan-choices: per named subject folder, the --graphs map keeps the graphs of its line's acquisition alone.

TASK-ARGDISC-BDRABCZUK-1975F8F58041, user decision 2026-11-30 15:08 (Q1 "One prompt per subject"): "a stage 2 option
that receives it, so stage 2 builds the graphs map from it". The option is named --scan-choices, as main.py's; the file
is a TSV with participant_id and acquisition columns (tests/acquisition_choice_fixtures.scan_choices_file).

- REQ-ARGDISC-BDRABCZUK-7DC95BA82CE0: in non-BIDS mode, given a --scan-choices file, run_cortical_tiles omits from the
  --graphs file each graph of a subject folder named in that file whose acquisition folder differs from its line's.

TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F (user decision 2026-11-30 14:08): the --graphs map keys a classic scan by its scan
key, cortical_tiles' session key of the checkout (_crop_key), never restated here.

Trees: names only (tests/classic_acquisition_fixtures.py), made-up subject ids; the crop subprocess is mocked.
"""

from pathlib import Path

import pytest

from tests.acquisition_choice_fixtures import SCAN_CHOICES_OPTION, scan_choices_file
from tests.classic_acquisition_fixtures import DISCOVERY_GRAPH_FOLDER, _add_scan
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.test_run_cortical_tiles_classic_scan_qc import _crop_key
from tests.test_run_cortical_tiles_graph_discovery import _output, _parsed, _run

pytestmark = pytest.mark.unit  # noqa: V107

SIDES = ("L", "R")


def _acquisition_of(graph: str) -> str:
    """The acquisition folder name of a classic graph path <subject>/t1mri/<acquisition>/..."""
    parts = Path(graph).parts
    return parts[parts.index("t1mri") + 1]


def test_scan_choices_keeps_line_acquisition_per_subject(tmp_path):
    """aa01 and aa02 both hold 3TV10 and 3TV11; lines aa01 -> 3TV11, aa02 -> 3TV10: each side of each subject folder
    keeps that folder alone, listed under the scan key of that folder."""
    subjects = tmp_path / "subjects"
    for subject in ("aa01", "aa02"):
        for acquisition in ("3TV10", "3TV11"):
            _add_scan(subjects, subject, acquisition)
    picks = {"aa01": "3TV11", "aa02": "3TV10"}
    choices = scan_choices_file(tmp_path / "choices.tsv", picks)

    graphs = _run(_parsed(subjects, _output(tmp_path), SCAN_CHOICES_OPTION, str(choices))).single_map()

    for subject, acquisition in picks.items():
        key = _crop_key(subjects, subject, acquisition, DISCOVERY_GRAPH_FOLDER)
        folder = (subjects / subject).resolve()
        for side in SIDES:
            held = [Path(graph) for entry in graphs.values() for graph in entry.get(side, [])]
            kept = [_acquisition_of(str(graph)) for graph in held if folder in graph.parents]
            assert kept == [acquisition], f"{subject} {side}: {kept}, expected [{acquisition!r}]: {graphs}"
            listed = [_acquisition_of(graph) for graph in graphs.get(key, {}).get(side, [])]
            assert listed == [acquisition], f"{key} {side}: {listed}, expected [{acquisition!r}]: {graphs}"
