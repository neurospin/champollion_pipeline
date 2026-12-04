"""Stage 2 QC rows of classic subject folders are keyed by the scan key, as in BIDS mode.

TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F, user decision 2026-12-03 10:45 (Q2): once the cortical_tiles gitlink is bumped,
cortical_tiles keys the crops of a classic graph held in a t1mri acquisition folder other than default_acquisition by
the subject folder plus that acquisition folder. The stage 2 input QC keys its rows the same way, so the output QC
finds each listed scan and a SENIOR-like run does not end with exit status 1; a --sk_qc_path row matches the scan key,
else the subject folder.

- REQ-ARGDISC-BDRABCZUK-DC148C768231: outside BIDS mode, without --path_to_graph, one input_qc.tsv row per scan key.
- REQ-ARGDISC-BDRABCZUK-862ACA0F429E: outside BIDS mode, with --path_to_graph, one input_qc.tsv row per scan key.
- REQ-ARGDISC-BDRABCZUK-2DF0EBC69578: outside BIDS mode, a crop subject CSV lists the scan of an output_qc.tsv row by
  a Subject cell equal to its participant_id.
- REQ-ARGDISC-BDRABCZUK-CECDCDF7445D: the --sk_qc_path row holding the participant_id of an input_qc.tsv row matches it.
- REQ-ARGDISC-BDRABCZUK-81DA6756472F: else the --sk_qc_path row holding the subject folder name of the scan matches.

The crop key spelling is cortical_tiles' own: the expected ids are skip_list.session_key of the checkout, never
restated here. Trees are names-only (tests/classic_acquisition_fixtures.py), made-up subject ids; aims.read is stubbed,
the crop subprocess and the mask step are mocked and lay the crop files of the listed keys.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
from cortical_tiles.brainvisa.utils.skip_list import session_key

from champollion_pipeline import run_cortical_tiles_inputs as inputs
from champollion_pipeline.derivatives_layout import DEFAULT_MASKS_VERSION
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.utils.cortical_tiles_config import INPUT_TYPES_DEFAULT, compute_versioned_crops_dir
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.classic_acquisition_fixtures import DEFAULT_GRAPH_FOLDER, DISCOVERY_GRAPH_FOLDER, SIDES, _add_scan
from tests.stage2_layout import _stub_whole_brain_functions, add_crops  # noqa: F401 - autouse fixture
from tests.stage2_skeletons import (  # noqa: F401 - the fixture overrides the conftest stub in this file
    _stub_stage2_skeletons,
    skeleton_volume,
)

pytestmark = pytest.mark.unit  # noqa: V107

SKELETON_PATH = "t1mri/*/default_analysis/segmentation"  # where _add_scan lays the skeletons of each scan
MATCHED_GRAPH_PATH = f"t1mri/*/{DEFAULT_GRAPH_FOLDER}"
DEFAULT_ACQUISITION = "default_acquisition"
# aa01 holds the default acquisition folder alone (key: the subject folder); aa02 holds SENIOR-like 3TV0.
ONE_EACH = {"aa01": (DEFAULT_ACQUISITION,), "aa02": ("3TV0",)}
# aa02 holds two SENIOR-like acquisition folders: two scans of one subject folder.
TWO_FOR_AA02 = {"aa01": (DEFAULT_ACQUISITION,), "aa02": ("3TV0", "3TV5")}
REGIONS = ("S.C.-sylv.", "S.T.s.")
CROP_SCRIPT = "generate_sulcal_regions.py"
SK_QC_FILE = "sk_qc.tsv"
EXCLUDED = (0, "excluded_by_sk_qc")
PASSED = (1, "")


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage2_output_qc():
    """Run the real output QC: overrides the conftest fixture of the same name."""


def _tree(root: Path, acquisitions: dict[str, tuple[str, ...]], graph_folder: str) -> Path:
    """Lay ``acquisitions`` (subject folder -> its acquisition folders) below ``root``, graphs in ``graph_folder``."""
    for subject, names in acquisitions.items():
        for name in names:
            _add_scan(root, subject, name, graph_folder=graph_folder)
    return root


def _crop_key(root: Path, subject: str, acquisition: str, graph_folder: str) -> str:
    """cortical_tiles' session key of the L graph of the classic scan <subject>/t1mri/<acquisition>."""
    graph = root / subject / "t1mri" / acquisition / graph_folder / f"{SIDES[0]}{subject}.arg"
    return session_key(subject, str(graph), False)


def _crop_keys(root: Path, acquisitions: dict[str, tuple[str, ...]], graph_folder: str) -> list[str]:
    """The crop keys of every scan of ``acquisitions``, after checking the checkout keys a 3TV0 scan apart."""
    assert _crop_key(root, "aa02", "3TV0", graph_folder) != "aa02", (
        "the cortical_tiles checkout keys a classic acquisition graph by the subject alone: external/cortical_tiles "
        "is not bumped to the classic acquisition key (cortical_tiles TASK-ARGDISC-BDRABCZUK-603F3B14D076)"
    )
    return [_crop_key(root, subject, name, graph_folder) for subject, names in acquisitions.items() for name in names]


def _parsed(input_dir: Path, output_dir: Path, *extra_args: str) -> RunCorticalTiles:
    """A RunCorticalTiles parsed on the two folders, the skeleton wildcard and ``extra_args``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    script = RunCorticalTiles()
    script.parse_args([str(input_dir), str(output_dir), "--path_sk_with_hull", SKELETON_PATH, *extra_args])
    return script


def _input_rows(input_dir: Path, output_dir: Path, *extra_args: str) -> dict[str, tuple[int, str]]:
    """The input_qc.tsv rows the run would write, as {participant_id: (qc, reason)}; writes nothing."""
    script = _parsed(input_dir, output_dir, *extra_args)
    with (
        patch.object(script, "validate_paths", return_value=True),
        patch.object(inputs.aims, "read", return_value=skeleton_volume()),
    ):
        rows = script.compute_input_qc_rows()
    return {str(row["participant_id"]): (int(row["qc"]), str(row["reason"])) for row in rows}


def _sk_qc_file(path: Path, rows: dict[str, int]) -> Path:
    """A tab-separated --sk_qc_path file: participant_id and qc columns, one line per item of ``rows``."""
    path.write_text("".join(f"{name}\t{qc}\n" for name, qc in (("participant_id", "qc"), *rows.items())))
    return path


# ====================== input_qc.tsv rows keyed by scan key ======================


def test_classic_input_qc_rows_are_scan_keys_of_listed_graphs(tmp_path):
    """Without --path_to_graph, aa01 (default_acquisition) and aa02 (3TV0) give one row each, keyed by its crop key."""
    subjects = _tree(tmp_path / "subjects", ONE_EACH, DISCOVERY_GRAPH_FOLDER)
    expected = {key: PASSED for key in _crop_keys(subjects, ONE_EACH, DISCOVERY_GRAPH_FOLDER)}

    rows = _input_rows(subjects, tmp_path / "output")

    assert rows == expected, f"input_qc.tsv rows {rows}, expected {expected}"


def test_classic_input_qc_rows_are_scan_keys_of_matched_folders(tmp_path):
    """With --path_to_graph, aa02's 3TV0 and 3TV5 give two rows, each keyed by its crop key, beside aa01's row."""
    subjects = _tree(tmp_path / "subjects", TWO_FOR_AA02, DEFAULT_GRAPH_FOLDER)
    expected = {key: PASSED for key in _crop_keys(subjects, TWO_FOR_AA02, DEFAULT_GRAPH_FOLDER)}
    assert len(expected) == 3, f"three scans, three crop keys expected: {sorted(expected)}"

    rows = _input_rows(subjects, tmp_path / "output", "--path_to_graph", MATCHED_GRAPH_PATH)

    assert rows == expected, f"input_qc.tsv rows {rows}, expected {expected}"


# ====================== --sk_qc_path rows: the scan key, else the subject folder ======================


def test_classic_sk_qc_row_of_scan_key_decides_that_scan(tmp_path):
    """A --sk_qc_path row naming aa02's 3TV0 crop key with qc 0 excludes that scan; aa01's row passes aa01."""
    subjects = _tree(tmp_path / "subjects", ONE_EACH, DISCOVERY_GRAPH_FOLDER)
    aa01, aa02 = _crop_keys(subjects, ONE_EACH, DISCOVERY_GRAPH_FOLDER)
    sk_qc = _sk_qc_file(tmp_path / SK_QC_FILE, {aa01: 1, aa02: 0})

    rows = _input_rows(subjects, tmp_path / "output", "--sk_qc_path", str(sk_qc))

    assert rows == {aa01: PASSED, aa02: EXCLUDED}, f"input_qc.tsv rows {rows}"


def test_classic_sk_qc_subject_folder_row_reaches_each_scan(tmp_path):
    """A --sk_qc_path row naming the subject folder aa02 with qc 0, no row per scan: both scans of aa02 excluded."""
    subjects = _tree(tmp_path / "subjects", TWO_FOR_AA02, DEFAULT_GRAPH_FOLDER)
    aa01, *aa02_scans = _crop_keys(subjects, TWO_FOR_AA02, DEFAULT_GRAPH_FOLDER)
    sk_qc = _sk_qc_file(tmp_path / SK_QC_FILE, {"aa01": 1, "aa02": 0})

    rows = _input_rows(subjects, tmp_path / "output", "--path_to_graph", MATCHED_GRAPH_PATH, "--sk_qc_path", str(sk_qc))

    expected = {aa01: PASSED, **dict.fromkeys(aa02_scans, EXCLUDED)}
    assert rows == expected, f"input_qc.tsv rows {rows}, expected {expected}"


# ====================== output_qc.tsv: the scans the crop subject CSVs list by crop key ======================


def test_classic_output_qc_passes_scans_listed_by_crop_key(tmp_path):
    """The crop step lists aa01 and aa02's 3TV0 scan by their crop keys: each output_qc.tsv row passes, exit 0."""
    subjects = _tree(tmp_path / "subjects", ONE_EACH, DISCOVERY_GRAPH_FOLDER)
    keys = _crop_keys(subjects, ONE_EACH, DISCOVERY_GRAPH_FOLDER)
    output = tmp_path / "output"
    script = _parsed(subjects, output, "--regions", *REGIONS)
    crops_dir = compute_versioned_crops_dir(str(output / DERIVATIVES_FOLDER), DEFAULT_MASKS_VERSION)

    def execute(command, *_args, **_kwargs):
        if any(CROP_SCRIPT in str(part) for part in command):
            add_crops(crops_dir, keys, REGIONS, INPUT_TYPES_DEFAULT)
        return 0

    def write_masks(_output_abs):
        add_crops(crops_dir, keys, REGIONS, ("mask",))

    with (
        patch.object(script, "validate_paths", return_value=True),
        patch.object(script, "execute_command", side_effect=execute),
        patch.object(script, "_generate_mask_npys", side_effect=write_masks),
        patch.object(inputs.aims, "read", return_value=skeleton_volume()),
    ):
        status = script.run()

    qc_path = output / DERIVATIVES_FOLDER / "output_qc.tsv"
    assert qc_path.is_file(), f"no output_qc.tsv (exit status {status})"
    rows = {str(row["participant_id"]): int(row["qc"]) for row in read_qc_tsv(qc_path)}
    assert rows == dict.fromkeys(keys, 1), f"output_qc.tsv rows {rows}, crop keys {keys}"
    assert status == 0, f"exit status {status}"
