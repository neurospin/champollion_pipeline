"""Stage 6 snapshots input QC keyed and selected like stage 2 (Task TASK-SCANKEY-BDRABCZUK-76F87A66BBC2).

Defect DEF-NTUI-BDRABCZUK-1700343B772D: the input QC keyed rows by subject folder and judged graphs of any acquisition,
while run_cortical_tiles.py keys each scan by its scan key and narrows graphs by --scan-choices, --session and
--graph_label. Synthetic Morphologist folders only.

USER DECISION 2026-12-04 17:42: rows are always stage 2's scans, narrowed to --subject and --acquisition when given
(Q1); generate_snapshots takes --bids, --run and --analysis, forwarded by the batch stage (Q2); the sulcal snapshots
come from the first qc 1 scan by scan key (Q3); a hemisphere with only an unlabelled graph gives qc 1, own row (Q4).

USER DECISION 2026-12-07 (Q1 of the SCANKEY follow-up, TASK-SCANKEY-BDRABCZUK-9F232A76755F) replaces Q4: a hemisphere
for which stage 2 graph selection keeps no labelled graph is missing (REQ-SCANKEY-BDRABCZUK-2645540071B8, supersedes
REQ-SCANKEY-BDRABCZUK-DFB378DF53E7), as the stage 2 labelling QC reads its pools (missing_L, missing_R).
"""

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from champollion_pipeline.generate_snapshots import GenerateSnapshots
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.morphologist_layout_fixtures import build_morphologist_cli_tree
from tests.test_generate_snapshots import _embeddings_csv, _umap_reference
from tests.test_generate_snapshots_output_qc import UMAP_PLOT, _run_stage
from tests.test_generate_snapshots_output_qc import _rows as _output_rows

QC_FILE = "input_qc.tsv"
_RENDER_SULCAL = "champollion_pipeline.generate_snapshots.generate_sulcal_graph_snapshot"
_LOAD_UMAP_MODEL = "champollion_pipeline.snapshot_types.umap.joblib.load"


def _labelled_scan(morph_dir, subject, acquisition, sides=("L", "R"), label="auto"):
    """Create the labelled sulcal graphs of one scan: <subject>/t1mri/<acquisition>/.../default_session_<label>."""
    session = f"default_session_{label}"
    folder = Path(morph_dir) / subject / "t1mri" / acquisition / "default_analysis" / "folds" / "3.1" / session
    folder.mkdir(parents=True, exist_ok=True)
    for side in sides:
        (folder / f"{side}{subject}_{session}.arg").touch()


def _run(args):
    """Parse args and run GenerateSnapshots with the sulcal render stubbed out; return the exit value."""
    script = GenerateSnapshots()
    script.parse_args(args)
    with patch(_RENDER_SULCAL, side_effect=lambda graph_path, out, *a, **k: out):
        return script.run()


def _rows(output_dir):
    """input_qc.tsv of output_dir, keyed by participant_id."""
    return {row["participant_id"]: row for row in read_qc_tsv(os.path.join(output_dir, QC_FILE))}


def _sulcal_args(temp_dir, morph, *extra):
    return ["--output_dir", os.path.join(temp_dir, "out"), "--morphologist_dir", morph, "--sulcal-only", *extra]


def test_rows_keyed_like_stage_2_for_multi_acquisition_subject(temp_dir):
    """REQ scan rows: one row per kept scan of a two-acquisition subject, keyed <subject>_<acquisition>."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")
    _labelled_scan(morph, "sub-01", "3TV2")

    _run(_sulcal_args(temp_dir, morph))

    assert set(_rows(os.path.join(temp_dir, "out"))) == {"sub-01_3TV1", "sub-01_3TV2"}


def test_scan_without_named_acquisition_keyed_by_subject_folder(temp_dir):
    """REQ scan rows, user decision Q1: default_acquisition keys the bare subject, a named one <subject>_<acq>."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "default_acquisition")
    _labelled_scan(morph, "sub-02", "3TV1")

    _run(_sulcal_args(temp_dir, morph))

    assert set(_rows(os.path.join(temp_dir, "out"))) == {"sub-01", "sub-02_3TV1"}


def test_scan_missing_left_graph_gets_its_own_row(temp_dir):
    """REQ missing graph per scan: the acquisition without a left graph gets qc 0 in a row of its own."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")
    _labelled_scan(morph, "sub-01", "3TV2", sides=("R",))

    _run(_sulcal_args(temp_dir, morph))

    rows = _rows(os.path.join(temp_dir, "out"))
    assert (rows["sub-01_3TV1"]["qc"], rows["sub-01_3TV1"]["reason"]) == (1, "")
    assert (rows["sub-01_3TV2"]["qc"], rows["sub-01_3TV2"]["reason"]) == (0, "missing_sulcal_graph_left")


def test_acquisition_left_out_by_scan_choices_gets_no_row(temp_dir):
    """REQ selection options: an acquisition the --scan-choices file leaves out is not judged."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")
    _labelled_scan(morph, "sub-01", "3TV2", sides=("R",))
    choices = Path(temp_dir) / "scan_choices.tsv"
    choices.write_text("participant_id\tacquisition\tgraph_label\tgraph_folder\nsub-01\t3TV1\t\t\n")

    _run(_sulcal_args(temp_dir, morph, "--scan-choices", str(choices)))

    rows = _rows(os.path.join(temp_dir, "out"))
    assert set(rows) == {"sub-01_3TV1"}
    assert rows["sub-01_3TV1"]["qc"] == 1


def test_session_narrows_rows_to_matching_acquisitions(temp_dir):
    """REQ selection options: --session keeps only the acquisition folders it matches, as in stage 2."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")
    _labelled_scan(morph, "sub-01", "3TV2", sides=("R",))

    _run(_sulcal_args(temp_dir, morph, "--session", "3TV1"))

    assert set(_rows(os.path.join(temp_dir, "out"))) == {"sub-01_3TV1"}


def test_graph_label_chooses_labelling_set(temp_dir):
    """REQ selection options: --graph_label picks the labelling set judged; its missing left graph gives qc 0."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "default_acquisition", label="auto")
    _labelled_scan(morph, "sub-01", "default_acquisition", sides=("R",), label="manual")

    _run(_sulcal_args(temp_dir, morph, "--graph_label", "manual"))

    rows = _rows(os.path.join(temp_dir, "out"))
    assert (rows["sub-01"]["qc"], rows["sub-01"]["reason"]) == (0, "missing_sulcal_graph_left")


class _RecordingUmapModel:
    """UMAP model stand-in recording each array passed to transform."""

    def __init__(self):
        self.inputs = []

    def transform(self, values):
        self.inputs.append(np.array(values))
        return np.zeros((len(values), 2))


def test_umap_rows_of_scans_missing_a_graph_joined_on_scan_key(temp_dir):
    """REQ UMAP join and REQ-SNAPUNLAB-BDRABCZUK-7B3687BC4801: the row of a scan with only a missing labelled graph
    (key <subject>_<acq>, qc 0) is still projected."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")
    _labelled_scan(morph, "sub-01", "3TV2", sides=("R",))
    embeddings = Path(temp_dir) / "embeddings"
    embeddings.mkdir()
    (embeddings / "S.Or._left_embeddings.csv").write_text("ID,dim1,dim2\nsub-01_3TV1,0.1,0.2\nsub-01_3TV2,0.3,0.4\n")
    reference = Path(temp_dir) / "reference"
    reference.mkdir()
    (reference / "umap_S.Or._left.pkl").touch()
    np.save(reference / "umap_S.Or._left_coords.npy", np.zeros((3, 2)))
    model = _RecordingUmapModel()
    args = ["--output_dir", os.path.join(temp_dir, "out"), "--morphologist_dir", morph]
    args += ["--embeddings_dir", str(embeddings), "--reference_data_dir", str(reference)]

    with patch(_LOAD_UMAP_MODEL, return_value=model):
        _run(args)

    assert len(model.inputs) == 1
    np.testing.assert_allclose(model.inputs[0], [[0.1, 0.2], [0.3, 0.4]])


def _two_subject_tree(temp_dir):
    """sub-01 with complete scans 3TV1 and 3TV2, sub-02 with a complete scan 3TV1; return the Morphologist folder."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")
    _labelled_scan(morph, "sub-01", "3TV2")
    _labelled_scan(morph, "sub-02", "3TV1")
    return morph


def test_subject_narrows_rows_to_its_scans(temp_dir):
    """REQ scan rows, user decision Q1: --subject keeps the scans of that subject folder, each keyed by scan key."""
    morph = _two_subject_tree(temp_dir)

    _run(_sulcal_args(temp_dir, morph, "--subject", "sub-01"))

    assert set(_rows(os.path.join(temp_dir, "out"))) == {"sub-01_3TV1", "sub-01_3TV2"}


def test_acquisition_narrows_rows_to_its_scans(temp_dir):
    """REQ scan rows, user decision Q1: --acquisition keeps the scans of that t1mri acquisition folder only."""
    morph = _two_subject_tree(temp_dir)

    _run(_sulcal_args(temp_dir, morph, "--acquisition", "3TV2"))

    assert set(_rows(os.path.join(temp_dir, "out"))) == {"sub-01_3TV2"}


def _unlabelled_graphs(morph_dir, subject, acquisition, sides=("L", "R")):
    """Create unlabelled sulcal graphs of one scan, directly in folds/3.1 (a folder name with no label)."""
    folds = Path(morph_dir) / subject / "t1mri" / acquisition / "default_analysis" / "folds" / "3.1"
    folds.mkdir(parents=True, exist_ok=True)
    for side in sides:
        (folds / f"{side}{subject}.arg").touch()


def test_unlabelled_hemisphere_of_one_acquisition_gets_its_own_row(temp_dir):
    """REQ scan rows and REQ-SCANKEY-BDRABCZUK-2645540071B8 (user decision Q1 2026-12-07, replaces Q4): a hemisphere
    whose only graph is unlabelled is missing: qc 0, missing_sulcal_graph_left, in the scan's own row."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1", sides=("R",))
    _unlabelled_graphs(morph, "sub-01", "3TV1", sides=("L",))
    _labelled_scan(morph, "sub-01", "3TV2")

    _run(_sulcal_args(temp_dir, morph))

    rows = _rows(os.path.join(temp_dir, "out"))
    assert {key: (row["qc"], row["reason"]) for key, row in rows.items()} == {
        "sub-01_3TV1": (0, "missing_sulcal_graph_left"),
        "sub-01_3TV2": (1, ""),
    }


def test_scan_with_unlabelled_graphs_only_misses_both_hemispheres(temp_dir):
    """REQ-SCANKEY-BDRABCZUK-2645540071B8: a subject folder with no labelled graph at all (stage 2 keeps its unlabelled
    graphs) gives a qc 0 row naming both hemispheres."""
    morph = os.path.join(temp_dir, "morphologist")
    _unlabelled_graphs(morph, "sub-01", "3TV1")

    _run(_sulcal_args(temp_dir, morph))

    row = _rows(os.path.join(temp_dir, "out"))["sub-01_3TV1"]
    assert (row["qc"], row["reason"]) == (0, "missing_sulcal_graph_left;missing_sulcal_graph_right")


def test_graph_label_hemisphere_left_with_unlabelled_graph_is_missing(temp_dir):
    """REQ-SCANKEY-BDRABCZUK-2645540071B8: with --graph_label manual, the right hemisphere holds no manual graph, so
    stage 2 keeps its unlabelled graph: that hemisphere is missing."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "default_acquisition", sides=("L",), label="manual")
    _unlabelled_graphs(morph, "sub-01", "default_acquisition", sides=("R",))

    _run(_sulcal_args(temp_dir, morph, "--graph_label", "manual"))

    row = _rows(os.path.join(temp_dir, "out"))["sub-01"]
    assert (row["qc"], row["reason"]) == (0, "missing_sulcal_graph_right")


def test_sulcal_and_embedding_rows_share_one_key(temp_dir):
    """REQ scan rows and UMAP rows: the scan and its embeddings ID (both <subject>_<acquisition>) share one row."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")
    _embeddings_csv(os.path.join(temp_dir, "embeddings"), "S.Or.", "left", [("sub-01_3TV1", 0.1, 0.2)])
    _umap_reference(os.path.join(temp_dir, "reference"), "S.Or.", "left")
    args = ["--output_dir", os.path.join(temp_dir, "out"), "--morphologist_dir", morph]
    args += ["--embeddings_dir", os.path.join(temp_dir, "embeddings")]
    args += ["--reference_data_dir", os.path.join(temp_dir, "reference")]

    _run_stage(args)

    assert set(_rows(os.path.join(temp_dir, "out"))) == {"sub-01_3TV1"}


def _bids_tree(temp_dir, extra_scans):
    """The morphologist-cli tree (sub-01, sub-02: ses-1/run-0/ana-0) plus ``extra_scans`` of sub-01, graphs L and R."""
    morph = Path(temp_dir) / "morphologist"
    build_morphologist_cli_tree(morph)
    for scan in extra_scans:
        folds = morph / "sub-01" / scan / "folds" / "3.1"
        folds.mkdir(parents=True)
        ses, run, _ = scan.split("/")
        for side in ("L", "R"):
            (folds / f"sub-01_{ses}_{run}_hemi-{side}.arg").touch()
    return str(morph)


def test_bids_rows_keyed_by_bids_scan_key(temp_dir):
    """REQ selection options, user decision Q2: with --bids each sub/ses/run/ana scan is a row keyed like stage 2."""
    morph = _bids_tree(temp_dir, ("ses-1/run-1/ana-0",))

    _run(_sulcal_args(temp_dir, morph, "--bids"))

    assert set(_rows(os.path.join(temp_dir, "out"))) == {
        "sub-01_ses-1_run-0_ana-0",
        "sub-01_ses-1_run-1_ana-0",
        "sub-02_ses-1_run-0_ana-0",
    }


def test_run_narrows_bids_rows(temp_dir):
    """REQ selection options, user decision Q2: --run keeps the scans whose run folder it matches, as in stage 2."""
    morph = _bids_tree(temp_dir, ("ses-1/run-1/ana-0",))

    _run(_sulcal_args(temp_dir, morph, "--bids", "--run", "run-1"))

    assert set(_rows(os.path.join(temp_dir, "out"))) == {"sub-01_ses-1_run-1_ana-0"}


def test_analysis_narrows_bids_rows(temp_dir):
    """REQ selection options, user decision Q2: --analysis keeps the scans whose ana folder it matches, like stage 2."""
    morph = _bids_tree(temp_dir, ("ses-1/run-0/ana-1",))

    _run(_sulcal_args(temp_dir, morph, "--bids", "--analysis", "ana-1"))

    assert set(_rows(os.path.join(temp_dir, "out"))) == {"sub-01_ses-1_run-0_ana-1"}


def test_sulcal_snapshots_rendered_from_first_kept_scan(temp_dir):
    """REQ rendered scan, user decision Q3: 3TV1 lacks its left graph (qc 0), so both renders use 3TV2's graphs."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1", sides=("R",))
    _labelled_scan(morph, "sub-01", "3TV2")
    rendered = []

    def render(graph_path, out, *args, **kwargs):
        rendered.append(graph_path)
        return out

    script = GenerateSnapshots()
    script.parse_args(_sulcal_args(temp_dir, morph))
    with patch(_RENDER_SULCAL, side_effect=render):
        script.run()

    assert len(rendered) == 2
    assert [Path(path).relative_to(morph).parts[2] for path in rendered] == ["3TV2", "3TV2"]


def test_sulcal_snapshots_skip_scan_with_unlabelled_hemisphere(temp_dir):
    """REQ-SCANKEY-BDRABCZUK-2645540071B8 with REQ rendered scan (Q3): 3TV1's left graph is unlabelled (qc 0), so both
    renders use 3TV2's labelled graphs."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1", sides=("R",))
    _unlabelled_graphs(morph, "sub-01", "3TV1", sides=("L",))
    _labelled_scan(morph, "sub-01", "3TV2")
    script = GenerateSnapshots()
    script.parse_args(_sulcal_args(temp_dir, morph))
    with patch(_RENDER_SULCAL, side_effect=lambda graph_path, out, *a, **k: out) as render:
        script.run()

    assert [Path(call.args[0]).relative_to(morph).parts[2] for call in render.call_args_list] == ["3TV2", "3TV2"]


def test_umap_file_expected_for_csv_of_scan_missing_a_graph(temp_dir):
    """REQ expected UMAP files and REQ-SNAPUNLAB-BDRABCZUK-7B3687BC4801: the CSV holds only the ID of a scan whose
    only reason is a missing labelled graph, so its UMAP plot is expected."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")
    _labelled_scan(morph, "sub-01", "3TV2", sides=("R",))
    _embeddings_csv(os.path.join(temp_dir, "embeddings"), "S.Or.", "left", [("sub-01_3TV2", 0.1, 0.2)])
    _umap_reference(os.path.join(temp_dir, "reference"), "S.Or.", "left")
    args = ["--output_dir", os.path.join(temp_dir, "out"), "--morphologist_dir", morph]
    args += ["--embeddings_dir", os.path.join(temp_dir, "embeddings")]
    args += ["--reference_data_dir", os.path.join(temp_dir, "reference")]

    _run_stage(args)

    assert UMAP_PLOT in _output_rows(temp_dir)


def _run_counting_renders(args):
    """Run GenerateSnapshots with a stand-in sulcal render; return (exit value, number of render calls)."""
    script = GenerateSnapshots()
    script.parse_args(args)
    with patch(_RENDER_SULCAL, side_effect=lambda graph_path, out, *a, **k: out) as render:
        status = script.run()
    return status, render.call_count


def test_invalid_session_regex_stops_with_status_2(temp_dir):
    """REQ invalid selection filter (like stage 2): a --session value that is no regular expression gives status 2."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")

    assert _run_counting_renders(_sulcal_args(temp_dir, morph, "--session", "[")) == (2, 0)


def test_invalid_bids_run_regex_stops_with_status_2(temp_dir):
    """REQ invalid selection filter (like stage 2): in BIDS mode a --run value that is no regular expression gives 2."""
    morph = _bids_tree(temp_dir, [])

    assert _run_counting_renders(_sulcal_args(temp_dir, morph, "--bids", "--run", "[")) == (2, 0)


def test_scan_choices_file_without_participant_id_stops_with_status_2(temp_dir):
    """REQ unreadable scan choices file (like stage 2): read_scan_choices refuses a header without participant_id."""
    morph = os.path.join(temp_dir, "morphologist")
    _labelled_scan(morph, "sub-01", "3TV1")
    choices = Path(temp_dir) / "scan_choices.tsv"
    choices.write_text("subject\tacquisition\nsub-01\t3TV1\n")

    assert _run_counting_renders(_sulcal_args(temp_dir, morph, "--scan-choices", str(choices))) == (2, 0)
