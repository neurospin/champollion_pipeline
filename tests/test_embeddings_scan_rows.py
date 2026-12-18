#!/usr/bin/env python3
"""
Stages 3 to 5 carry scan ids (TASK-ARGDISC-BDRABCZUK-7A1164DDE2C1): the crop Subject cells of a BIDS run are scan ids
such as sub-01_ses-1_run-0_ana-0, and the Champollion config, the embeddings and the combine stages keep them whole.

Synthetic fixtures only. evaluate.py is replaced by a stand-in that writes the Subject cells of its -i file as the ID
column, one row each, as champollion_V1 evaluate.py does (its source is frozen: scan ids reach the embeddings only
through that file). Every QC step runs for real: the conftest stubs of the stage 3 to 5 QC are overridden here.
"""

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import pytest

from champollion_pipeline.generate_embeddings import GenerateEmbeddings
from champollion_pipeline.put_together_embeddings import PutTogetherEmbeddings
from champollion_pipeline.utils.lib import CORTICAL_TILES_VERSION
from champollion_pipeline.utils.qc_report import ID_COLUMN, QC_COLUMN, REASON_COLUMN, read_qc_tsv, write_qc_tsv
from tests.region_model_dirs import evaluate_model_arg
from tests.stage2_layout import add_crops, crop_csv
from tests.test_generate_champollion_config_input_qc import _add_cohort, _crops_dir
from tests.test_generate_champollion_config_input_qc import _run_stage as _run_config_stage
from tests.test_generate_embeddings_any_failure import LOCAL_MODELS, make_models, make_script

_SCAN = "sub-01_ses-1_run-0_ana-0"
_SIBLING_SCAN = "sub-01_ses-2_run-0_ana-0"
_OTHER_SCAN = "sub-02_ses-1_acq-mprage"
_SCANS = (_SCAN, _SIBLING_SCAN, _OTHER_SCAN)
_CROP_OF_MODEL = {
    "SC-sylv_left": ("S.C.-sylv.", "L"),
    "SC-sylv_right": ("S.C.-sylv.", "R"),
    "STs_left": ("S.T.s.", "L"),
    "STs_right": ("S.T.s.", "R"),
}
_MODELS = tuple(_CROP_OF_MODEL)
_CROPS = tuple(dict.fromkeys(crop for crop, _ in _CROP_OF_MODEL.values()))
_WIDTH = 1
_EMBEDDINGS = "full_embeddings.csv"
_INPUT_QC = "input_qc.tsv"
_OUTPUT_QC = "output_qc.tsv"


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage3_input_qc():
    """Run the real stage 3 input QC: overrides the conftest fixture of the same name."""


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage4_input_qc():
    """Run the real stage 4 input QC: overrides the conftest fixture of the same name."""


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage4_output_qc():
    """Run the real stage 4 output QC: overrides the conftest fixture of the same name."""


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage5_input_qc():
    """Run the real stage 5 input QC: overrides the conftest fixture of the same name."""


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage5_output_qc():
    """Run the real stage 5 output QC: overrides the conftest fixture of the same name."""


def _embeddings_ids(csv_path):
    """The ID cells of the data rows of an embeddings CSV, in file order."""
    with open(csv_path, encoding="utf-8", newline="") as handle:
        return [row["ID"] for row in csv.DictReader(handle)]


def _qc_rows(path):
    """(qc, reason) by participant_id of a QC report."""
    return {row[ID_COLUMN]: (row[QC_COLUMN], row[REASON_COLUMN]) for row in read_qc_tsv(path)}


class _V1Evaluate:
    """Stand-in for evaluate.py: writes one row per Subject cell of its -i file, the cell as ID, unchanged.

    ``left_out`` maps a model to the Subject cells whose rows it does not write, as a broken model run would.
    """

    def __init__(self, left_out=None):
        self.left_out = left_out or {}
        self.subject_csvs: dict[str, Path] = {}

    def __call__(self, cmd, **_kwargs):
        model = Path(evaluate_model_arg(cmd)).name
        subjects_path = Path(cmd[cmd.index("-i") + 1])
        self.subject_csvs[model] = subjects_path
        with open(subjects_path, encoding="utf-8", newline="") as handle:
            subjects = [row["Subject"] for row in csv.DictReader(handle)]
        kept = [subject for subject in subjects if subject not in self.left_out.get(model, ())]
        out = Path(cmd[cmd.index("-s") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("ID,dim1\n" + "".join(f"{subject},0.5\n" for subject in kept), encoding="utf-8")
        return 0


@dataclass
class _EmbeddingsRun:
    """What a stage 4 run left: its status, its crops and output folders, and the evaluate.py stand-in."""

    result: int
    crops_dir: Path
    output_base: Path
    evaluate: _V1Evaluate = field(repr=False)

    def input_rows(self):
        return _qc_rows(self.output_base / _INPUT_QC)

    def output_rows(self):
        return _qc_rows(self.output_base / _OUTPUT_QC)

    def ids_of(self, model):
        return _embeddings_ids(self.output_base / model / _EMBEDDINGS)


def _lay_all_scans(crops_dir):
    add_crops(crops_dir, _SCANS, _CROPS)


def _lay_sibling_scan_lost(crops_dir):
    """Crops where _SIBLING_SCAN misses the last crop, so its stage 4 input QC row is qc 0."""
    add_crops(crops_dir, _SCANS, _CROPS[:1])
    add_crops(crops_dir, [_SCAN, _OTHER_SCAN], _CROPS[1:])


def _run_embeddings(root, lay=_lay_all_scans, evaluate=None):
    """Run GenerateEmbeddings.run() on _MODELS under ``root``, crops laid by ``lay``, evaluate.py replaced."""
    root = Path(root)
    dataset, output = root / "dataset", root / "region_embeddings"
    crops_dir = dataset / "derivatives" / f"cortical_tiles-{CORTICAL_TILES_VERSION}" / "crops" / LOCAL_MODELS / "2mm"
    lay(crops_dir)
    models = make_models(root, list(_MODELS))
    for model in _MODELS:
        (models / model / ".hydra").mkdir()
        (models / model / ".hydra" / "config.yaml").write_text(f"backbone_output_size: {_WIDTH}\n")
    evaluate = evaluate or _V1Evaluate()
    script = make_script([str(models), str(dataset), "--output", str(output)])
    script.execute_command = evaluate
    with patch.object(GenerateEmbeddings, "fetch_models", return_value=str(models)):
        result = script.run()
    return _EmbeddingsRun(result, crops_dir, output, evaluate)


def _run_combine(root, source):
    """Run PutTogetherEmbeddings.run() on ``source`` for _MODELS; return (status, output folder)."""
    output = Path(root) / "combined"
    script = PutTogetherEmbeddings()
    script.parse_args([str(source), "--output_path", str(output), "--regions", *_MODELS])
    return script.run(), output


def _make_region_embeddings(root, ids_by_model, stage4_passed):
    """A stage 4 output folder: the full_embeddings.csv of each model, its width sidecar, and output_qc.tsv."""
    source = Path(root) / "region_embeddings"
    for model in _MODELS:
        (source / model).mkdir(parents=True)
        ids = ids_by_model.get(model, _SCANS)
        (source / model / _EMBEDDINGS).write_text("ID,dim1\n" + "".join(f"{i},0.5\n" for i in ids), encoding="utf-8")
        (source / model / "embedding_width.json").write_text(f'{{"width": {_WIDTH}}}', encoding="utf-8")
    rows = [{ID_COLUMN: scan, QC_COLUMN: 1, REASON_COLUMN: ""} for scan in stage4_passed]
    write_qc_tsv(source / _OUTPUT_QC, rows)
    return source


# Stage 3: generate_champollion_config


def test_config_input_qc_has_one_row_per_scan_id(tmp_path):
    crops = _add_cohort(_crops_dir(tmp_path), subjects=_SCANS)

    rows = _run_config_stage(crops).rows()

    assert sorted(rows) == sorted(_SCANS)
    assert {row["qc"] for row in rows.values()} == {1}


# Stage 4: generate_embeddings


def test_embeddings_input_qc_has_one_row_per_scan_id(tmp_path):
    rows = _run_embeddings(tmp_path).input_rows()

    assert sorted(rows) == sorted(_SCANS)
    assert {qc for qc, _ in rows.values()} == {1}


def test_evaluate_reads_the_crop_subject_csv_of_the_model(tmp_path):
    run = _run_embeddings(tmp_path)

    assert run.evaluate.subject_csvs == {
        model: crop_csv(run.crops_dir, crop, side, "skeleton") for model, (crop, side) in _CROP_OF_MODEL.items()
    }


def test_embeddings_keep_the_rows_of_a_passing_sibling_scan(tmp_path):
    run = _run_embeddings(tmp_path, _lay_sibling_scan_lost)

    assert run.input_rows()[_SIBLING_SCAN][0] == 0
    assert run.input_rows()[_SCAN][0] == 1
    for model in _MODELS:
        assert run.ids_of(model).count(_SCAN) == 1, model


def test_embeddings_drop_the_rows_of_a_failed_scan(tmp_path):
    run = _run_embeddings(tmp_path, _lay_sibling_scan_lost)

    for model in _MODELS:
        assert _SIBLING_SCAN not in run.ids_of(model), model


def test_embeddings_output_qc_passes_each_scan_with_its_own_row(tmp_path):
    run = _run_embeddings(tmp_path)

    assert run.result == 0
    assert run.output_rows() == {scan: (1, "") for scan in _SCANS}


def test_embeddings_output_qc_flags_the_scan_without_a_row(tmp_path):
    run = _run_embeddings(tmp_path, evaluate=_V1Evaluate({_MODELS[0]: (_SIBLING_SCAN,)}))

    rows = run.output_rows()
    assert rows[_SIBLING_SCAN] == (0, f"missing_row:{_MODELS[0]}")
    assert rows[_SCAN] == (1, "")


# Stage 5: put_together_embeddings


def test_combine_input_qc_has_one_row_per_passing_scan_id(tmp_path):
    source = _make_region_embeddings(tmp_path, {}, _SCANS)

    status, output = _run_combine(tmp_path, source)

    assert status == 0
    assert _qc_rows(output / _INPUT_QC) == {scan: (1, "") for scan in _SCANS}


def test_combine_keeps_the_rows_of_a_passing_sibling_scan(tmp_path):
    source = _make_region_embeddings(tmp_path, {_MODELS[0]: (_SCAN, _OTHER_SCAN)}, _SCANS)

    _status, output = _run_combine(tmp_path, source)

    assert _qc_rows(output / _INPUT_QC)[_SIBLING_SCAN][0] == 0
    for model in _MODELS:
        ids = _embeddings_ids(output / f"{model}_embeddings.csv")
        assert ids.count(_SCAN) == 1, model
        assert _SIBLING_SCAN not in ids, model


# Stages 4 and 5 chained


def test_combined_embeddings_hold_one_row_per_scan_id(tmp_path):
    run = _run_embeddings(tmp_path)

    status, output = _run_combine(tmp_path, run.output_base)

    assert status == 0
    for model in _MODELS:
        assert Counter(_embeddings_ids(output / f"{model}_embeddings.csv")) == Counter(_SCANS), model
