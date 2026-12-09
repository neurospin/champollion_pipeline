#!/usr/bin/env python3
"""
Stage 4 redoes, without --overwrite, a model whose full_embeddings.csv lacks a row for a subject kept by the
embeddings input QC (TASK-EMBSKIP-BDRABCZUK-B919A461AA2F, DEF-EMBSKIP-BDRABCZUK-7B29687E7A61 symptom a).

Seen on rosette, 2026-12-08: every region file held the rows of another dataset only, every region logged [SKIP],
and the output QC gave each current subject missing_row:<region>. Same contract as CTFAIL for crops: a passing scan
missing from the output is redone without --overwrite; a file holding every kept subject keeps the skip.
User decisions 2026-12-08: a redone file holds the run's subjects only (existing rows of kept subjects reused, rows
of other subjects dropped and their count logged at INFO), so the run ends OK; a region with no readable subject list
keeps the skip. User decision 2026-12-08 (red pass 3): a file holding every kept subject plus rows of other subjects
is rewritten with the kept subjects' rows only, with no evaluate.py run, the dropped rows logged at INFO with their
count, and the run ends OK (same rule as the missing-row case).

Synthetic data only: the crops of tests/stage2_layout.py over COHORT, a fixture models tree and a fake evaluate.py
that writes one row per subject of its -i subject CSV, as evaluate.py does. The input and output QC run for real
(the conftest stubs are overridden). Each class names its Requirement by title (``alm get <id>``).
"""

import csv
import logging
import os
import re
from pathlib import Path

import pytest

from champollion_pipeline.stage_progress import read_progress
from champollion_pipeline.utils.lib import CORTICAL_TILES_VERSION
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.log_assertions import LOG
from tests.stage2_layout import add_crops
from tests.test_generate_embeddings_multi_model_output import (
    COHORT,
    EMBEDDINGS,
    FLAT,
    LOCAL_MODELS,
    MULTI,
    FakeEvaluate,
    embeddings_table,
    lay_single_models,
    lay_two_models_in_one_region,
    run_stage,
    stage_messages,
)

pytestmark = pytest.mark.unit  # noqa: V107

CROPS = {FLAT: "S.C.-sylv.", MULTI: "S.T.s."}
# Subjects of another dataset: absent from the crops and from input_qc.tsv of the run.
OTHER = ("v_000-517-510_S2", "v_000-517-511_S2")
MISSING = "sub-03"


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage4_input_qc():
    """Run the real input QC: overrides the conftest fixture of the same name."""


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage4_output_qc():
    """Run the real output QC: overrides the conftest fixture of the same name."""


class SubjectListEvaluate(FakeEvaluate):
    """FakeEvaluate writing one row per subject of the -i subject CSV of the command, as evaluate.py does."""

    def __call__(self, command, **kwargs):
        listed = Path(command[command.index("-i") + 1])
        rows = [row[0] for row in csv.reader(listed.read_text().splitlines()) if row][1:]
        self.subjects = tuple(rows)
        return super().__call__(command, **kwargs)


def lay_dataset(root: Path) -> Path:
    """The dataset of the run: the skeleton crops of FLAT and MULTI over COHORT, so each subject is qc 1."""
    dataset = Path(root) / "dataset"
    crops_dir = dataset / "derivatives" / f"cortical_tiles-{CORTICAL_TILES_VERSION}" / "crops" / LOCAL_MODELS / "2mm"
    add_crops(crops_dir, COHORT, (CROPS[FLAT], CROPS[MULTI]))
    return dataset


def lay_output(root: Path, folder: str, subjects: tuple[str, ...], seed: int = 99) -> Path:
    """Write <root>/out/<folder>/full_embeddings.csv over ``subjects``, as an earlier run left it; return its path."""
    path = Path(root) / "out" / folder / EMBEDDINGS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(embeddings_table(subjects, seed=seed))
    return path


def lines_by_id(content: bytes) -> dict[str, list[str]]:
    """The data lines of the bytes of an embeddings CSV by the ID cell, header left out, in file order."""
    found: dict[str, list[str]] = {}
    for line in content.decode().splitlines()[1:]:
        if line:
            found.setdefault(line.split(",", 1)[0], []).append(line)
    return found


def missing_row_reasons(output: Path) -> dict[str, str]:
    """The participant_ids of output_qc.tsv whose reason holds missing_row, with that reason."""
    report = output / "output_qc.tsv"
    assert report.is_file(), f"{report} was not written"
    return {row["participant_id"]: row["reason"] for row in read_qc_tsv(report) if "missing_row" in str(row["reason"])}


def run_single(tmp_path: Path, existing: tuple[str, ...], *extra: str):
    """One flat model per region; FLAT holds an earlier file over ``existing``, MULTI none."""
    models = lay_single_models(tmp_path, "flat")
    previous = lay_output(tmp_path, FLAT, existing)
    before = previous.read_bytes()
    run = run_stage(tmp_path, *extra, dataset=lay_dataset(tmp_path), evaluate=SubjectListEvaluate())
    return models, previous, before, run


class TestFileLackingKeptSubjectEvaluated:
    """Without --overwrite: one evaluate.py command per model whose embeddings file lacks a kept subject."""

    def test_file_holding_only_other_subjects_is_evaluated(self, tmp_path):
        models, _previous, _before, run = run_single(tmp_path, OTHER)

        assert len([call for call in run.evaluate.calls if call.model == os.path.realpath(models[FLAT])]) == 1, (
            run.evaluate.calls
        )

    def test_file_lacking_one_kept_subject_is_evaluated(self, tmp_path):
        models, _previous, _before, run = run_single(tmp_path, tuple(s for s in COHORT if s != MISSING))

        run.evaluate.call_of(models[FLAT])

    def test_multi_model_folder_lacking_a_kept_subject_is_evaluated_alone(self, tmp_path):
        first, second = lay_two_models_in_one_region(tmp_path, flat=False)
        lay_output(tmp_path, f"{MULTI}/run_1", tuple(s for s in COHORT if s != MISSING))
        lay_output(tmp_path, f"{MULTI}/run_2", COHORT)

        run = run_stage(tmp_path, dataset=lay_dataset(tmp_path), evaluate=SubjectListEvaluate())

        assert [call.model for call in run.evaluate.calls] == [os.path.realpath(first)], (second, run.evaluate.calls)

    def test_file_holding_every_kept_subject_plus_other_rows_is_not_evaluated(self, tmp_path):
        models, _previous, _before, run = run_single(tmp_path, (*COHORT, *OTHER))

        assert os.path.realpath(models[FLAT]) not in {call.model for call in run.evaluate.calls}, run.evaluate.calls


class TestRecomputedFileHoldsKeptSubjects:
    """Recompute without --overwrite holds one row per kept subject."""

    @pytest.mark.parametrize("existing", [OTHER, tuple(s for s in COHORT if s != MISSING)], ids=["other", "short"])
    def test_each_kept_subject_has_exactly_one_row(self, tmp_path, existing):
        _models, previous, _before, _run = run_single(tmp_path, existing)

        held = lines_by_id(previous.read_bytes())
        assert {subject: len(held.get(subject, [])) for subject in COHORT} == dict.fromkeys(COHORT, 1), held

    def test_output_qc_reports_no_missing_row(self, tmp_path):
        _models, _previous, _before, run = run_single(tmp_path, OTHER)

        assert missing_row_reasons(run.output) == {}


class TestOtherSubjectRowsDropped:
    """Recompute without --overwrite drops the rows of subjects outside the run (user decision 2026-12-08)."""

    def test_rows_of_subjects_absent_from_input_qc_dropped(self, tmp_path):
        _models, previous, _before, _run = run_single(tmp_path, (*OTHER, *COHORT[:2]))

        new = lines_by_id(previous.read_bytes())
        # The file was redone (it lacked kept subjects), not skipped: else nothing was asked of it.
        assert set(COHORT) <= new.keys(), sorted(new)
        assert sorted(set(OTHER) & new.keys()) == []

    def test_output_qc_reports_no_unexpected_row(self, tmp_path):
        _models, _previous, _before, run = run_single(tmp_path, (*OTHER, *COHORT[:2]))

        report = run.output / "output_qc.tsv"
        assert report.is_file(), f"{report} was not written"
        flagged = {row["participant_id"]: row["reason"] for row in read_qc_tsv(report) if row["qc"] != 1}
        assert flagged == {}


class TestKeptSubjectRowsReused:
    """Recompute without --overwrite keeps the existing rows of kept subjects (user decision 2026-12-08)."""

    def test_existing_rows_of_kept_subjects_unchanged(self, tmp_path):
        present = tuple(s for s in COHORT if s != MISSING)
        _models, previous, before, _run = run_single(tmp_path, (*OTHER, *present))

        old = {subject: lines for subject, lines in lines_by_id(before).items() if subject in present}
        new = lines_by_id(previous.read_bytes())
        # The file was redone (it lacked MISSING), not skipped: else the rows are kept vacuously.
        assert MISSING in new, sorted(new)
        assert {subject: new.get(subject) for subject in present} == old


class TestDroppedRowsLogged:
    """generate_embeddings logs the dropped row count at INFO (user decision 2026-12-08)."""

    def test_dropped_row_count_logged_at_info(self, tmp_path, pipeline_caplog):
        _models, previous, _before, _run = run_single(tmp_path, (*OTHER, *COHORT[:2]))

        infos = [message for message in stage_messages(pipeline_caplog, logging.INFO) if str(previous) in message]
        counts = [re.findall(r"\d+", message.replace(str(previous), "")) for message in infos]
        assert any(str(len(OTHER)) in found for found in counts), infos

    def test_dropped_row_count_logged_at_info_for_file_holding_every_kept_subject(self, tmp_path, pipeline_caplog):
        _models, previous, _before, _run = run_single(tmp_path, (*COHORT, *OTHER))

        infos = [message for message in stage_messages(pipeline_caplog, logging.INFO) if str(previous) in message]
        counts = [re.findall(r"\d+", message.replace(str(previous), "")) for message in infos]
        assert any(str(len(OTHER)) in found for found in counts), infos


class TestRerunHoldsRunSubjectsOnly:
    """Rerun without --overwrite: per-region embeddings of exactly the run's subjects (stakeholder, 2026-12-08)."""

    def test_rerun_over_another_dataset_file_holds_the_run_subjects_only(self, tmp_path):
        _models, previous, _before, _run = run_single(tmp_path, OTHER)

        held = lines_by_id(previous.read_bytes())
        assert {subject: len(lines) for subject, lines in held.items()} == dict.fromkeys(COHORT, 1), sorted(held)

    def test_rerun_over_another_dataset_file_ends_ok(self, tmp_path):
        _models, _previous, _before, run = run_single(tmp_path, OTHER)

        assert run.status == 0, run.status


class TestCompleteFileSkippedUnchanged:
    """A skipped embeddings file holding the kept subjects only stays unchanged."""

    def test_file_holding_the_kept_subjects_only_is_not_evaluated_and_unchanged(self, tmp_path):
        models, previous, before, run = run_single(tmp_path, COHORT)

        assert os.path.realpath(models[FLAT]) not in {call.model for call in run.evaluate.calls}
        assert previous.read_bytes() == before


class TestCompleteFileOtherRowsDropped:
    """A file holding every kept subject plus rows of other subjects is rewritten with the kept rows only."""

    def test_file_rewritten_with_the_previous_rows_of_kept_subjects_only(self, tmp_path):
        _models, previous, before, _run = run_single(tmp_path, (*COHORT, *OTHER))

        old = {subject: lines for subject, lines in lines_by_id(before).items() if subject in COHORT}
        assert lines_by_id(previous.read_bytes()) == old

    def test_output_qc_reports_no_unexpected_row(self, tmp_path):
        _models, _previous, _before, run = run_single(tmp_path, (*COHORT, *OTHER))

        report = run.output / "output_qc.tsv"
        assert report.is_file(), f"{report} was not written"
        flagged = {row["participant_id"]: row["reason"] for row in read_qc_tsv(report) if row["qc"] != 1}
        assert flagged == {}

    def test_run_ends_ok(self, tmp_path):
        _models, _previous, _before, run = run_single(tmp_path, (*COHORT, *OTHER))

        assert run.status == 0, run.status


class TestSkipRecord:
    """generate_embeddings logs a skipped region at LOG."""

    def test_skip_logged_for_file_holding_every_kept_subject(self, tmp_path, pipeline_caplog):
        run_single(tmp_path, COHORT)

        assert any(message.startswith(f"[SKIP] {FLAT}") for message in stage_messages(pipeline_caplog, LOG))

    def test_skip_logged_for_file_holding_every_kept_subject_plus_other_rows(self, tmp_path, pipeline_caplog):
        run_single(tmp_path, (*COHORT, *OTHER))

        assert any(message.startswith(f"[SKIP] {FLAT}") for message in stage_messages(pipeline_caplog, LOG))

    def test_no_skip_logged_for_file_lacking_a_kept_subject(self, tmp_path, pipeline_caplog):
        run_single(tmp_path, OTHER)

        skips = [message for message in stage_messages(pipeline_caplog, LOG) if message.startswith("[SKIP]")]
        assert skips == []


class TestSkippedCount:
    """Embeddings progress skipped raised for a complete existing output."""

    def test_skipped_raised_for_file_holding_every_kept_subject(self, tmp_path):
        _models, _previous, _before, run = run_single(tmp_path, COHORT)

        assert read_progress(run.output).as_dict() == {"total": 2, "done": 1, "failed": 0, "skipped": 1}

    def test_skipped_raised_for_file_holding_every_kept_subject_plus_other_rows(self, tmp_path):
        _models, _previous, _before, run = run_single(tmp_path, (*COHORT, *OTHER))

        assert read_progress(run.output).as_dict() == {"total": 2, "done": 1, "failed": 0, "skipped": 1}

    def test_skipped_not_raised_for_file_lacking_a_kept_subject(self, tmp_path):
        _models, _previous, _before, run = run_single(tmp_path, OTHER)

        assert read_progress(run.output).as_dict() == {"total": 2, "done": 2, "failed": 0, "skipped": 0}
