#!/usr/bin/env python3
"""Stage 2 crop_qc.tsv and the stage 2 tree of the input QC tests (TASK-PRECHECK-BDRABCZUK-145D053A8EEE).

The skeleton check of the stage 2 input QC is gone (TASK-HULLDROP-BDRABCZUK-D7C19452BBC0, user decision 2026-12-17
17:33 "Drop it entirely"); its tests are replaced by tests/test_run_cortical_tiles_input_qc_no_skeleton.py. crop_qc.tsv
stays for the exclusions that are not skeleton ones (user decision 2026-12-21 10:53): outside BIDS mode a
morphologist_failed reason writes it, so the tests below exclude SUBJECT through a Bad row of <input>/qc/qc.tsv.
Each test goes through RunCorticalTiles.run() with the crop step mocked and reads input_qc.tsv, so it holds wherever
the check sits. _Stage still lays skeleton files and answers aims.read on them, for the tests that show the input QC
ignores them.

REQ-PRECHECK-BDRABCZUK-C218627BFB24: crop_qc.tsv, written exactly when a morphologist_failed reason excludes a subject.
REQ-PRECHECK-BDRABCZUK-855E37DF2C71: pipeline_loop_2mm.json names crop_qc.tsv.
REQ-PRECHECK-BDRABCZUK-9F5806895C50: the crop command names crop_qc.tsv, so the exclusion holds whatever the config.
REQ-NTUI-BDRABCZUK-E78CDFDFBF9A: a run writing no crop_qc.tsv and given no --sk_qc_path passes no such option.
REQ-NTUI-BDRABCZUK-0401777EE012: a relative --sk_qc_path stays the input QC file of such a run.
REQ-PRECHECK-BDRABCZUK-28A35D9CC2DF: the DatasetConfig default names the segmentation folder.
REQ-ARGDISC-BDRABCZUK-161BED1F0AB4: the DatasetConfig default graph folder.
"""

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import pytest
from soma import aims

from champollion_pipeline.config import DatasetConfig
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import read_qc_tsv
from tests.stage2_layout import QC_OPTION, TEMPLATE_CONFIG, StageRun, add_graphs
from tests.stage2_skeletons import (  # noqa: F401 - the fixture overrides the conftest stub in this file
    SIDES,
    SKELETON_FILE,
    _stub_stage2_skeletons,
    skeleton_volume,
)

REPO_DIR = Path(__file__).resolve().parent.parent
CROP_SCRIPT_DIR = REPO_DIR / "external/cortical_tiles/cortical_tiles/brainvisa"

CROP_SCRIPT = "generate_sulcal_regions"
QC_FILE = "input_qc.tsv"
CROP_QC_FILE = "crop_qc.tsv"
GRAPH_FOLDER = "graphs"
SKELETON_FOLDER = "segmentation"
SUBJECT = "sub-002"
OTHER_SUBJECT = "sub-001"
FAILED = "morphologist_failed"
MORPHOLOGIST_QC_HEADER = ("participant_id", "bids", "morpho_qc")
ANY_ACQUISITION_SKELETON_PATH = "t1mri/*/default_analysis/segmentation"
ANY_ACQUISITION_GRAPH_PATH = "t1mri/*/default_analysis/folds/3.3/base"


@dataclass
class _Stage:
    """A stage 2 input tree, and how aims.read answers on its skeletons (by file name)."""

    root: Path
    unreadable: dict[str, Exception] = field(default_factory=dict)
    empty: set[str] = field(default_factory=set)

    @property
    def input_dir(self) -> Path:
        return self.root / "input"

    def add_subject(
        self,
        subject: str,
        *,
        graphs: str = SIDES,
        skeletons: str = SIDES,
        graph_folder: str = GRAPH_FOLDER,
        skeleton_folder: str = SKELETON_FOLDER,
    ) -> None:
        """Lay ``subject``: a graph per hemisphere of ``graphs``, a skeleton per hemisphere of ``skeletons``."""
        add_graphs(self.input_dir, subject, graph_folder, graphs)
        (self.input_dir / subject).mkdir(parents=True, exist_ok=True)
        for side in skeletons:
            self.add_file(subject, skeleton_folder, SKELETON_FILE.format(side=side, subject=subject))

    def add_file(self, subject: str, folder: str, name: str) -> None:
        path = self.input_dir / subject / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def fail_morphologist(self, *subjects: str) -> None:
        """Write <input>/qc/qc.tsv: a Bad morpho_qc row for each of ``subjects``, its bids cell naming no entity."""
        lines = [MORPHOLOGIST_QC_HEADER, *((subject, subject, "Bad") for subject in subjects)]
        path = self.input_dir / "qc" / "qc.tsv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join("\t".join(line) + "\n" for line in lines), encoding="utf-8")

    def read_volume(self, path: str, *_args, **_kwargs):
        """aims.read on this tree."""
        name = Path(path).name
        if name in self.unreadable:
            raise self.unreadable[name]
        return skeleton_volume(0) if name in self.empty else skeleton_volume()

    def run(  # noqa: PLR0913 - one keyword per stage case
        self,
        extra_args: tuple[str, ...] = (),
        *,
        path_to_graph: str = GRAPH_FOLDER,
        path_sk_with_hull: str = SKELETON_FOLDER,
        crop_status: int = 0,
        has_finished_crops: bool = False,
        config_overrides: dict | None = None,
    ) -> StageRun:
        """Run the stage on the template config with ``config_overrides``.

        The crop subprocess returns ``crop_status``, ``has_finished_crops`` skips it.
        """
        output_dir = self.root / "output"
        output_dir.mkdir(exist_ok=True)
        config_path = output_dir / TEMPLATE_CONFIG.name
        template = json.loads(TEMPLATE_CONFIG.read_text(encoding="utf-8"))
        config_path.write_text(json.dumps({**template, **(config_overrides or {})}), encoding="utf-8")
        crop_commands = []

        def execute(command, *_args, **_kwargs):
            if any(CROP_SCRIPT in str(part) for part in command):
                crop_commands.append([str(part) for part in command])
            return crop_status

        script = RunCorticalTiles()
        script.parse_args(
            [
                str(self.input_dir),
                str(output_dir),
                "--path_to_graph",
                path_to_graph,
                "--path_sk_with_hull",
                path_sk_with_hull,
                *extra_args,
            ]
        )
        with (
            patch.object(aims, "read", side_effect=self.read_volume),
            patch.object(script, "validate_paths", return_value=True),
            patch.object(script, "_preflight_check", return_value=not has_finished_crops),
            patch.object(script, "execute_command", side_effect=execute),
            patch.object(script, "_generate_mask_npys"),
            patch("champollion_pipeline.run_cortical_tiles.add_left_and_right_volumes.add_left_and_right_volumes"),
            patch("champollion_pipeline.run_cortical_tiles.remove_ventricle.remove_ventricle"),
        ):
            status = script.run()
        derivatives = output_dir / DERIVATIVES_FOLDER
        rows = {record["participant_id"]: record for record in read_qc_tsv(derivatives / QC_FILE)}
        config = json.loads(config_path.read_text(encoding="utf-8"))
        return StageRun(status, crop_commands, rows, derivatives / CROP_QC_FILE, config)


@pytest.fixture
def stage(tmp_path) -> _Stage:
    return _Stage(tmp_path)


def _sk_qc_file(folder: Path, rows: dict[str, int]) -> Path:
    """Write a --sk_qc_path file in ``folder``, ``rows`` mapping each participant_id to its qc."""
    path = folder / "sk_qc.tsv"
    lines = ["participant_id\tqc", *(f"{subject}\t{qc}" for subject, qc in rows.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _excluded_stage(stage: _Stage) -> _Stage:
    """SUBJECT failed Morphologist, OTHER_SUBJECT passes: the run excludes SUBJECT from the crop step."""
    stage.add_subject(SUBJECT)
    stage.add_subject(OTHER_SUBJECT)
    stage.fail_morphologist(SUBJECT)
    return stage


# ====================== REQ-PRECHECK-BDRABCZUK-C218627BFB24: crop_qc.tsv ======================


@pytest.mark.parametrize("has_finished_crops", [False, True], ids=["crop-step", "kept-crops"])
def test_crop_qc_holds_the_qc_1_rows(stage, has_finished_crops):
    """Finished crops skip the crop step: the run still writes crop_qc.tsv."""
    run = _excluded_stage(stage).run(has_finished_crops=has_finished_crops)

    assert run.reason(SUBJECT) == FAILED
    assert run.crop_qc_rows() == [(OTHER_SUBJECT, 1)]


def test_crop_qc_leaves_out_each_qc_0_subject(stage):
    """Beside the morphologist_failed reason, the graph and the --sk_qc_path file reasons keep a subject out too."""
    no_graph, excluded = "sub-003", "sub-004"
    stage.add_subject(SUBJECT)
    stage.add_subject(no_graph, graphs="L")
    stage.add_subject(excluded)
    stage.add_subject(OTHER_SUBJECT)
    stage.fail_morphologist(SUBJECT)
    sk_qc = _sk_qc_file(stage.root, {SUBJECT: 1, no_graph: 1, excluded: 0, OTHER_SUBJECT: 1})

    run = stage.run((QC_OPTION, str(sk_qc)))

    assert run.crop_qc_rows() == [(OTHER_SUBJECT, 1)]


def test_no_sk_qc_option_without_crop_qc(stage):
    """A run with no morphologist_failed reason hands cortical_tiles what it handed it before, a missing graph
    included: no crop_qc.tsv, no skel_qc_path, no --sk_qc_path option."""
    stage.add_subject(SUBJECT, graphs="L")
    stage.add_subject(OTHER_SUBJECT)

    run = stage.run()

    assert not run.crop_qc_path.exists()
    assert run.config["skel_qc_path"] == ""
    assert QC_OPTION not in run.crop_commands[0]


# ====================== REQ-PRECHECK-BDRABCZUK-855E37DF2C71: pipeline_loop_2mm.json ======================


@pytest.mark.parametrize("has_finished_crops", [False, True], ids=["crop-step", "kept-crops"])
def test_config_names_crop_qc(stage, has_finished_crops):
    """Finished crops skip the crop step: the config of the run still names crop_qc.tsv."""
    run = _excluded_stage(stage).run(has_finished_crops=has_finished_crops)

    assert Path(run.config["skel_qc_path"]) == run.crop_qc_path


# ====================== REQ-PRECHECK-BDRABCZUK-9F5806895C50: crop command ======================


def _user_qc_args(stage: _Stage, has_user_file: bool) -> tuple[str, ...]:
    """The --sk_qc_path arguments of a run: a file passing both subjects, or none."""
    return (QC_OPTION, str(_sk_qc_file(stage.root, {SUBJECT: 1, OTHER_SUBJECT: 1}))) if has_user_file else ()


@pytest.mark.parametrize("has_user_file", [True, False], ids=["user-file", "no-user-file"])
def test_crop_command_names_crop_qc(stage, has_user_file):
    run = _excluded_stage(stage).run(_user_qc_args(stage, has_user_file))

    assert run.crop_qc_option() == run.crop_qc_path


@pytest.fixture
def crop_script(monkeypatch):
    """The real generate_sulcal_regions module, its regions left unrun; it imports its sibling as a top-level module."""
    monkeypatch.syspath_prepend(str(CROP_SCRIPT_DIR))
    module = importlib.import_module("generate_sulcal_regions")
    monkeypatch.setattr(module, "_run_regions", lambda *_args: set())
    return module


def _subjects_kept_by_crop_step(crop_script, run: StageRun, subjects: list[str]) -> list[str]:
    """Resolve the config as generate_sulcal_regions.py does on the crop command, then select ``subjects`` by QC.

    The selection is the QC gate of generate_sulcal_regions.valid_subjects: the subject folders compute_kept_folders
    keeps from the rows fetch_qc_rows reads in the resolved skel_qc_path.
    """
    (command,) = run.crop_commands
    sk_qc_path = command[command.index(QC_OPTION) + 1] if QC_OPTION in command else ""
    config, _ = crop_script.generate_sulcal_regions(
        regions=[],
        sides=[],
        input_types=[],
        path_dataset=command[command.index("-d") + 1],
        verbose=0,
        output_dir=None,
        path_to_graph=GRAPH_FOLDER,
        path_sk_with_hull=SKELETON_FOLDER,
        sk_qc_path=sk_qc_path,
        njobs=1,
    )
    rows = crop_script.scan_qc.fetch_qc_rows(config["skel_qc_path"])
    return crop_script.scan_qc.compute_kept_folders(subjects, rows)


@pytest.mark.parametrize("has_user_file", [True, False], ids=["user-file", "no-user-file"])
@pytest.mark.parametrize(
    "config_overrides",
    [
        pytest.param({}, id="template-with-local"),
        pytest.param({"supervised_output_dir": "/synthetic/supervised"}, id="config-without-local"),
    ],
)
def test_exclusion_reaches_cortical_tiles_whatever_the_config(stage, crop_script, config_overrides, has_user_file):
    """With no "$local" left, cortical_tiles overwrites skel_qc_path by its option: the subject must stay out."""
    run = _excluded_stage(stage).run(_user_qc_args(stage, has_user_file), config_overrides=config_overrides)

    assert _subjects_kept_by_crop_step(crop_script, run, [SUBJECT, OTHER_SUBJECT]) == [OTHER_SUBJECT]


# ====================== REQ-NTUI-BDRABCZUK-0401777EE012: relative --sk_qc_path ======================


def test_relative_sk_qc_path_on_a_crop_qc_run(stage, monkeypatch):
    """The relative file still feeds the input QC; cortical_tiles reads crop_qc.tsv, by its absolute path."""
    launch_dir = stage.root / "launch"
    launch_dir.mkdir()
    _sk_qc_file(launch_dir, {SUBJECT: 0, OTHER_SUBJECT: 1})
    _excluded_stage(stage)
    monkeypatch.chdir(launch_dir)

    run = stage.run((QC_OPTION, "sk_qc.tsv"))

    assert run.reason(SUBJECT) == f"excluded_by_sk_qc;{FAILED}"
    assert run.crop_qc_option() == run.crop_qc_path


# ====================== the crop status ======================


def test_failed_crop_status_stays(stage):
    """A failed crop step keeps its status: only a run that would return 0 turns partial."""
    run = _excluded_stage(stage).run(crop_status=1)

    assert run.status == 1


# ====================== REQ-PRECHECK-BDRABCZUK-28A35D9CC2DF: default skeleton folder ======================


def test_default_skeleton_path_is_the_segmentation_folder():
    assert DatasetConfig().path_sk_with_hull == ANY_ACQUISITION_SKELETON_PATH


# ====================== REQ-ARGDISC-BDRABCZUK-161BED1F0AB4: default graph folder ======================


def test_default_graph_path_is_any_acquisition_base_folder():
    assert DatasetConfig().path_to_graph == ANY_ACQUISITION_GRAPH_PATH
