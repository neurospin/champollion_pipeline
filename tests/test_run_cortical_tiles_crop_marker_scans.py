#!/usr/bin/env python3
"""
Stage 2 on an output that already holds crops of the Mask version (DEF-CTFAIL-BDRABCZUK-B24C16267112): a first run
cropped the scans of one subjects folder; a second run, on another subjects folder into the same output and without
--overwrite, must crop each passing scan that has no crop yet, and keep the crops of the scans cropped before. A scan
of the second run's input that the first run cropped only in part loses its crop files of the Mask version, then is
cropped again in each Sulcal region of the run; one that now fails the input QC, or that the input folder no longer
holds (no_subject_folder), leaves the subject CSVs while another scan passes the input QC. With --region-masks the
same rules hold for the hemispheres the pairs give the Mask version. A scan named in a skip list of the output counts
as handled: no crop subprocess for it, its crop files kept. When no scan passes the input QC, run() exits
with its error and changes no file of the crops folder (user decisions of 2026-12-08, Task
TASK-CTFAIL-BDRABCZUK-6E5408922A81).

The crops_complete.marker lists region model names (hemispheres), not scans: it must not be read as covering a scan
it never saw, whether it names no region model name (an old marker, read as listing the 56) or lists each hemisphere
of the run.

Synthetic fixtures only (tmp_path). The crop subprocess is faked by ``_FakeCropStep``: it adds the scans of the run's
input to the subject CSV and array of each region, side and kind it crops (-r, -i, -y), then drops each row whose
scan has a row in the QC file it is handed (--sk_qc_path) and that row does not keep it (qc_removed_subjects, then a
restricted stack). A scan with no row in that file keeps its rows: the rule of cortical_tiles once its child Task
TASK-CTFAIL-BDRABCZUK-4DB478AF739C (cortical_tiles ledger) is merged and the submodule pin bumped; cortical_tiles at
the current pin drops those rows too. The output QC is the real one; mask arrays, whole-brain fusion and ventricle
removal are mocked.

The REQ comments cite root ids (``alm get --root``).
"""

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from cortical_tiles.brainvisa.utils.crop_subjects import qc_removed_subjects
from cortical_tiles.brainvisa.utils.skip_list import record_skip

from champollion_pipeline.derivatives_layout import HEMISPHERES, compute_region_model_name
from champollion_pipeline.run_cortical_tiles import INPUT_QC_FILENAME
from champollion_pipeline.utils.cortical_tiles_config import compute_versioned_crops_dir, write_marker_names
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from tests.stage2_layout import add_crop_marker, add_crops, add_graphs, crop_array, crop_csv, parsed_script

_MODULE = "champollion_pipeline.run_cortical_tiles"
_CROP_SCRIPT = "generate_sulcal_regions.py"
_VERSION = "canonical_corrected_26_1"
_REGIONS = ("S.C.-sylv.", "S.T.s.")
_KINDS = ("skeleton", "foldlabel")
_SIDES = "LR"
_OLD_SCAN = "sub-01"  # cropped by the first run, from another subjects folder
_NEW_SCAN = "sub-02"  # the only scan of the second run's subjects folder
_OTHER_SCAN = "sub-03"  # a scan of another cohort, in a wrong subjects folder
_ALREADY_EXIST = "already exist"
_OLD_MARKER = "old marker naming no region model name"
_LISTING_MARKER = "marker listing each hemisphere of the run"
_CROPPED_REGION_MARKER = "marker listing each hemisphere of the Sulcal region cropped before"
_SAMPLE_DIRS = {"skeleton": "crops", "foldlabel": "labels"}  # per-scan crop folder of each kind, after the side
_SKIPPED_SIDE = "L"  # the side on which a skip list of the output names the old scan
_SKIP_STEP = "generate_foldlabels"


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage2_output_qc():
    """Run the real output QC: overrides the conftest fixture of the same name."""


def _option_values(command, option):
    """Values following ``option`` in ``command`` up to the next option; [] when ``option`` is absent."""
    if option not in command:
        return []
    values = []
    for part in command[command.index(option) + 1 :]:
        if part.startswith("-"):
            break
        values.append(part)
    return values


def _listed_scans(crops_dir, region, side, kind):
    """Scans the <side><kind>_subject.csv of ``region`` lists, in file order; [] without the file."""
    path = crop_csv(crops_dir, region, side, kind)
    if not path.is_file():
        return []
    return path.read_text().split()[1:]


def _qc_file_scans(qc_path):
    """Scans the QC file at ``qc_path`` has a row for; none without a file."""
    if not qc_path or not Path(qc_path).is_file():
        return set()
    with open(qc_path, newline="", encoding="utf-8") as qc_file:
        return {row["participant_id"] for row in csv.DictReader(qc_file, delimiter="\t")}


def _cropped_regions(commands):
    """Sulcal regions the crop ``commands`` crop together: their -r values, the run's for a command without -r."""
    return {region for command in commands for region in _option_values(command, "-r") or _REGIONS}


def _scan_crop_file(crops_dir, region, side, kind, scan):
    """Path of the <scan>_cropped_<kind>.nii.gz file of ``scan`` in the mask folder of ``region``."""
    return Path(crops_dir) / region / "mask" / f"{side}{_SAMPLE_DIRS[kind]}" / f"{scan}_cropped_{kind}.nii.gz"


def _scan_crop_files(crops_dir, scans):
    """Paths, relative to ``crops_dir``, of the <scan>_cropped_<kind>.nii.gz files of ``scans`` it holds, sorted."""
    return sorted(
        str(path.relative_to(crops_dir)) for scan in scans for path in Path(crops_dir).rglob(f"{scan}_cropped_*.nii.gz")
    )


def _cropped_hemispheres(commands, version):
    """(Sulcal region, side) pairs the crop ``commands`` with --masks ``version`` crop together."""
    return {
        (region, side)
        for command in commands
        if (_option_values(command, "--masks") or [_VERSION]) == [version]
        for region in _option_values(command, "-r") or _REGIONS
        for side in _option_values(command, "-i") or _SIDES
    }


def _csvs_listing(output_dir, scan):
    """(Sulcal region, side, kind) of each subject CSV of the run's crops folder that lists ``scan``."""
    crops_dir = _crops_dir(output_dir)
    return [
        (region, side, kind)
        for region in _REGIONS
        for side in _SIDES
        for kind in _KINDS
        if scan in _listed_scans(crops_dir, region, side, kind)
    ]


def _folder_files(folder):
    """Relative path -> bytes of each file under ``folder``."""
    return {
        str(path.relative_to(folder)): path.read_bytes() for path in sorted(Path(folder).rglob("*")) if path.is_file()
    }


def _write_stack(crops_dir, region, side, kind, scans):
    """Write the subject CSV and the array of ``kind`` for ``scans``, one row each."""
    array = crop_array(crops_dir, region, side, kind)
    array.parent.mkdir(parents=True, exist_ok=True)
    np.save(array, np.zeros((len(scans), 1)))
    crop_csv(crops_dir, region, side, kind).write_text("\n".join(["Subject", *scans]) + "\n")


@dataclass
class _FakeCropStep:
    """generate_sulcal_regions.py as the command line drives it, cropping ``new_scans`` (the scans of the run's input)
    into its crops folder."""

    output_dir: Path
    new_scans: tuple[str, ...] = (_NEW_SCAN,)
    commands: list[list[str]] = field(default_factory=list)
    scan_files: list[list[str]] = field(default_factory=list)  # per command, the crop files of new_scans at its start

    def __call__(self, command, *_args, **_kwargs):
        if not any(_CROP_SCRIPT in str(part) for part in command):
            return 0
        command = [str(part) for part in command]
        self.commands.append(command)
        (version,) = _option_values(command, "--masks") or [_VERSION]
        crops_dir = _crops_dir(self.output_dir, version)
        self.scan_files.append(_scan_crop_files(crops_dir, self.new_scans))
        regions = _option_values(command, "-r") or list(_REGIONS)
        sides = _option_values(command, "-i") or list(_SIDES)
        qc_path = (_option_values(command, "--sk_qc_path") or [""])[0]
        for region in regions:
            for side in sides:
                for kind in _option_values(command, "-y"):
                    scans = list(dict.fromkeys([*_listed_scans(crops_dir, region, side, kind), *self.new_scans]))
                    listed = _qc_file_scans(qc_path)
                    removed = qc_removed_subjects(qc_path, [scan for scan in scans if scan in listed])
                    _write_stack(crops_dir, region, side, kind, [scan for scan in scans if scan not in removed])
                add_crops(crops_dir, list(self.new_scans), [region], ("mask",), side)
        return 0


@dataclass
class _StageRun:
    """What the second run did: its status, the fake crop step and the output folder."""

    status: int | None
    crop_step: _FakeCropStep
    output_dir: Path


def _crops_dir(output_dir, version=_VERSION):
    return Path(compute_versioned_crops_dir(str(Path(output_dir) / DERIVATIVES_FOLDER), version))


def _run_names():
    """Region model names of each hemisphere of the run's Sulcal regions."""
    return [compute_region_model_name(region, hemisphere) for region in _REGIONS for hemisphere in HEMISPHERES]


def _lay_first_run(output_dir, marker, scans=(_OLD_SCAN,), regions=_REGIONS):
    """Lay what the first run left: the crops of ``scans`` in each of ``regions``, side and kind, and the marker."""
    crops_dir = _crops_dir(output_dir)
    for region in regions:
        for side in _SIDES:
            for kind in _KINDS:
                _write_stack(crops_dir, region, side, kind, list(scans))
    add_crops(crops_dir, list(scans), list(regions), ("mask",))
    if marker == _OLD_MARKER:
        add_crop_marker(crops_dir)
    elif marker == _CROPPED_REGION_MARKER:
        write_marker_names(
            str(crops_dir), [compute_region_model_name(regions[0], hemisphere) for hemisphere in HEMISPHERES]
        )
    else:
        write_marker_names(str(crops_dir), _run_names())


def _lay_partly_cropped_scan(output_dir, marker):
    """Lay a first run that cropped the old scan in the first Sulcal region of the run only."""
    _lay_first_run(output_dir, marker, regions=_REGIONS[:1])


def _lay_partly_cropped_scan_with_files(output_dir, marker):
    """_lay_partly_cropped_scan, plus the old scan's crop file of each kind and side in the region cropped before."""
    _lay_partly_cropped_scan(output_dir, marker)
    crops_dir = _crops_dir(output_dir)
    for side in _SIDES:
        for kind in _KINDS:
            path = _scan_crop_file(crops_dir, _REGIONS[0], side, kind, _OLD_SCAN)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()


def _lay_both_scans_cropped(output_dir, marker):
    """Lay a first run that cropped the old and the new scan in each Sulcal region of the run."""
    _lay_first_run(output_dir, marker, scans=(_OLD_SCAN, _NEW_SCAN))


def _lay_skipped_scan(output_dir, marker):
    """Lay a first run that cropped the old scan in each Sulcal region of side R only, with its crop file of each
    kind there, and a skip list of the output naming it on side L, so that no subject CSV of side L lists it."""
    _lay_first_run(output_dir, marker)
    crops_dir = _crops_dir(output_dir)
    for region in _REGIONS:
        for kind in _KINDS:
            _write_stack(crops_dir, region, _SKIPPED_SIDE, kind, [])
            path = _scan_crop_file(crops_dir, region, "R", kind, _OLD_SCAN)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    derivatives = Path(output_dir) / DERIVATIVES_FOLDER
    record_skip(derivatives, _SKIPPED_SIDE, _SKIP_STEP, _OLD_SCAN, ValueError("no fold graph"))


def _paired_masks():
    """--region-masks pairing each hemisphere of the run with the Mask version."""
    return ("--region-masks", *[f"{name}={_VERSION}" for name in _run_names()])


def _input_qc_rows(output_dir):
    """participant_id -> (qc, reason) of the input_qc.tsv the run wrote."""
    path = Path(output_dir) / DERIVATIVES_FOLDER / INPUT_QC_FILENAME
    with open(path, newline="", encoding="utf-8") as qc_file:
        return {row["participant_id"]: (row["qc"], row["reason"]) for row in csv.DictReader(qc_file, delimiter="\t")}


def _write_sk_qc(root, qc_of_scans=((_NEW_SCAN, 1),)):
    """A --sk_qc_path file giving each (scan, qc) of ``qc_of_scans`` a row; by default it covers the new subjects
    folder only, as a QC file of the second cohort does."""
    path = Path(root) / "sk_qc.tsv"
    path.write_text("participant_id\tqc\n" + "".join(f"{scan}\t{qc}\n" for scan, qc in qc_of_scans))
    return path


def _run_second(root, marker=_LISTING_MARKER, *, extra=(), scans=(_NEW_SCAN,), lay=_lay_first_run):
    """Run run() on a subjects folder holding ``scans``, into the output ``lay(output_dir, marker)`` leaves."""
    input_dir, output_dir = Path(root) / "input", Path(root) / "output"
    for scan in scans:
        add_graphs(input_dir, scan)
    output_dir.mkdir()
    lay(output_dir, marker)
    crop_step = _FakeCropStep(output_dir, tuple(scans))
    script = parsed_script(input_dir, output_dir, "--regions", *_REGIONS, *extra)
    with (
        patch.object(script, "validate_paths", return_value=True),
        patch.object(script, "execute_command", side_effect=crop_step),
        patch.object(script, "_generate_mask_npys"),
        patch(f"{_MODULE}.add_left_and_right_volumes.add_left_and_right_volumes"),
        patch(f"{_MODULE}.remove_ventricle.remove_ventricle"),
    ):
        status = script.run()
    return _StageRun(status, crop_step, output_dir)


# REQ-CTFAIL-BDRABCZUK-22D41D7F4AF1
@pytest.mark.parametrize("marker", (_OLD_MARKER, _LISTING_MARKER))
def test_uncropped_scan_starts_the_crop_step_beside_a_marker_listing_each_hemisphere(tmp_path, marker):
    run = _run_second(tmp_path, marker, extra=("--masks", _VERSION))

    assert run.crop_step.commands, f"no crop subprocess, though {_NEW_SCAN} passed the input QC and has no crop"


# REQ-CTFAIL-BDRABCZUK-B01177F1D5C6
def test_uncropped_scan_starts_a_crop_pass_of_its_paired_mask_version(tmp_path):
    pairs = [f"{name}={_VERSION}" for name in _run_names()]

    run = _run_second(tmp_path, extra=("--region-masks", *pairs))

    versions = [_option_values(command, "--masks") for command in run.crop_step.commands]
    assert [_VERSION] in versions, f"no crop pass with Mask version {_VERSION}, though {_NEW_SCAN} has no crop there"


# REQ-CTFAIL-BDRABCZUK-BDC36A0E86E8
def test_uncropped_scan_logs_no_already_exist_warning(tmp_path, pipeline_caplog):
    _run_second(tmp_path, extra=("--masks", _VERSION))

    warnings = [
        record.getMessage()
        for record in pipeline_caplog.records
        if record.levelno == logging.WARNING and _ALREADY_EXIST in record.getMessage()
    ]
    assert warnings == []


# REQ-CTFAIL-BDRABCZUK-E76D28BA0086
def test_new_scan_crops_keep_the_rows_of_the_scans_cropped_before(tmp_path):
    sk_qc = _write_sk_qc(tmp_path)

    run = _run_second(tmp_path, extra=("--masks", _VERSION, "--sk_qc_path", str(sk_qc)))

    crops_dir = _crops_dir(run.output_dir)
    listed = {
        (region, side, kind): sorted(_listed_scans(crops_dir, region, side, kind))
        for region in _REGIONS
        for side in _SIDES
        for kind in _KINDS
    }
    assert listed == dict.fromkeys(listed, sorted([_OLD_SCAN, _NEW_SCAN]))


# REQ-CTFAIL-BDRABCZUK-67D6254A96FE
@pytest.mark.parametrize("marker", (_CROPPED_REGION_MARKER, _LISTING_MARKER))
def test_scan_with_crops_of_one_region_is_recropped_in_each_region(tmp_path, marker):
    run = _run_second(tmp_path, marker, extra=("--masks", _VERSION), scans=(_OLD_SCAN,), lay=_lay_partly_cropped_scan)

    cropped = _cropped_regions(run.crop_step.commands)
    assert cropped == set(_REGIONS), f"{_OLD_SCAN}, cropped in {_REGIONS[0]} only, recropped in {sorted(cropped)}"


# REQ-CTFAIL-BDRABCZUK-783E4C2C822A
def test_scan_failing_the_input_qc_after_a_crop_leaves_the_subject_csvs(tmp_path):
    sk_qc = _write_sk_qc(tmp_path, ((_OLD_SCAN, 0), (_NEW_SCAN, 1)))

    run = _run_second(
        tmp_path,
        extra=("--masks", _VERSION, "--sk_qc_path", str(sk_qc)),
        scans=(_OLD_SCAN, _NEW_SCAN),
        lay=_lay_both_scans_cropped,
    )

    assert _input_qc_rows(run.output_dir)[_NEW_SCAN][0] == "1", f"{_NEW_SCAN} must pass the input QC"
    listing = _csvs_listing(run.output_dir, _OLD_SCAN)
    assert listing == [], f"{_OLD_SCAN} failed the input QC, still listed in the subject CSVs of {listing}"


# REQ-CTFAIL-BDRABCZUK-783E4C2C822A
def test_scan_absent_from_the_input_folder_after_a_crop_leaves_the_subject_csvs(tmp_path):
    sk_qc = _write_sk_qc(tmp_path, ((_OLD_SCAN, 1), (_NEW_SCAN, 1)))  # a cohort file, without --sk_qc_input_only

    run = _run_second(tmp_path, extra=("--masks", _VERSION, "--sk_qc_path", str(sk_qc)))

    rows = _input_qc_rows(run.output_dir)
    assert rows[_OLD_SCAN] == ("0", "no_subject_folder")
    assert rows[_NEW_SCAN][0] == "1", f"{_NEW_SCAN} must pass the input QC"
    listing = _csvs_listing(run.output_dir, _OLD_SCAN)
    assert listing == [], (
        f"{_OLD_SCAN} has no subject folder in the input, still listed in the subject CSVs of {listing}"
    )


# REQ-CTFAIL-BDRABCZUK-C97D07E51A8B
@pytest.mark.parametrize("marker", (_CROPPED_REGION_MARKER, _LISTING_MARKER))
def test_scan_with_crops_of_one_region_loses_its_crop_files_before_the_crop_step(tmp_path, marker):
    run = _run_second(
        tmp_path, marker, extra=("--masks", _VERSION), scans=(_OLD_SCAN,), lay=_lay_partly_cropped_scan_with_files
    )

    assert run.crop_step.commands, f"no crop subprocess, though {_OLD_SCAN} has no crop of {_REGIONS[1]}"
    left = run.crop_step.scan_files[0]
    assert left == [], f"crop files of {_OLD_SCAN} still in the crops folder when the crop step starts: {left}"


# REQ-CTFAIL-BDRABCZUK-0292B4B51B90
@pytest.mark.parametrize("marker", (_CROPPED_REGION_MARKER, _LISTING_MARKER))
def test_scan_with_crops_of_one_paired_hemisphere_is_recropped_in_each_paired_hemisphere(tmp_path, marker):
    run = _run_second(tmp_path, marker, extra=_paired_masks(), scans=(_OLD_SCAN,), lay=_lay_partly_cropped_scan)

    cropped = _cropped_hemispheres(run.crop_step.commands, _VERSION)
    wanted = {(region, side) for region in _REGIONS for side in _SIDES}
    assert cropped == wanted, f"{_OLD_SCAN}, cropped in {_REGIONS[0]} only, recropped in {sorted(cropped)}"


# REQ-CTFAIL-BDRABCZUK-E7C1ACFEA0A9
@pytest.mark.parametrize("marker", (_CROPPED_REGION_MARKER, _LISTING_MARKER))
def test_scan_with_crops_of_one_paired_hemisphere_loses_its_crop_files_before_the_crop_pass(tmp_path, marker):
    run = _run_second(
        tmp_path, marker, extra=_paired_masks(), scans=(_OLD_SCAN,), lay=_lay_partly_cropped_scan_with_files
    )

    assert run.crop_step.commands, f"no crop subprocess, though {_OLD_SCAN} has no crop of {_REGIONS[1]}"
    left = run.crop_step.scan_files[0]
    assert left == [], (
        f"crop files of {_OLD_SCAN} still in crops/{_VERSION}/2mm when the first crop pass starts: {left}"
    )


# REQ-CTFAIL-BDRABCZUK-37EA6E7A6601
def test_scan_failing_the_input_qc_after_a_paired_crop_leaves_the_subject_csvs(tmp_path):
    sk_qc = _write_sk_qc(tmp_path, ((_OLD_SCAN, 0), (_NEW_SCAN, 1)))

    run = _run_second(
        tmp_path,
        extra=(*_paired_masks(), "--sk_qc_path", str(sk_qc)),
        scans=(_OLD_SCAN, _NEW_SCAN),
        lay=_lay_both_scans_cropped,
    )

    assert _input_qc_rows(run.output_dir)[_NEW_SCAN][0] == "1", f"{_NEW_SCAN} must pass the input QC"
    listing = _csvs_listing(run.output_dir, _OLD_SCAN)
    assert listing == [], f"{_OLD_SCAN} failed the input QC, still listed in the subject CSVs of {listing}"


# REQ-CTFAIL-BDRABCZUK-72A5E0E21DE4
@pytest.mark.parametrize("masks", (("--masks", _VERSION), _paired_masks()), ids=("masks", "region-masks"))
def test_no_scan_passing_the_input_qc_leaves_the_crops_unchanged(tmp_path, masks):
    """A wrong subjects folder and a cohort --sk_qc_path file: each scan cropped before gets qc 0 no_subject_folder,
    the folder's own scan qc 0 from the file, so no scan passes the input QC."""
    sk_qc = _write_sk_qc(tmp_path, ((_OLD_SCAN, 1), (_NEW_SCAN, 1), (_OTHER_SCAN, 0)))
    before = {}

    def lay(output_dir, marker):
        _lay_both_scans_cropped(output_dir, marker)
        before.update(_folder_files(_crops_dir(output_dir)))

    run = _run_second(tmp_path, extra=(*masks, "--sk_qc_path", str(sk_qc)), scans=(_OTHER_SCAN,), lay=lay)

    assert {qc for qc, _reason in _input_qc_rows(run.output_dir).values()} == {"0"}
    assert run.status == 1
    after = _folder_files(_crops_dir(run.output_dir))
    changed = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
    assert changed == [], f"no scan passed the input QC, yet the crops folder changed: {changed}"


# REQ-CTFAIL-BDRABCZUK-22D41D7F4AF1, REQ-CTFAIL-BDRABCZUK-67D6254A96FE, REQ-CTFAIL-BDRABCZUK-0292B4B51B90,
# REQ-CTFAIL-BDRABCZUK-B01177F1D5C6, REQ-CTFAIL-BDRABCZUK-847D9F1A7A92
@pytest.mark.parametrize("masks", (("--masks", _VERSION), _paired_masks()), ids=("masks", "region-masks"))
def test_scan_named_in_a_skip_list_starts_no_crop_subprocess(tmp_path, masks):
    """A scan named in a skip list of the output counts as handled, though no subject CSV of that side lists it
    (user decision 2026-12-08)."""
    run = _run_second(tmp_path, extra=masks, scans=(_OLD_SCAN,), lay=_lay_skipped_scan)

    assert run.crop_step.commands == [], (
        f"{_OLD_SCAN}, named in the skip list of side {_SKIPPED_SIDE}, cropped again: {run.crop_step.commands}"
    )


# REQ-CTFAIL-BDRABCZUK-C97D07E51A8B, REQ-CTFAIL-BDRABCZUK-E7C1ACFEA0A9
@pytest.mark.parametrize("masks", (("--masks", _VERSION), _paired_masks()), ids=("masks", "region-masks"))
def test_scan_named_in_a_skip_list_keeps_its_crop_files(tmp_path, masks):
    """The crop files of a scan named in a skip list of the output stay (user decision 2026-12-08)."""
    before = []

    def lay(output_dir, marker):
        _lay_skipped_scan(output_dir, marker)
        before.extend(_scan_crop_files(_crops_dir(output_dir), [_OLD_SCAN]))

    run = _run_second(tmp_path, extra=masks, scans=(_OLD_SCAN,), lay=lay)

    after = _scan_crop_files(_crops_dir(run.output_dir), [_OLD_SCAN])
    assert before, f"the fixture laid no crop file of {_OLD_SCAN}"
    assert after == before, f"crop files of {_OLD_SCAN}, named in a skip list, changed: {before} -> {after}"
