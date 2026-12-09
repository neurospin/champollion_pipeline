"""Subject-key matching in src/run_cka.py (TASK-CKAKEY-BDRABCZUK-61235A6DF52D).

``--id-regex`` (with the per-side ``--id-regex-a`` / ``--id-regex-b``) maps each subject ID to the text of
the expression's single capture group, so that two acquisitions of the same subjects
(``aa0001_3TV0`` vs ``aa0001_3TV1``) pair in the champollion_V1 CKA module.

REQ-CKAKEY-BDRABCZUK-15CB716379F5 (stakeholder): pairing by subject key in the three modes -> TestModes.
REQ-CKAKEY-BDRABCZUK-2134F30E466B: key = capture-group text -> TestKeyExtraction.
REQ-CKAKEY-BDRABCZUK-6665FC2EDF09 / -02069C675F98: per-side overrides -> TestKeyExtraction.
REQ-CKAKEY-BDRABCZUK-CDC819750DE4: a side without an expression keeps its IDs -> TestKeyExtraction.
REQ-CKAKEY-BDRABCZUK-94F6FF207417 / -D4ED8016DED8: invalid expression, capture groups != 1 -> exit 2.
REQ-CKAKEY-BDRABCZUK-C457033871E9 / -5E94499B9E25: non-matching ID -> exit 2, ERROR record.
REQ-CKAKEY-BDRABCZUK-FFB8E5C152E9 (head -34CED776F421) / -94262E89DF44: duplicate key in one file -> exit 2,
    ERROR record.
REQ-CKAKEY-BDRABCZUK-F5828A4CD6D6 / -BE0CEB11A270 (head -4BC7561DD5B1): --min-common default 10, too few shared
    keys -> exit 2.
REQ-CKAKEY-BDRABCZUK-66D42D5C5216 / -0106FC3064FB / -A259986FDD2B / -BD43E14CA9C3 (supersede -2BE0CC1E125A,
    -E206ADA035D7 / -30BF796D23CF, -C088348DB810 / -FDD853DE9F8E, -734304A072FA / -448176F8A789, -021677989C9B):
    directory modes, a failing region pair (Term TERM-CKAKEY-BDRABCZUK-333AD7A5FBC5, one case per failure kind) ->
    CKA skipped, ERROR naming the region and both paths, other pairs processed, exit 2 (also when every pair
    fails) -> TestFailingRegionPair, TestPtInDirectoryMode.
REQ-CKAKEY-BDRABCZUK-880ACB7647D7 / -DDE871521035: a region on one side only -> WARNING naming it, exit status
    unchanged -> TestOneSideRegion.
REQ-CKAKEY-BDRABCZUK-8543179FBD6B: subject keys are text, leading zeros kept -> TestLeadingZeros.
REQ-CKAKEY-BDRABCZUK-503CAF9EBC04 / -84EBF470E306: a .pt embeddings file with a regex option -> ERROR, exit 2.
REQ-CKAKEY-BDRABCZUK-6813D70C01AE / -3F2E4DD69F8D: a CSV without the --subject_column header -> ERROR, exit 2.
REQ-CKAKEY-BDRABCZUK-ACE9266094C0: the key comes from the first match anywhere in the ID (re.search).
REQ-CKAKEY-BDRABCZUK-15DF292DC646: LOG record with the shared / only-A / only-B counts.
REQ-CKAKEY-BDRABCZUK-753F33656CE7: pairing.tsv per pair.
REQ-CKAKEY-BDRABCZUK-523F5B086A01: the CKA module gets key-renamed CSV copies under --output_dir.
REQ-CKAKEY-BDRABCZUK-BC0D0B10368B: without the options, the original CSV paths.
REQ-CKAKEY-BDRABCZUK-C90ACCCA670C: README.md names the four options.

Tiny synthetic CSVs only. The CKA subprocess is never launched: ``execute_command`` is replaced by a
recorder, and the files it would read are inspected instead.
"""

import csv
import re
import sys
from pathlib import Path

import pytest

import run_cka
from run_cka import CKA_MODULE, RunCKA
from tests.log_assertions import LOG

LOGGER = "run_cka"
README = Path(__file__).resolve().parents[1] / "README.md"
NEW_OPTIONS = ("--id-regex", "--id-regex-a", "--id-regex-b", "--min-common")
REGEX = r"^(aa\d{4})_3TV\d$"
SUBJECTS = [f"aa{n:04d}" for n in range(1, 13)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ids(keys, acquisition):
    """Subject IDs of ``keys`` for one acquisition, e.g. aa0001_3TV0."""
    return [f"{key}_3TV{acquisition}" for key in keys]


def _write_csv(path: Path, ids, column: str = "ID") -> Path:
    """Write a tiny embeddings CSV: the subject column then dim1, dim2."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{column},dim1,dim2"] + [f"{sid},{k}.5,{k}.25" for k, sid in enumerate(ids)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _rows(path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _column(path, column: str = "ID") -> list[str]:
    return [row[column] for row in _rows(path)]


def _known_options() -> set[str]:
    """Option strings run_cka's parser accepts, read from its --help text."""
    return set(re.findall(r"--[a-z][a-z0-9_-]*", RunCKA().parser.format_help()))


def _run(monkeypatch, argv: list, failing_labels: tuple = ()) -> tuple[int, list]:
    """Run ``run_cka.main()`` on argv; return (process exit status, recorded CKA commands).

    A new option in argv must be one run_cka accepts, so that an argparse "unrecognized arguments"
    exit 2 never passes for a regex exit 2. The recorded CKA command of a region label in
    ``failing_labels`` returns status 1, as a failing champollion_V1 CKA module would.
    """
    unknown = [arg for arg in argv if arg in NEW_OPTIONS and arg not in _known_options()]
    assert not unknown, f"run_cka does not accept {unknown}"
    calls = []

    def _fake_execute(self, cmd, shell=False):
        calls.append(cmd)
        return 1 if Path(cmd[cmd.index("--output-dir") + 1]).name in failing_labels else 0

    monkeypatch.setattr(sys, "argv", ["run_cka.py", *argv])
    monkeypatch.setattr("champollion_utils.script_builder.check_for_updates", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(RunCKA, "execute_command", _fake_execute)
    try:
        status = run_cka.main()
    except SystemExit as exc:
        status = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except Exception:  # an uncaught exception ends the process with status 1
        status = 1
    return status, calls


def _cka_files(cmd: list) -> tuple[str, str]:
    """The --path_a and --path_b CSV paths of one recorded CKA command (``name:path`` arguments)."""
    assert cmd[:3] == [sys.executable, "-m", CKA_MODULE]
    return cmd[3].split(":", 1)[1], cmd[4].split(":", 1)[1]


def _shared_subjects(cmd: list, column: str = "ID") -> set[str]:
    """Subject values the CKA module would find in both files of a command."""
    file_a, file_b = _cka_files(cmd)
    return set(_column(file_a, column)) & set(_column(file_b, column))


def _base(a, b, out) -> list:
    return ["--path_a", str(a), "--path_b", str(b), "--output_dir", str(out)]


def _messages(caplog, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == level]


@pytest.fixture
def cka_caplog(caplog):
    caplog.set_level(1, logger=LOGGER)
    return caplog


@pytest.fixture
def pair(tmp_path):
    """Single-pair inputs: the same 12 subjects, acquisition 3TV0 in A and 3TV1 in B."""
    a = _write_csv(tmp_path / "a.csv", _ids(SUBJECTS, 0))
    b = _write_csv(tmp_path / "b.csv", _ids(SUBJECTS, 1))
    return a, b, tmp_path / "out"


# ---------------------------------------------------------------------------
# Stakeholder: pairing by subject key in the three modes
# ---------------------------------------------------------------------------


class TestModes:
    def test_single_pair_mode_pairs_by_key(self, monkeypatch, pair):
        a, b, out = pair
        status, calls = _run(monkeypatch, [*_base(a, b, out), "--id-regex", REGEX])
        assert status == 0
        assert len(calls) == 1
        assert _shared_subjects(calls[0]) == set(SUBJECTS)

    def test_flat_mode_pairs_by_key(self, monkeypatch, tmp_path):
        _write_csv(tmp_path / "A" / "STs_left_embeddings.csv", _ids(SUBJECTS, 0))
        _write_csv(tmp_path / "B" / "STs_left_embeddings.csv", _ids(SUBJECTS, 1))
        status, calls = _run(
            monkeypatch, [*_base(tmp_path / "A", tmp_path / "B", tmp_path / "out"), "--id-regex", REGEX]
        )
        assert status == 0
        assert len(calls) == 1
        assert _shared_subjects(calls[0]) == set(SUBJECTS)

    def test_nested_mode_pairs_by_key(self, monkeypatch, tmp_path):
        _write_csv(tmp_path / "A" / "STs_left" / "full_embeddings.csv", _ids(SUBJECTS, 0))
        _write_csv(tmp_path / "B" / "STs_left" / "full_embeddings.csv", _ids(SUBJECTS, 1))
        status, calls = _run(
            monkeypatch, [*_base(tmp_path / "A", tmp_path / "B", tmp_path / "out"), "--id-regex", REGEX]
        )
        assert status == 0
        assert len(calls) == 1
        assert _shared_subjects(calls[0]) == set(SUBJECTS)


# ---------------------------------------------------------------------------
# Key extraction and per-side expressions
# ---------------------------------------------------------------------------


class TestKeyExtraction:
    def test_key_is_capture_group_text(self, monkeypatch, tmp_path):
        a = _write_csv(tmp_path / "a.csv", [f"sub-{n:03d}_ses-1" for n in range(1, 13)])
        b = _write_csv(tmp_path / "b.csv", [f"sub-{n:03d}_ses-2" for n in range(1, 13)])
        status, calls = _run(monkeypatch, [*_base(a, b, tmp_path / "out"), "--id-regex", r"^sub-(\d{3})_ses-\d$"])
        assert status == 0
        file_a, file_b = _cka_files(calls[0])
        expected = [f"{n:03d}" for n in range(1, 13)]
        assert _column(file_a) == expected
        assert _column(file_b) == expected

    def test_id_regex_a_overrides_id_regex(self, monkeypatch, pair):
        a, b, out = pair
        argv = [*_base(a, b, out), "--id-regex", r"^(aa\d{4})_3TV1$", "--id-regex-a", r"^(aa\d{4})_3TV0$"]
        status, calls = _run(monkeypatch, argv)
        assert status == 0
        assert _column(_cka_files(calls[0])[0]) == SUBJECTS

    def test_id_regex_b_overrides_id_regex(self, monkeypatch, pair):
        a, b, out = pair
        argv = [*_base(a, b, out), "--id-regex", r"^(aa\d{4})_3TV0$", "--id-regex-b", r"^(aa\d{4})_3TV1$"]
        status, calls = _run(monkeypatch, argv)
        assert status == 0
        assert _column(_cka_files(calls[0])[1]) == SUBJECTS

    def test_first_match_anywhere_in_id(self, monkeypatch, tmp_path):
        # The key sits after a prefix, and a later run of the ID also matches: only the first match
        # found anywhere (re.search) yields 12 distinct keys; re.match / re.fullmatch match nothing.
        a = _write_csv(tmp_path / "a.csv", [f"site-{key}_3TV0_ref-aa9999" for key in SUBJECTS])
        b = _write_csv(tmp_path / "b.csv", [f"site-{key}_3TV1_ref-aa9999" for key in SUBJECTS])
        status, calls = _run(monkeypatch, [*_base(a, b, tmp_path / "out"), "--id-regex", r"(aa\d{4})"])
        assert status == 0
        file_a, file_b = _cka_files(calls[0])
        assert _column(file_a) == SUBJECTS
        assert _column(file_b) == SUBJECTS

    def test_side_without_regex_keeps_ids(self, monkeypatch, tmp_path):
        a = _write_csv(tmp_path / "a.csv", _ids(SUBJECTS, 0))
        b = _write_csv(tmp_path / "b.csv", SUBJECTS)
        status, calls = _run(monkeypatch, [*_base(a, b, tmp_path / "out"), "--id-regex-a", r"^(aa\d{4})_3TV0$"])
        assert status == 0
        assert _column(_cka_files(calls[0])[1]) == SUBJECTS
        assert _shared_subjects(calls[0]) == set(SUBJECTS)


# ---------------------------------------------------------------------------
# Expression validation: exit 2
# ---------------------------------------------------------------------------


class TestRegexValidation:
    @pytest.mark.parametrize("flag", ["--id-regex", "--id-regex-a", "--id-regex-b"])
    def test_invalid_regex_exits_2(self, monkeypatch, pair, flag):
        a, b, out = pair
        status, calls = _run(monkeypatch, [*_base(a, b, out), flag, "(aa[0-9"])
        assert status == 2
        assert calls == []

    @pytest.mark.parametrize("pattern", [r"^aa\d{4}_3TV\d$", r"^(aa)(\d{4})_3TV\d$"], ids=["no_group", "two_groups"])
    @pytest.mark.parametrize("flag", ["--id-regex", "--id-regex-a", "--id-regex-b"])
    def test_capture_group_count_other_than_one_exits_2(self, monkeypatch, pair, flag, pattern):
        a, b, out = pair
        status, calls = _run(monkeypatch, [*_base(a, b, out), flag, pattern])
        assert status == 2
        assert calls == []


# ---------------------------------------------------------------------------
# Subject ID that the expression does not match
# ---------------------------------------------------------------------------


def _pair_with_extra_a_id(tmp_path, extra_id: str) -> tuple[Path, Path, Path]:
    """Single-pair inputs as in ``pair``, plus one more subject ID at the end of file A."""
    a = _write_csv(tmp_path / "a.csv", [*_ids(SUBJECTS, 0), extra_id])
    b = _write_csv(tmp_path / "b.csv", _ids(SUBJECTS, 1))
    return a, b, tmp_path / "out"


def _run_id_regex(monkeypatch, paths: tuple) -> tuple[int, list]:
    """Run run_cka on the (A, B, output) ``paths`` with --id-regex REGEX."""
    return _run(monkeypatch, [*_base(*paths), "--id-regex", REGEX])


@pytest.fixture
def unmatched_pair(tmp_path):
    return _pair_with_extra_a_id(tmp_path, "visit_x42")


class TestUnmatchedId:
    def test_unmatched_id_exits_2(self, monkeypatch, unmatched_pair):
        status, calls = _run_id_regex(monkeypatch, unmatched_pair)
        assert status == 2
        assert calls == []

    def test_unmatched_id_logged(self, monkeypatch, unmatched_pair, cka_caplog):
        _run_id_regex(monkeypatch, unmatched_pair)
        assert any("visit_x42" in message for message in _messages(cka_caplog, 40))


# ---------------------------------------------------------------------------
# Two rows of one file with the same key
# ---------------------------------------------------------------------------


@pytest.fixture
def duplicate_pair(tmp_path):
    return _pair_with_extra_a_id(tmp_path, "aa0007_3TV2")


class TestDuplicateKey:
    def test_duplicate_key_exits_nonzero(self, monkeypatch, duplicate_pair):
        status, _calls = _run_id_regex(monkeypatch, duplicate_pair)
        assert status == 2

    def test_duplicate_key_logged(self, monkeypatch, duplicate_pair, cka_caplog):
        _run_id_regex(monkeypatch, duplicate_pair)
        assert any("aa0007" in message for message in _messages(cka_caplog, 40))


# ---------------------------------------------------------------------------
# --min-common
# ---------------------------------------------------------------------------


def _pair_sharing(tmp_path, shared: int):
    """Inputs whose A and B share ``shared`` keys, each side with 2 keys of its own."""
    keys = [f"aa{n:04d}" for n in range(1, shared + 1)]
    a = _write_csv(tmp_path / "a.csv", _ids([*keys, "aa9001", "aa9002"], 0))
    b = _write_csv(tmp_path / "b.csv", _ids([*keys, "aa9101", "aa9102"], 1))
    return a, b


class TestMinCommon:
    def test_min_common_defaults_to_10(self, monkeypatch, tmp_path):
        a, b = _pair_sharing(tmp_path / "nine", 9)
        status, _calls = _run(monkeypatch, [*_base(a, b, tmp_path / "out9"), "--id-regex", REGEX])
        assert status == 2, "9 shared keys must fail under the default --min-common"
        a, b = _pair_sharing(tmp_path / "ten", 10)
        status, calls = _run(monkeypatch, [*_base(a, b, tmp_path / "out10"), "--id-regex", REGEX])
        assert status == 0, "10 shared keys must pass under the default --min-common"
        assert len(calls) == 1

    def test_fewer_shared_keys_than_min_common_exits_nonzero(self, monkeypatch, tmp_path):
        a, b = _pair_sharing(tmp_path, 4)
        status, _calls = _run(monkeypatch, [*_base(a, b, tmp_path / "out"), "--id-regex", REGEX, "--min-common", "5"])
        assert status == 2

    def test_shared_keys_equal_to_min_common_runs_cka(self, monkeypatch, tmp_path):
        a, b = _pair_sharing(tmp_path, 5)
        status, calls = _run(monkeypatch, [*_base(a, b, tmp_path / "out"), "--id-regex", REGEX, "--min-common", "5"])
        assert status == 0
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# Directory modes: failing region pair (Term TERM-CKAKEY-BDRABCZUK-333AD7A5FBC5)
# ---------------------------------------------------------------------------

GOOD_REGION = "STs_left"
BAD_REGION = "SC_right"  # sorts before GOOD_REGION: the good pair runs after the failing one
ONE_SIDE_REGION = "SOr_left"
EMPTY_KEY_REGEX = r"^(aa\d{4}|)_3TV\d$"  # the single group matches "" in "_3TV0"

# Every kind of failing region pair the user listed (2026-12-09), one test case each.
FAILURES = (
    "duplicate",  # two rows of one CSV file yield the same subject key
    "too_few",  # fewer shared subject keys than --min-common (default 10)
    "unmatched",  # a subject ID the expression does not match
    "no_column",  # a CSV header without the --subject_column value
    "empty_file",  # a CSV file of zero bytes
    "undecodable",  # a CSV file that is not UTF-8 text
    "empty_key",  # the capture group matches the empty string
    "blank_cell",  # an empty --subject_column cell on the side without an expression
    "write_fail",  # the pair's key-renamed copies and pairing.tsv cannot be written
    "cka_nonzero",  # the champollion_V1 CKA module exits non-zero for the pair
)
PRE_CKA_FAILURES = tuple(f for f in FAILURES if f != "cka_nonzero")

# (A IDs, B IDs) of the failing region pair, where the rows decide the failure.
BAD_REGION_IDS = {
    "duplicate": ([*_ids(SUBJECTS, 0), "aa0007_3TV2"], _ids(SUBJECTS, 1)),
    "too_few": (_ids(SUBJECTS[:4], 0), _ids(SUBJECTS[:4], 1)),
    "unmatched": ([*_ids(SUBJECTS, 0), "visit_x42"], _ids(SUBJECTS, 1)),
    "empty_key": ([*_ids(SUBJECTS, 0), "_3TV0"], _ids(SUBJECTS, 1)),
    "blank_cell": (_ids(SUBJECTS, 0), [*SUBJECTS, ""]),
}


def _region_csv(root: Path, side: str, region: str, mode: str) -> Path:
    if mode == "flat":
        return root / side / f"{region}_embeddings.csv"
    return root / side / region / "full_embeddings.csv"


def _regex_argv(failure: str) -> list:
    if failure == "blank_cell":  # B has no expression: its IDs are its keys (REQ-...-CDC819750DE4)
        return ["--id-regex-a", REGEX]
    if failure == "empty_key":
        return ["--id-regex", EMPTY_KEY_REGEX]
    return ["--id-regex", REGEX]


def _directory_with_failing_pair(root: Path, mode: str, failure: str) -> tuple[list, Path, Path]:
    """argv of a directory run over a good region pair and a failing one; the failing pair's two CSV files."""
    _write_csv(_region_csv(root, "A", GOOD_REGION, mode), _ids(SUBJECTS, 0))
    _write_csv(_region_csv(root, "B", GOOD_REGION, mode), SUBJECTS if failure == "blank_cell" else _ids(SUBJECTS, 1))
    ids_a, ids_b = BAD_REGION_IDS.get(failure, (_ids(SUBJECTS, 0), _ids(SUBJECTS, 1)))
    column_a = "Subject" if failure == "no_column" else "ID"  # the run keeps the default --subject_column ID
    bad_a = _write_csv(_region_csv(root, "A", BAD_REGION, mode), ids_a, column=column_a)
    bad_b = _write_csv(_region_csv(root, "B", BAD_REGION, mode), ids_b)
    if failure == "empty_file":
        bad_a.write_bytes(b"")
    elif failure == "undecodable":  # the 12 good rows, then a row with bytes that are not UTF-8
        bad_a.write_bytes(bad_a.read_bytes() + b"aa0013_3TV0,\xff\xfe,0.5\n")
    out = root / "out"
    if failure == "write_fail":  # a plain file where the pair's output directory goes
        out.mkdir()
        (out / BAD_REGION).write_text("not a directory\n")
    return [*_base(root / "A", root / "B", out), *_regex_argv(failure)], bad_a, bad_b


def _call_regions(calls: list) -> list[str]:
    """Region label of each recorded CKA command: the last part of its --output-dir."""
    return [Path(cmd[cmd.index("--output-dir") + 1]).name for cmd in calls]


def _good_call(calls: list) -> list:
    regions = _call_regions(calls)
    assert GOOD_REGION in regions, f"no CKA for {GOOD_REGION}: {regions}"
    return calls[regions.index(GOOD_REGION)]


@pytest.fixture(params=["flat", "nested"])
def mode(request):
    return request.param


@pytest.fixture(params=FAILURES)
def failure(request):
    return request.param


class TestFailingRegionPair:
    """User decision 2026-12-09: any per-pair failure in a directory mode fails only its region pair: an ERROR
    naming the region and the pair's paths, that pair skipped, the other pairs run, final exit 2."""

    def _run_dirs(self, monkeypatch, tmp_path, mode, failure):
        argv, bad_a, bad_b = _directory_with_failing_pair(tmp_path, mode, failure)
        failing = (BAD_REGION,) if failure == "cka_nonzero" else ()
        status, calls = _run(monkeypatch, argv, failing_labels=failing)
        return status, calls, bad_a, bad_b

    @pytest.mark.parametrize("failure", PRE_CKA_FAILURES)
    def test_failing_pair_cka_skipped(self, monkeypatch, tmp_path, mode, failure):
        _status, calls, _a, _b = self._run_dirs(monkeypatch, tmp_path, mode, failure)
        assert BAD_REGION not in _call_regions(calls)

    def test_failing_pair_error_names_region_and_paths(self, monkeypatch, tmp_path, mode, failure, cka_caplog):
        _status, _calls, bad_a, bad_b = self._run_dirs(monkeypatch, tmp_path, mode, failure)
        errors = _messages(cka_caplog, 40)
        wanted = (BAD_REGION, str(bad_a), str(bad_b))
        assert any(all(part in message for part in wanted) for message in errors), (
            f"no ERROR record holds {wanted}: {errors}"
        )

    def test_other_pairs_processed(self, monkeypatch, tmp_path, mode, failure):
        _status, calls, _a, _b = self._run_dirs(monkeypatch, tmp_path, mode, failure)
        assert _shared_subjects(_good_call(calls)) == set(SUBJECTS)

    def test_exit_2_after_other_pairs(self, monkeypatch, tmp_path, mode, failure):
        status, calls, _a, _b = self._run_dirs(monkeypatch, tmp_path, mode, failure)
        assert status == 2
        _good_call(calls)  # exit 2 comes after the CKA of the good pair

    def test_every_pair_failing_exits_2(self, monkeypatch, tmp_path, mode):
        for region in (BAD_REGION, GOOD_REGION):
            _write_csv(_region_csv(tmp_path, "A", region, mode), [*_ids(SUBJECTS, 0), "aa0007_3TV2"])
            _write_csv(_region_csv(tmp_path, "B", region, mode), _ids(SUBJECTS, 1))
        status, calls = _run(
            monkeypatch, [*_base(tmp_path / "A", tmp_path / "B", tmp_path / "out"), "--id-regex", REGEX]
        )
        assert status == 2
        assert calls == []


class TestPtInDirectoryMode:
    """Nested mode with a .pt --subpath_a: one subpath serves every region, so every region pair fails."""

    def _run_pt(self, monkeypatch, tmp_path):
        pts = {}
        for region in (BAD_REGION, GOOD_REGION):
            pt = tmp_path / "A" / region / "full_embeddings.pt"
            pt.parent.mkdir(parents=True)
            pt.write_bytes(b"not a csv")
            pts[region] = (pt, _write_csv(tmp_path / "B" / region / "full_embeddings.csv", _ids(SUBJECTS, 1)))
        argv = [*_base(tmp_path / "A", tmp_path / "B", tmp_path / "out"), "--subpath_a", "full_embeddings.pt"]
        return (*_run(monkeypatch, [*argv, "--id-regex", REGEX]), pts)

    def test_pt_pair_error_names_region_and_path(self, monkeypatch, tmp_path, cka_caplog):
        _status, _calls, pts = self._run_pt(monkeypatch, tmp_path)
        errors = _messages(cka_caplog, 40)
        for region, (pt, csv_b) in pts.items():
            wanted = (region, str(pt), str(csv_b))
            assert any(all(part in message for part in wanted) for message in errors), (
                f"no ERROR record holds {wanted}: {errors}"
            )

    def test_pt_pairs_exit_2(self, monkeypatch, tmp_path):
        status, calls, _pts = self._run_pt(monkeypatch, tmp_path)
        assert status == 2
        assert calls == []


# ---------------------------------------------------------------------------
# Directory modes: a region on one side only
# ---------------------------------------------------------------------------


def _directory_with_one_side_region(root: Path, mode: str, side: str) -> list:
    """argv of a directory run over a good region pair and a region whose CSV exists on ``side`` only."""
    _write_csv(_region_csv(root, "A", GOOD_REGION, mode), _ids(SUBJECTS, 0))
    _write_csv(_region_csv(root, "B", GOOD_REGION, mode), _ids(SUBJECTS, 1))
    _write_csv(_region_csv(root, side.upper(), ONE_SIDE_REGION, mode), _ids(SUBJECTS, 0 if side == "a" else 1))
    return [*_base(root / "A", root / "B", root / "out"), "--id-regex", REGEX]


class TestOneSideRegion:
    """User decision 2026-12-09: a region on one side only is a WARNING, is skipped, and leaves the exit status."""

    def test_one_side_region_warning_names_region(self, monkeypatch, tmp_path, mode, side, cka_caplog):
        _run(monkeypatch, _directory_with_one_side_region(tmp_path, mode, side))
        warnings = _messages(cka_caplog, 30)
        assert any(ONE_SIDE_REGION in message for message in warnings), f"no WARNING names {ONE_SIDE_REGION}"

    def test_one_side_region_keeps_exit_status(self, monkeypatch, tmp_path, mode, side):
        status, calls = _run(monkeypatch, _directory_with_one_side_region(tmp_path, mode, side))
        assert status == 0
        assert _call_regions(calls) == [GOOD_REGION]


# ---------------------------------------------------------------------------
# Subject keys are text
# ---------------------------------------------------------------------------


class TestLeadingZeros:
    def test_leading_zeros_kept(self, monkeypatch, tmp_path):
        # As numbers, "001" and "1" would be one key: B would hold duplicates and the run would exit 2.
        padded = [f"{n:03d}" for n in range(1, 13)]
        a = _write_csv(tmp_path / "a.csv", _ids(padded, 0))
        b = _write_csv(tmp_path / "b.csv", _ids([*padded, *(str(n) for n in range(1, 13))], 1))
        out = tmp_path / "out"
        status, calls = _run(monkeypatch, [*_base(a, b, out), "--id-regex", r"^(\d+)_3TV\d$"])
        assert status == 0
        assert _column(_cka_files(calls[0])[0]) == padded
        assert _shared_subjects(calls[0]) == set(padded)
        keys = [line.split("\t")[0] for line in (out / "pairing.tsv").read_text().splitlines()[1:]]
        assert keys == padded


# ---------------------------------------------------------------------------
# Inputs subject-key pairing does not cover: .pt files, CSV without the subject column
# ---------------------------------------------------------------------------


def _side_files(tmp_path, side: str, bad: Path, column: str = "ID") -> tuple[Path, Path]:
    """(--path_a, --path_b) with ``bad`` on ``side`` and a valid CSV, subject column ``column``, on the other."""
    good = _write_csv(tmp_path / "good.csv", _ids(SUBJECTS, 1), column=column)
    return (bad, good) if side == "a" else (good, bad)


def _pt_file(tmp_path) -> Path:
    path = tmp_path / "embeddings.pt"
    path.write_bytes(b"not a csv")
    return path


def _no_subject_column_argv(tmp_path, side: str) -> tuple[list, Path]:
    """argv with --subject_column Subject, where the CSV on ``side`` has only an ID column."""
    bad = _write_csv(tmp_path / "no_subject.csv", _ids(SUBJECTS, 0), column="ID")
    a, b = _side_files(tmp_path, side, bad, column="Subject")
    return [*_base(a, b, tmp_path / "out"), "--subject_column", "Subject", "--id-regex", REGEX], bad


@pytest.fixture(params=["a", "b"])
def side(request):
    return request.param


class TestUnsupportedInput:
    def test_pt_file_logged(self, monkeypatch, tmp_path, side, cka_caplog):
        pt = _pt_file(tmp_path)
        a, b = _side_files(tmp_path, side, pt)
        _run(monkeypatch, [*_base(a, b, tmp_path / "out"), "--id-regex", REGEX])
        errors = _messages(cka_caplog, 40)
        assert any(str(pt) in message for message in errors), f"no ERROR names {pt}: {errors}"

    def test_pt_file_exits_2(self, monkeypatch, tmp_path, side):
        a, b = _side_files(tmp_path, side, _pt_file(tmp_path))
        status, _calls = _run(monkeypatch, [*_base(a, b, tmp_path / "out"), "--id-regex", REGEX])
        assert status == 2

    def test_missing_subject_column_logged(self, monkeypatch, tmp_path, side, cka_caplog):
        argv, bad = _no_subject_column_argv(tmp_path, side)
        _run(monkeypatch, argv)
        errors = _messages(cka_caplog, 40)
        assert any(str(bad) in message for message in errors), f"no ERROR names {bad}: {errors}"

    def test_missing_subject_column_exits_2(self, monkeypatch, tmp_path, side):
        argv, _bad = _no_subject_column_argv(tmp_path, side)
        status, _calls = _run(monkeypatch, argv)
        assert status == 2


# ---------------------------------------------------------------------------
# Logged key counts
# ---------------------------------------------------------------------------


class TestKeyCountsLog:
    def test_key_counts_logged(self, monkeypatch, tmp_path, cka_caplog):
        only_a = [f"aa{n:04d}" for n in range(101, 105)]  # 4 keys
        only_b = [f"aa{n:04d}" for n in range(201, 208)]  # 7 keys
        a = _write_csv(tmp_path / "a.csv", _ids([*SUBJECTS, *only_a], 0))
        b = _write_csv(tmp_path / "b.csv", _ids([*SUBJECTS, *only_b], 1))
        status, _calls = _run(monkeypatch, [*_base(a, b, tmp_path / "out"), "--id-regex", REGEX])
        assert status == 0
        found = [m for m in _messages(cka_caplog, LOG) if {"12", "4", "7"} <= set(re.findall(r"\d+", m))]
        captured = [(r.name, r.levelno, r.getMessage()) for r in cka_caplog.records]
        assert len(found) == 1, f"expected one LOG record with the counts 12, 4 and 7; captured: {captured}"


# ---------------------------------------------------------------------------
# pairing.tsv
# ---------------------------------------------------------------------------


def _expected_pairing(keys) -> str:
    rows = ["key\tid_a\tid_b"] + [f"{k}\t{k}_3TV0\t{k}_3TV1" for k in sorted(keys)]
    return "\n".join(rows) + "\n"


class TestPairingTsv:
    def test_pairing_tsv_single_pair(self, monkeypatch, tmp_path):
        a = _write_csv(tmp_path / "a.csv", _ids([*reversed(SUBJECTS), "aa0500"], 0))
        b = _write_csv(tmp_path / "b.csv", _ids(SUBJECTS, 1))
        out = tmp_path / "out"
        status, _calls = _run(monkeypatch, [*_base(a, b, out), "--id-regex", REGEX])
        assert status == 0
        assert (out / "pairing.tsv").read_text() == _expected_pairing(SUBJECTS)

    def test_pairing_tsv_per_region_in_flat_mode(self, monkeypatch, tmp_path):
        left = SUBJECTS[:11]
        right = SUBJECTS[1:]
        _write_csv(tmp_path / "A" / "STs_left_embeddings.csv", _ids(left, 0))
        _write_csv(tmp_path / "B" / "STs_left_embeddings.csv", _ids(left, 1))
        _write_csv(tmp_path / "A" / "SC_right_embeddings.csv", _ids(right, 0))
        _write_csv(tmp_path / "B" / "SC_right_embeddings.csv", _ids(right, 1))
        out = tmp_path / "out"
        status, calls = _run(monkeypatch, [*_base(tmp_path / "A", tmp_path / "B", out), "--id-regex", REGEX])
        assert status == 0
        assert len(calls) == 2
        assert (out / "STs_left" / "pairing.tsv").read_text() == _expected_pairing(left)
        assert (out / "SC_right" / "pairing.tsv").read_text() == _expected_pairing(right)


# ---------------------------------------------------------------------------
# Renamed CSV copies for the CKA module
# ---------------------------------------------------------------------------


class TestRenamedCopies:
    def test_cka_module_gets_renamed_copies(self, monkeypatch, tmp_path):
        a = _write_csv(tmp_path / "in" / "a.csv", _ids(SUBJECTS, 0), column="Subject")
        b = _write_csv(tmp_path / "in" / "b.csv", _ids(SUBJECTS, 1), column="Subject")
        out = tmp_path / "out"
        argv = [*_base(a, b, out), "--subject_column", "Subject", "--id-regex", REGEX]
        status, calls = _run(monkeypatch, argv)
        assert status == 0
        for passed, original in zip(_cka_files(calls[0]), (a, b), strict=True):
            assert Path(passed).resolve().is_relative_to(out.resolve())
            expected = [{**row, "Subject": row["Subject"].split("_")[0]} for row in _rows(original)]
            assert _rows(passed) == expected


# ---------------------------------------------------------------------------
# No option: today's behaviour
# ---------------------------------------------------------------------------


class TestUnchangedWithoutRegex:
    def test_single_pair_passes_original_files(self, monkeypatch, pair):
        a, b, out = pair
        status, calls = _run(monkeypatch, _base(a, b, out))
        assert status == 0
        assert _cka_files(calls[0]) == (str(a), str(b))
        assert not (out / "pairing.tsv").exists()

    def test_flat_mode_passes_original_files(self, monkeypatch, tmp_path):
        file_a = _write_csv(tmp_path / "A" / "STs_left_embeddings.csv", SUBJECTS)
        file_b = _write_csv(tmp_path / "B" / "STs_left_embeddings.csv", SUBJECTS)
        status, calls = _run(monkeypatch, _base(tmp_path / "A", tmp_path / "B", tmp_path / "out"))
        assert status == 0
        assert _cka_files(calls[0]) == (str(file_a), str(file_b))


# ---------------------------------------------------------------------------
# Docs
# ---------------------------------------------------------------------------


def test_readme_names_subject_key_options():
    text = README.read_text()
    missing = [option for option in NEW_OPTIONS if not re.search(rf"{re.escape(option)}(?![\w-])", text)]
    assert not missing, f"README.md does not name {missing}"
