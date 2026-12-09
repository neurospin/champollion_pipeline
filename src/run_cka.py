#!/usr/bin/env python3
"""
Compare two sets of champollion embeddings using CKA coherence.

Single-pair mode (both paths are CSV/PT files):
    python3 src/run_cka.py --path_a A.csv --path_b B.csv --output_dir /tmp/cka

Flat-directory mode (output of put_together_embeddings — CSVs directly in the dir):
    python3 src/run_cka.py \
        --path_a /combined/trained/ \
        --path_b /combined/reference/ \
        --output_dir /tmp/cka_comparison

Nested-directory mode (raw model directories with per-region subdirs):
    python3 src/run_cka.py \
        --path_a /models/Champollion_V1_script/ \
        --subpath_a UKBioBank_embeddings_best_model/full_embeddings.csv \
        --path_b /models/Champollion_V1_after_ablation/ \
        --subpath_b ukb40_random_embeddings/full_embeddings.csv \
        --output_dir /tmp/cka_comparison
"""

import logging
import os
import re
import sys
from datetime import datetime
from glob import glob
from os import makedirs
from os.path import basename, isdir, isfile, join
from pathlib import Path

from champollion_utils.script_builder import ScriptBuilder

from champollion_pipeline.derivatives_layout import compute_run_log_path
from champollion_pipeline.process_setup import init_pipeline_process
from cka_subject_keys import (
    COPY_NAMES,
    PAIRING_FILE,
    KeyPatternError,
    SubjectFileError,
    compile_key_pattern,
    compute_key_pairing,
    compute_side_keys,
    describe_side_problems,
    fetch_subject_ids,
    save_keyed_copy,
    save_pairing_tsv,
)

logger = logging.getLogger(__name__)

CKA_MODULE = "champollion.metrics.cka_coherence"

_MODEL_ID_SUFFIX_RE = re.compile(r"_?name\d{2}-\d{2}-\d{2}--\d+")

ID_REGEX_HELP = (
    "Pair subjects by subject key: a Python regular expression with exactly one capture group, searched "
    "anywhere in each --subject_column value; the key is the group text. Without it (and without "
    "--id-regex-a / --id-regex-b) subjects pair by exact ID."
)
ID_REGEX_SIDE_HELP = "Regular expression used in place of --id-regex for the {side} embeddings."
MIN_COMMON_HELP = "With a regex option only: a pair sharing fewer subject keys than this fails."


class _PairFailure(Exception):
    """A region pair that subject-key pairing cannot run; the message is the reason."""


def _region_matches(region: str, filename: str) -> bool:
    """True when the region name of a CSV file equals ``region`` or starts with ``region`` + '_'.

    The region name is the file name without its model-ID and ``_embeddings.csv`` parts, so
    ``STs`` selects ``STs_left`` but not ``STsbr_left``.
    """
    name = _MODEL_ID_SUFFIX_RE.sub("", filename.removesuffix("_embeddings.csv"))
    return name == region or name.startswith(region + "_")


class RunCKA(ScriptBuilder):
    def __init__(self):
        super().__init__(
            script_name="run_cka",
            description="Compare two sets of champollion embeddings using CKA coherence.",
        )
        (
            self.add_required_argument("--path_a", "Path to first embeddings (CSV/PT file or directory).")
            .add_required_argument("--path_b", "Path to second embeddings (CSV/PT file or directory).")
            .add_required_argument("--output_dir", "Directory to write CKA results.")
            .add_optional_argument("--name_a", "Label for the first set of embeddings.", default="A")
            .add_optional_argument("--name_b", "Label for the second set of embeddings.", default="B")
            .add_optional_argument(
                "--subpath_a",
                "Sub-path appended to each region directory under --path_a in nested mode "
                "(e.g. 'UKBioBank_embeddings_best_model/full_embeddings.csv'). "
                "Ignored in flat-directory mode.",
                default="full_embeddings.csv",
            )
            .add_optional_argument(
                "--subpath_b",
                "Sub-path appended to each region directory under --path_b in nested mode "
                "(e.g. 'ukb40_random_embeddings/full_embeddings.csv'). "
                "Ignored in flat-directory mode.",
                default="full_embeddings.csv",
            )
            .add_optional_argument(
                "--subject_column",
                "Subject ID column name in CSV files.",
                default="ID",
            )
            .add_optional_argument(
                "--region",
                "Run CKA on a single region only (matched by filename stem in flat mode, "
                "or directory name in nested mode).",
                default=None,
            )
            .add_optional_argument("--id-regex", ID_REGEX_HELP, default=None)
            .add_optional_argument("--id-regex-a", ID_REGEX_SIDE_HELP.format(side="--path_a"), default=None)
            .add_optional_argument("--id-regex-b", ID_REGEX_SIDE_HELP.format(side="--path_b"), default=None)
            .add_optional_argument("--min-common", MIN_COMMON_HELP, default=10, type_=int)
        )

    def _key_patterns(self) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None] | None:
        """Side patterns of a keyed run, None without any regex option; a bad pattern exits 2."""
        texts = {
            "--id-regex": self.args.id_regex,
            "--id-regex-a": self.args.id_regex_a,
            "--id-regex-b": self.args.id_regex_b,
        }
        if all(text is None for text in texts.values()):
            return None
        compiled = {}
        for flag, text in texts.items():
            if text is None:
                continue
            try:
                compiled[flag] = compile_key_pattern(text)
            except KeyPatternError as err:
                self.parser.error(f"{flag}: {err}")
        common = compiled.get("--id-regex")
        return compiled.get("--id-regex-a", common), compiled.get("--id-regex-b", common)

    def _keyed_pair(self, label: str, file_a: str, file_b: str, out: str, patterns: tuple) -> tuple[str, str] | None:
        """Key-renamed copies of one pair for the CKA module, or None after one ERROR record."""
        try:
            return self._keyed_copies(label, (file_a, file_b), out, patterns)
        except _PairFailure as failure:
            logger.error(f"{label}: {failure}; embeddings {file_a} and {file_b}")
            return None

    def _keyed_copies(self, label: str, files: tuple, out: str, patterns: tuple) -> tuple[str, str]:
        """The six steps of _keyed_pair; the first failing step raises _PairFailure."""
        for path in files:
            if Path(path).suffix.lower() == ".pt":
                raise _PairFailure(f"{path}: .pt embeddings are not supported with --id-regex")
        column = self.args.subject_column
        sides = []
        for path, pattern in zip(files, patterns, strict=True):
            try:
                sides.append(compute_side_keys(fetch_subject_ids(path, column), pattern))
            except (SubjectFileError, OSError) as err:
                raise _PairFailure(f"{path}: {err}") from err
        problems = [
            f"{path}: {text}" for path, side in zip(files, sides, strict=True) for text in describe_side_problems(side)
        ]
        if problems:
            raise _PairFailure("; ".join(problems))
        pairing = compute_key_pairing(*sides)
        copies = tuple(join(out, name) for name in COPY_NAMES)
        try:
            makedirs(out, exist_ok=True)
            save_pairing_tsv(join(out, PAIRING_FILE), pairing)
            logger.trace(
                f"{label}: {pairing.shared} subject keys in both files, {pairing.only_a} only in "
                f"{self.args.name_a}, {pairing.only_b} only in {self.args.name_b}"
            )
            if pairing.shared < self.args.min_common:
                raise _PairFailure(
                    f"{pairing.shared} shared subject keys, fewer than --min-common {self.args.min_common}"
                )
            for path, side, copy in zip(files, sides, copies, strict=True):
                save_keyed_copy(path, copy, column, side.keys)
        except OSError as err:
            raise _PairFailure(f"cannot write in {out}: {err}") from err
        return copies

    def _warn_one_side(self, paths: list) -> None:
        """One WARNING per region whose embeddings file exists on one side only (keyed directory runs)."""
        for region, path in paths:
            logger.warning(f"{region}: embeddings file on one side only, region skipped: {path}")

    def _cka_cmd(self, file_a: str, file_b: str, out: str) -> list:
        return [
            sys.executable,
            "-m",
            CKA_MODULE,
            f"{self.args.name_a}:{file_a}",
            f"{self.args.name_b}:{file_b}",
            "--output-dir",
            out,
            "--subject-column",
            self.args.subject_column,
        ]

    def _run_pairs(self, pairs: list) -> int:
        """Run CKA on a list of (label, file_a, file_b) tuples."""
        found = 0
        for label, file_a, file_b in pairs:
            logger.trace(f"Running CKA for {label}")
            out = join(self.args.output_dir, label)
            rc = self.execute_command(self._cka_cmd(file_a, file_b, out))
            if rc != 0:
                logger.warning(f"CKA failed for {label} (exit code {rc})")
            found += 1
        return found

    def _run_keyed_pairs(self, pairs: list, patterns: tuple | None) -> tuple[int, int]:
        """Run CKA on each pair; return (CKA runs, failing region pairs). Without ``patterns``: _run_pairs.

        In a keyed run the CKA module reads the pair's key-renamed copies; a pair whose copies cannot be made,
        or whose CKA exits non-zero, is a failing region pair, and the next pair still runs.
        """
        if patterns is None:
            return self._run_pairs(pairs), 0
        found = 0
        failed = 0
        for label, file_a, file_b in pairs:
            logger.trace(f"Running CKA for {label}")
            out = join(self.args.output_dir, label)
            copies = self._keyed_pair(label, file_a, file_b, out, patterns)
            if copies is None:
                failed += 1
                continue
            rc = self.execute_command(self._cka_cmd(*copies, out))
            if rc != 0:
                logger.error(f"{label}: CKA module exited with {rc}; embeddings {file_a} and {file_b}")
                failed += 1
            found += 1
        return found, failed

    def _selected(self, filename: str) -> bool:
        """True when the --region selection keeps the flat-mode CSV ``filename`` (always without --region)."""
        return not self.args.region or _region_matches(self.args.region, filename)

    def _run_single_pair(self, path_a: str, path_b: str, patterns: tuple | None) -> int:
        """Single-pair mode: CKA on the two files, or on their key-renamed copies in a keyed run (2 on failure)."""
        if not isfile(path_a):
            raise FileNotFoundError(f"--path_a not found: {path_a}")
        if not isfile(path_b):
            raise FileNotFoundError(f"--path_b not found: {path_b}")
        inputs = (path_a, path_b)
        if patterns is not None:
            inputs = self._keyed_pair("single pair", path_a, path_b, self.args.output_dir, patterns)
            if inputs is None:
                return 2
        return self.execute_command(self._cka_cmd(*inputs, self.args.output_dir))

    def _warn_unpaired(self, patterns: tuple | None, paths_a: dict, paths_b: dict, what: str) -> None:
        """Flat mode: name each one-side region in a keyed run; count the unmatched path_a files otherwise.

        ``paths_a`` / ``paths_b`` map the pairing name (basename or model ID) of each side to its CSV path.
        """
        if patterns is None:
            missing_b = sorted(set(paths_a) - set(paths_b))
            if missing_b:
                logger.warning(f"{len(missing_b)} file(s) in path_a have {what} in path_b (skipped)")
            return
        paths = {**paths_a, **paths_b}
        found = [
            (basename(paths[n]).removesuffix("_embeddings.csv"), paths[n]) for n in sorted(set(paths_a) ^ set(paths_b))
        ]
        self._warn_one_side([(region, path) for region, path in found if self._selected(basename(path))])

    def _nested_b_only(self, path_b: str, subdirs_a: list, patterns: tuple | None) -> list:
        """(region, path) of each nested-mode region with a --subpath_b file and no --path_a subdirectory.

        Keyed runs only: empty when ``patterns`` is None.
        """
        if patterns is None:
            return []
        return [
            (region, join(path_b, region, self.args.subpath_b))
            for region in sorted(os.listdir(path_b))
            if region not in subdirs_a
            and isfile(join(path_b, region, self.args.subpath_b))
            and (not self.args.region or region == self.args.region)
        ]

    def default_log_path(self) -> str:
        """Run-log path of a bare --log: <--output_dir>/.log/run_cka_<stamp>.log."""
        return compute_run_log_path(self.args.output_dir, self.script_name, datetime.now().astimezone())

    def run(self):  # noqa: C901, PLR0915 - linear CLI script body; split deferred (user decision 2026-10-23)
        path_a = self.args.path_a
        path_b = self.args.path_b
        patterns = self._key_patterns()
        makedirs(self.args.output_dir, exist_ok=True)

        # --- Single-pair mode ---
        if not isdir(path_a) and not isdir(path_b):
            return self._run_single_pair(path_a, path_b, patterns)

        if not isdir(path_a):
            raise NotADirectoryError(f"--path_a must be a directory in directory mode: {path_a}")
        if not isdir(path_b):
            raise NotADirectoryError(f"--path_b must be a directory in directory mode: {path_b}")

        subdirs_a = [d for d in os.listdir(path_a) if isdir(join(path_a, d))]
        # Enter nested mode only when path_a has subdirs but no direct CSVs.
        # A lone models_cache subdir alongside CSVs should not trigger nested mode.
        csvs_a_list = sorted(glob(join(path_a, "*.csv")))

        if subdirs_a and not csvs_a_list:
            # --- Nested mode: path/{region}/{subpath} ---
            regions = sorted(subdirs_a)
            if self.args.region:
                regions = [r for r in regions if r == self.args.region]
                if not regions:
                    raise ValueError(f"Region '{self.args.region}' not found under {path_a}")

            pairs = []
            for region in regions:
                file_a = join(path_a, region, self.args.subpath_a)
                file_b = join(path_b, region, self.args.subpath_b)
                if not isfile(file_a):
                    logger.warning(f"[skip] {region}: missing {file_a}")
                    continue
                if not isfile(file_b):
                    logger.warning(f"[skip] {region}: missing {file_b}")
                    continue
                pairs.append((region, file_a, file_b))
            self._warn_one_side(self._nested_b_only(path_b, subdirs_a, patterns))
        else:
            # --- Flat mode: CSVs directly in each directory ---
            csvs_b_list = sorted(glob(join(path_b, "*.csv")))
            csvs_a = {basename(p): p for p in csvs_a_list}
            csvs_b = {basename(p): p for p in csvs_b_list}
            common = sorted(set(csvs_a) & set(csvs_b))

            if common:
                # Exact basename match (same naming convention on both sides)
                if self.args.region:
                    common = [n for n in common if _region_matches(self.args.region, n)]
                    if not common:
                        raise ValueError(f"No CSV matching region '{self.args.region}' found in both directories.")
                pairs = [(name.removesuffix("_embeddings.csv"), csvs_a[name], csvs_b[name]) for name in common]
                self._warn_unpaired(patterns, csvs_a, csvs_b, "no match")
            else:
                # Fallback: match by the model timestamp ID embedded in the filename
                # (e.g. "name07-58-00--111"), which is stable across naming conventions.
                _mid_re = re.compile(r"name\d{2}-\d{2}-\d{2}--\d+")

                def _mid(path):
                    m = _mid_re.search(basename(path))
                    return m.group(0) if m else None

                def _first_per_model_id(paths):
                    """First of paths per model ID: on sorted paths, a tie keeps the sorted-first CSV."""
                    first = {}
                    for path in paths:
                        model_id = _mid(path)
                        if not model_id:
                            continue
                        kept = first.setdefault(model_id, path)
                        if kept != path:
                            logger.warning(
                                f"Model ID {model_id} is shared by {kept} and {path}: pairing {kept}, "
                                "the first in sorted order"
                            )
                    return first

                id_to_a = _first_per_model_id(csvs_a_list)
                id_to_b = _first_per_model_id(csvs_b_list)
                common_ids = sorted(set(id_to_a) & set(id_to_b))
                if self.args.region:
                    common_ids = [
                        mid for mid in common_ids if _region_matches(self.args.region, basename(id_to_a[mid]))
                    ]
                    if not common_ids:
                        raise ValueError(f"No CSV matching region '{self.args.region}' found in both directories.")
                pairs = [
                    (basename(id_to_a[mid]).removesuffix("_embeddings.csv"), id_to_a[mid], id_to_b[mid])
                    for mid in common_ids
                ]
                self._warn_unpaired(patterns, id_to_a, id_to_b, "no model-ID match")

        if not pairs:
            raise RuntimeError(
                "No matching embedding pairs found. "
                "In nested mode, check --subpath_a / --subpath_b. "
                "In flat mode, both directories must contain identically named CSV files."
            )

        found, failed = self._run_keyed_pairs(pairs, patterns)
        total = len(subdirs_a) if (subdirs_a and not csvs_a_list) else len(csvs_a_list)
        logger.output(f"CKA completed for {found}/{total} regions. Results in {self.args.output_dir}")
        return 2 if failed else 0


def main():
    init_pipeline_process()
    script = RunCKA()
    return script.main()


if __name__ == "__main__":
    exit(main())
