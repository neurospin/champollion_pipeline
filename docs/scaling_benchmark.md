# Scaling benchmark

How `champollion-pipeline --plan` scales with the number of subjects. Every figure on this page was measured on
rosette, inside `/neurospin/dico/bdrabczuk`, never on a local workstation and never with UK Biobank data.

## Method

`--plan` scans the input and builds the configuration without running a stage, so its wall time and peak memory are
the cost of discovery and planning alone.

1. Build a synthetic Morphologist-layout tree of N subjects (empty files, deterministic names, no real subject id):

   ```bash
   python scripts/bench/make_synthetic_tree.py 1000 --root /neurospin/dico/bdrabczuk/scaling_benchmark/n1000
   ```

   The script refuses a root that is not empty. Without `--root` it writes below
   `/neurospin/dico/bdrabczuk/scaling_benchmark/`. Repeat for 10 000 and 40 000 subjects, each in its own root. Each
   synthetic subject has 11 files.

2. Create the output folder with a `derivatives/` subfolder before the run. Without it the run stops on a
   `validate_paths` error and plans 0 subjects:

   ```bash
   mkdir -p <OUT>/derivatives
   ```

3. Measure the plan, wall time and peak resident set size, once per tree and on CoRR:

   ```bash
   /usr/bin/time -v champollion-pipeline <INPUT> <OUT> --plan --auto 2> time_<N>.log
   ```

   Take `Elapsed (wall clock) time` and `Maximum resident set size (kbytes)` from the log. Record the host and the
   commit of the measured checkout.

4. To see where the time goes, profile the same command with cProfile and read the dump with `pstats`:

   ```bash
   python -m cProfile -o plan_<N>.prof "$(command -v champollion-pipeline)" <INPUT> <OUT> --plan --auto
   python -c "import pstats; pstats.Stats('plan_<N>.prof').sort_stats('cumulative').print_stats(20)"
   ```

5. Fill one row per run. Never edit a number after the fact; rerun and add a row.

## Results

All runs: host rosette, commit `23bf6d0`, command `champollion-pipeline <INPUT> <OUT> --plan --auto` timed with
`/usr/bin/time -v`.

| Input | N | host | commit | wall s | peak RSS MB |
|-------|---|------|--------|--------|-------------|
| CoRR raw T1 (`/neurospin/psy/CoRR/rawdata`), 1 386 subjects | 2 929 scans | rosette | `23bf6d0` | 1195 | 568 |
| synthetic Morphologist | 1 000 | rosette | `23bf6d0` | 11.6 | 712 |
| synthetic Morphologist | 10 000 | rosette | `23bf6d0` | 92.8 | 711 |
| synthetic Morphologist | 40 000 | rosette | `23bf6d0` | 789 | 772 |

**The timings are noisy.** Rosette is a shared machine: its load average was between 26 and 50 during these runs.
Read the wall times as orders of magnitude, not as exact figures.

## Findings

- **Raw T1 input (CoRR): gzip decompression.** A cProfile run of the CoRR plan spent 501 of 505 s in the nifti check
  `_count_gzip_bytes`, which decompresses each whole `.nii.gz` file (about 0.17 s per file). See
  [NIfTI input check](#nifti-input-check) below for the benchmark of the alternatives and the follow-up Tasks.
- **Morphologist input: faster than linear (superlinear).** From 10 000 to 40 000 subjects, N grows 4 times and the
  wall time 8.5 times. Peak memory stays between 711 and 772 MB.

## NIfTI input check

The NIfTI input check is `check_nifti_input` in `src/champollion_pipeline/utils/nifti_check.py`. It reads the header
of each raw T1 input, then counts the bytes of the image data to detect a truncated file. For a `.nii.gz` file,
`_count_gzip_bytes` decompresses the whole file with gzip to count them.

### Profile

Command `champollion-pipeline <INPUT> <OUT> --plan --auto` on CoRR raw T1 (2 929 scans), on rosette:

- `/usr/bin/time -v`: 1195 s wall time in total, 568 MB peak RSS (the CoRR row of [Results](#results));
- cProfile: 501 of 505 s in `check_nifti_input`, inside `_count_gzip_bytes` (full gzip decompression of every
  input, about 0.17 s per file).

### Benchmark

Measured on rosette on 2026-12-09 with the benchmark script `bench_nifti_check.py` (below), on the 2 929 CoRR files.
The files sit on CephFS. The page cache was dropped before the reads with `posix_fadvise` `DONTNEED`. The load
average of rosette was between 23 and 50.

| Method | Processes | Result |
|--------|-----------|--------|
| full check | 1 (serial) | 187 ms per file |
| full check | 16 | 71.4 s |
| gzip-trailer fast path | 1 (serial) | 234 s |
| gzip-trailer fast path | 8 | 17.8 s |
| gzip-trailer fast path | 16 | 17.5 s |

- With both in parallel, the trailer fast path is 4.1 times faster than the full check from disk (page cache
  dropped), and about 20 times faster with a warm cache.
- From 8 to 16 processes the trailer time barely moves: the fast path is I/O-bound.
- Every method scales linearly with the number of files.
- The methods disagree on 0 files, and every file takes the fast path.

The load caveat of [Results](#results) applies: read these times as orders of magnitude.

### The gzip-trailer fast path

A gzip file ends with ISIZE, the uncompressed size modulo 2^32, in its last 4 bytes. The expected size is the one
the header declares (`vox_offset` plus the image data bytes). The fast path compares the two:

- it accepts a file when ISIZE equals ceil(expected size) and the expected size is below 2^32;
- in every other case it falls back to the full check.

**Limitation.** The fast path cannot see corruption in the middle of a file whose trailer is intact. The full check
stays the default for that reason.

### Follow-up Tasks

- `TASK-NTUI-BDRABCZUK-716A6391875C`: a parallel full check, with `--njobs` on stage 1 (in progress).
- `TASK-NTUI-BDRABCZUK-D4B212B06AC1`: an opt-in `--trailer-input-check` that uses the trailer fast path (blocked by
  `TASK-NTUI-BDRABCZUK-716A6391875C`).

### Benchmark script

`bench_nifti_check.py` produced the figures above. It is not in this repository. Its methods are `trailer`,
`trailer_pN`, `full` and `full_pN` (`pN`: N processes), and its options are `--sizes`, `--workers`, `--serial-max`,
`--cold` and `--out`.

## Hypotheses to watch

Read from the code, not yet shown by a profile. They are not work items: a fix is filed as its own Task only if a
profile confirms it.

- `BTree.range_query` (`file_indexer/btree.py`) walks all N entries on each call. An O(N) walk per lookup fits the
  faster-than-linear Morphologist times above. This is a hypothesis: not yet profiled.
- The graphs of a subject are walked more than once per run.
- One `os.stat` per file while the index is built.
