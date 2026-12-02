"""Order of the Morphologist QC file reasons in the input_qc.tsv reason cell (TASK-ARGDISC-BDRABCZUK-06695FC08E7A).

REQ-PRECHECK-BDRABCZUK-5CDB257FA235 (supersedes 1A141207E27C): missing_graph_L, missing_graph_R, the L skeleton reason,
the R skeleton reason, the --sk_qc_path file reason, morphologist_failed, invalid_morphologist_qc_file. User answer of
2026-12-02 14:40: the two Morphologist QC file reasons go last, after the --sk_qc_path reason.

The skeleton check runs for real (tests.stage2_skeletons overrides the conftest stub), on the synthetic tree and the
aims.read answers of the skeleton input QC tests; the crop subprocess is mocked. The <input>/qc/qc.tsv is synthetic.
"""

from pathlib import Path

import pytest

from tests.stage2_layout import QC_OPTION
from tests.stage2_skeletons import _stub_stage2_skeletons  # noqa: F401 - the fixture overrides the conftest stub here
from tests.test_run_cortical_tiles_input_qc_skeleton import (
    OTHER_SUBJECT,
    SUBJECT,
    _sk_qc_file,
    _skeleton,
    _Stage,
)

pytestmark = pytest.mark.unit  # noqa: V107

SCAN_FOLDER = "ses-1_run-0/graphs"  # the graph folder of each subject, so the scan read holds ses-1 and run-0
SCAN_BIDS = "ses-1_run-0"
QC_HEADER = ("participant_id", "bids", "morpho_qc")
SK_QC_REASON = "excluded_by_sk_qc"
FAILED = "morphologist_failed"
INVALID = "invalid_morphologist_qc_file"


def _write_qc_file(input_dir: Path, header: tuple[str, ...], subject_qc: str) -> None:
    """Write <input>/qc/qc.tsv: ``header``, then the row of SUBJECT (morpho_qc ``subject_qc``), OTHER_SUBJECT OK."""
    rows = [(SUBJECT, SCAN_BIDS, subject_qc), (OTHER_SUBJECT, SCAN_BIDS, "OK")]
    lines = [header, *(row[: len(header)] for row in rows)]
    path = input_dir / "qc" / "qc.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("\t".join(line) + "\n" for line in lines), encoding="utf-8")


@pytest.mark.parametrize(
    ("graphs", "skeletons", "empty", "header", "expected"),
    [
        pytest.param(
            "L",
            "",
            "",
            QC_HEADER,
            f"missing_graph_R;missing_skeleton_L;missing_skeleton_R;{SK_QC_REASON};{FAILED}",
            id="failed-after-sk-qc",
        ),
        pytest.param(
            "LR",
            "R",
            "R",
            QC_HEADER,
            f"missing_skeleton_L;unusable_skeleton_R;{SK_QC_REASON};{FAILED}",
            id="failed-after-skeletons",
        ),
        pytest.param(
            "",
            "",
            "",
            QC_HEADER[:2],
            f"missing_graph_L;missing_graph_R;missing_skeleton_L;missing_skeleton_R;{SK_QC_REASON};{INVALID}",
            id="invalid-after-each-check",
        ),
        pytest.param(
            "LR",
            "L",
            "L",
            QC_HEADER[:2],
            f"unusable_skeleton_L;missing_skeleton_R;{SK_QC_REASON};{INVALID}",
            id="invalid-after-skeletons",
        ),
    ],
)
def test_reason_order_with_morphologist_qc_reasons(  # noqa: PLR0913 - one argument per case column
    tmp_path: Path, graphs: str, skeletons: str, empty: str, header: tuple[str, ...], expected: str
) -> None:
    """REQ-PRECHECK-BDRABCZUK-5CDB257FA235: the Morphologist QC file reason comes last, after the --sk_qc_path reason.

    A Bad row of SUBJECT gives morphologist_failed; a qc/qc.tsv without the morpho_qc column gives
    invalid_morphologist_qc_file.
    """
    stage = _Stage(tmp_path)
    stage.add_subject(SUBJECT, graphs=graphs, skeletons=skeletons, graph_folder=SCAN_FOLDER)
    stage.add_subject(OTHER_SUBJECT, graph_folder=SCAN_FOLDER)
    stage.empty.update(_skeleton(side) for side in empty)
    _write_qc_file(stage.input_dir, header, "Bad")
    sk_qc = _sk_qc_file(stage.root, {SUBJECT: 0, OTHER_SUBJECT: 1})

    run = stage.run((QC_OPTION, str(sk_qc)), path_to_graph=SCAN_FOLDER)

    assert run.reason(SUBJECT) == expected
