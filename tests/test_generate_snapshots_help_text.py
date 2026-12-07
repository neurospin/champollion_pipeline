"""Help texts of generate_snapshots --subject and --acquisition (Task TASK-SCANKEY-BDRABCZUK-E422B2A01470).

Since TASK-SCANKEY-BDRABCZUK-40BC5DDF38FD both options narrow the scans stage 2 keeps, and the stage renders the first
scan, in natural order of the scan keys, whose input_qc.tsv row has qc 1 (REQ-SCANKEY-BDRABCZUK-842811613C9C).
"""

import re

from champollion_pipeline.generate_snapshots import GenerateSnapshots


def _help(option):
    """Help string of one option of the GenerateSnapshots parser, whitespace collapsed."""
    action = next(a for a in GenerateSnapshots().parser._actions if option in a.option_strings)
    return re.sub(r"\s+", " ", action.help)


def test_subject_help_says_it_narrows_the_scans():
    text = _help("--subject")
    assert "narrow" in text
    assert "first subject found" not in text


def test_acquisition_help_says_it_narrows_and_is_not_required():
    text = _help("--acquisition")
    assert "narrow" in text
    assert "first scan" in text
    assert "Required" not in text
    assert "multiple segmentations" not in text
