"""README.md and docs/usage.md name the default logs folder of a champollion-pipeline run, never ./.log.

User decisions 2026-12-17 (TASK-LOGDEFAULT-BDRABCZUK-74919FDD8DF4): a bare --log writes the run log of the
champollion-pipeline run to <datasets_root>/derivatives/.log/champollion_pipeline_<YYYYmmdd-HHMMSS>.log; with an empty
log_dir, pipeline.log, the replay file, the scan choices file and the streaming logs go to
<datasets_root>/derivatives/.log, else to <outputs_path>/.log; nothing goes to the current working directory by default.

Tests:
    test_readme_log_dir_row_default: README Run section option table, --log-dir row default.
    test_readme_log_row_bare_log_folder: README Run section option table, --log row, bare --log folder.
    test_usage_log_dir_row_default: docs/usage.md Options section option table, --log-dir row default.
    test_usage_log_row_bare_log_run_log: docs/usage.md Options section option table, --log row, bare --log run log.
    test_usage_replay_config_section_logs_folder: docs/usage.md Replay config section, the logs folder.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
USAGE_MD = ROOT / "docs" / "usage.md"

ROOT_LOGS = "<datasets_root>/derivatives/.log"
OUTPUTS_LOGS = "<outputs_path>/.log"
RUN_LOG = f"{ROOT_LOGS}/champollion_pipeline_<YYYYmmdd-HHMMSS>.log"
DEFAULT_RULE = re.compile(rf"{re.escape(ROOT_LOGS)}/?,? else {re.escape(OUTPUTS_LOGS)}")
CWD_LOG = re.compile(r"\./\.log(?![\w.])")


def _section(path: Path, heading: str) -> str:
    """Text under the ``heading`` line of a markdown file, up to the next heading, fenced code blocks skipped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    assert heading in lines, f"{path.name} has no {heading!r} heading"
    body: list[str] = []
    fenced = False
    for line in lines[lines.index(heading) + 1 :]:
        if line.startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        if line.startswith("#"):
            break
        body.append(line)
    return "\n".join(body)


def _row(section: str, option: str, where: str) -> list[str]:
    """Cells of the option table row whose first cell is ``option`` (backticks removed)."""
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip().replace("`", "") for cell in line.strip().strip("|").split("|")]
        if cells and cells[0] == option:
            return cells
    raise AssertionError(f"{where} has no {option} row")


def _default_cell(section: str, option: str, where: str) -> str:
    return _row(section, option, where)[2]


def _assert_log_dir_default(path: Path, heading: str, where: str) -> None:
    """The --log-dir row default of the option table under ``heading`` gives the default rule, never ./.log."""
    cell = _default_cell(_section(path, heading), "--log-dir", where)
    assert DEFAULT_RULE.search(cell), (
        f"{where}: --log-dir default {cell!r} does not give {ROOT_LOGS}, else {OUTPUTS_LOGS}"
    )
    assert not CWD_LOG.search(cell), f"{where}: --log-dir default still gives ./.log: {cell!r}"


def test_readme_log_dir_row_default():
    _assert_log_dir_default(README, "### Run", "README.md Run section option table")


def test_readme_log_row_bare_log_folder():
    where = "README.md Run section option table"
    text = " ".join(_row(_section(README, "### Run"), "--log", where))
    assert re.search(rf"bare --log\b.*{re.escape(ROOT_LOGS)}", text), (
        f"{where}: the --log row does not give {ROOT_LOGS} for the run log of a bare --log: {text!r}"
    )
    assert not CWD_LOG.search(text), f"{where}: the --log row still gives ./.log: {text!r}"


def test_usage_log_dir_row_default():
    _assert_log_dir_default(USAGE_MD, "### Options", "docs/usage.md Options section option table")


def test_usage_log_row_bare_log_run_log():
    where = "docs/usage.md Options section option table"
    text = " ".join(_row(_section(USAGE_MD, "### Options"), "--log", where))
    assert re.search(rf"bare\b.*{re.escape(RUN_LOG)}", text), (
        f"{where}: the --log row does not give {RUN_LOG} as the run log of a bare --log: {text!r}"
    )
    assert not CWD_LOG.search(text), f"{where}: the --log row still gives ./.log: {text!r}"


def test_usage_replay_config_section_logs_folder():
    where = "docs/usage.md Replay config section"
    section = _section(USAGE_MD, "## Replay config").replace("`", "")
    flat = " ".join(section.split())
    assert re.search(rf"log_dir(?: when set)?, else {DEFAULT_RULE.pattern}", flat), (
        f"{where} does not give log_dir, else {ROOT_LOGS}, else {OUTPUTS_LOGS} as the logs folder"
    )
    assert not CWD_LOG.search(flat), f"{where} still gives ./.log as the logs folder"
    assert "current directory" not in flat, f"{where} still names the current directory as the logs folder"
