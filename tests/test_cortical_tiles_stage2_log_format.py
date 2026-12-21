"""Stage-2 run-log format of a cortical_tiles entry point (TASK-CTLOG-BDRABCZUK-37FEBABCA6B5).

champollion_pipeline stage 2 runs the cortical_tiles entry points as subprocesses
(``ScriptBuilder.execute_command``) under ``RunLogCapture``. With the cortical_tiles logging bridge
(cortical_tiles:TASK-CTLOG-BDRABCZUK-156C89DCB86F), the entry point writes champollion_utils lines,
``HH:MM:SS LEVEL module::qualname | msg``, INFO on stdout and WARNING and above on stderr, and
the run log copies them verbatim.

The scenario runs in fresh interpreters so the capture never touches the pytest process. The child
runs ``main()`` of ``remove_ventricle`` with the PyAIMS import stubbed, a stub ``parse_args`` and a
stub work function that logs one INFO and one WARNING message, so no data is read.
"""

import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("champollion_utils.run_log")

CT_ROOT = Path(__file__).resolve().parents[1] / "external" / "cortical_tiles"
INFO_MSG = "stage2-info-marker"
WARN_MSG = "stage2-warning-marker"
LINE = r"^\d{{2}}:\d{{2}}:\d{{2}} {level} +\S+::\S+ \| {message}$"

CHILD = textwrap.dedent(
    """
    import sys
    from collections import defaultdict
    from unittest import mock

    sys.path.insert(0, {ct_root!r})
    for name in ("soma", "soma.aims"):
        sys.modules[name] = mock.MagicMock()

    from cortical_tiles.brainvisa import remove_ventricle
    from cortical_tiles.config.logs import set_root_logger_level

    def parse_args(args):
        set_root_logger_level(args.count("-v") + 1)
        return defaultdict(lambda: None)

    def work(*_args, **_kwargs):
        remove_ventricle.log.info({info!r})
        remove_ventricle.log.warning({warn!r})

    remove_ventricle.parse_args = parse_args
    remove_ventricle.remove_ventricle = work
    remove_ventricle.main(["-v"])
    """
).format(ct_root=str(CT_ROOT), info=INFO_MSG, warn=WARN_MSG)

OUTER = textwrap.dedent(
    """
    import subprocess
    import sys

    from champollion_utils.run_log import RunLogCapture

    with RunLogCapture(sys.argv[1]):
        code = subprocess.run([sys.executable, sys.argv[2]], check=False).returncode
    sys.exit(code)
    """
)


@pytest.fixture(scope="module")
def stage2_run(tmp_path_factory):
    work_dir = tmp_path_factory.mktemp("stage2")
    log_path = work_dir / "stage2.log"
    child_path = work_dir / "child.py"
    child_path.write_text(CHILD, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", OUTER, str(log_path), str(child_path)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result, log_path.read_text(encoding="utf-8")


def _lines_with(text, message):
    return [line for line in text.splitlines() if message in line]


def test_info_line_in_run_log_uses_champollion_utils_format(stage2_run):
    _, log_text = stage2_run
    lines = _lines_with(log_text, INFO_MSG)
    assert len(lines) == 1
    assert re.match(LINE.format(level="INFO", message=INFO_MSG), lines[0]), lines[0]


def test_warning_line_in_run_log_uses_champollion_utils_format(stage2_run):
    _, log_text = stage2_run
    lines = _lines_with(log_text, WARN_MSG)
    assert len(lines) == 1
    assert re.match(LINE.format(level="WARNING", message=WARN_MSG), lines[0]), lines[0]


def test_info_goes_to_stdout_and_warning_to_stderr(stage2_run):
    result, _ = stage2_run
    assert INFO_MSG in result.stdout
    assert WARN_MSG not in result.stdout
    assert WARN_MSG in result.stderr
    assert INFO_MSG not in result.stderr
