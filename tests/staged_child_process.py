"""Shared control of a champollion-pipeline child process whose test stages block until the test releases them.

A test stage writes ``entered_<stage>`` into the signals folder when it starts and waits for ``release_<stage>``.
"""

import subprocess
import time

import pytest

# Seconds a test waits for the child to reach a stage or to end.
WAIT_SECONDS = 120


class StagedChildProcess:
    """Mixin: needs ``self.process`` (a subprocess.Popen or None), ``self.signals`` (a Path), ``self.stages`` (stage
    names) and ``self.child_output()`` (the text shown when the child ends early)."""

    def wait_entered(self, stage: str) -> None:
        """Wait until the test stage named stage has started executing in the child."""
        marker = self.signals / f"entered_{stage}"
        deadline = time.monotonic() + WAIT_SECONDS
        while not marker.exists():
            if self.process.poll() is not None:
                pytest.fail(
                    f"champollion-pipeline exited {self.process.returncode} before {stage}: {self.child_output()}"
                )
            if time.monotonic() > deadline:
                pytest.fail(f"stage {stage} did not start within {WAIT_SECONDS} s")
            time.sleep(0.02)

    def release(self, stage: str) -> None:
        (self.signals / f"release_{stage}").touch()

    def finish(self) -> int:
        """Release every stage, wait for the child to exit and return its exit status."""
        for stage in self.stages:
            self.release(stage)
        try:
            return self.process.wait(timeout=WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            self.process.kill()
            pytest.fail(f"champollion-pipeline did not exit within {WAIT_SECONDS} s")

    def stop(self) -> None:
        """Release every stage and end the child if it still runs."""
        if self.process is not None and self.process.poll() is None:
            for stage in self.stages:
                self.release(stage)
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
