"""I retain finite CI shadow deadlines and their results."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import yaml

from scripts import emitter_deadline_receipt


ROOT = Path(__file__).resolve().parents[1]


class CiShadowTimeout(unittest.TestCase):
    def test_workflow_sets_global_finite_shadow_deadline(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
        deadline = str(workflow["env"]["NANO_SHADOW_TIMEOUT_SECONDS"])
        self.assertRegex(deadline, r"^[0-9]+$")
        self.assertGreaterEqual(int(deadline), 1)
        self.assertLessEqual(int(deadline), 300)

        jobs = workflow["jobs"]
        stage2_job = "sanitizers-stage2" if "sanitizers-stage2" in jobs else "sanitizers"
        for job_name, target in (
            ("build-and-test", "stage1"),
            ("sanitizers-stage1", "sanitize"),
            (stage2_job, "bootstrap3"),
        ):
            with self.subTest(job=job_name):
                commands = "\n".join(step.get("run", "") for step in jobs[job_name]["steps"])
                self.assertRegex(commands, rf"(?m)^\s*make {target}(?:\s|$)")


@unittest.skipUnless(os.name == "posix", "I qualify the receipt on Linux and macOS.")
class EmitterReceiptTimeout(unittest.TestCase):
    def test_descendant_output_descriptor_does_not_extend_successful_command(self):
        child = "import time; time.sleep(4)"
        parent = (
            "import subprocess, sys; "
            f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
            "print('[phase] finished', flush=True)"
        )
        with tempfile.TemporaryDirectory() as directory:
            receipt = emitter_deadline_receipt.run(
                [sys.executable, "-c", parent], os.environ, 2,
                Path(directory) / "trace.log", observe_phases=True,
            )
        self.assertEqual(receipt["returncode"], 0)
        self.assertFalse(receipt["timed_out"])
        self.assertEqual([phase["message"] for phase in receipt["phases"]], ["[phase] finished"])

    def test_denied_group_signal_retains_timeout(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            emitter_deadline_receipt.os, "killpg", side_effect=PermissionError("denied"),
        ):
            receipt = emitter_deadline_receipt.run(
                [sys.executable, "-c", "import time; time.sleep(4)"], os.environ, 0.2,
                Path(directory) / "trace.log", observe_phases=True,
            )
        self.assertLess(receipt["returncode"], 0)
        self.assertTrue(receipt["timed_out"])
        self.assertEqual(receipt["process_group_cleanup_error"], "denied")


if __name__ == "__main__":
    unittest.main()
