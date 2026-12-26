import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest


RUNNER = Path(__file__).resolve().parents[1] / "literate/retained/tools/run-cases.py"
SPEC = importlib.util.spec_from_file_location("retained_runner", RUNNER)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class RetainedRunnerTests(unittest.TestCase):
    def test_retains_nested_alarm_case_deadline_and_assertion_failure(self):
        cases = [
            "test-nested", "test-shell-alarm", "test-failure", "test-exit-142",
            "test-passed", "test-outer", "test-after-timeout",
        ]
        with tempfile.TemporaryDirectory() as temp, contextlib.chdir(temp):
            Path("bin").mkdir()
            Path("bin/nanoc_c").touch()
            Path("bin/nanoc_stage2").touch()
            Path(".bootstrap3.built").touch()
            Path("bin/nanoc").symlink_to("nanoc_stage2")
            Path("Makefile").write_text(
                "SHELL := /usr/bin/env bash\n"
                "CMD_TIMEOUT ?= 600\n"
                "test-nested:\n"
                "\t@$(MAKE) -k test-alarm test-padding\n"
                "test-alarm:\n"
                "\t@perl -e 'alarm 1; exec @ARGV' sleep 15\n"
                "test-padding:\n"
                "\t@python3 -c 'print(\"x\" * 8192)'\n"
                "test-shell-alarm:\n"
                "\t@perl -e 'alarm 1; exec @ARGV' sleep 15 || exit $$?\n"
                "test-outer:\n"
                "\t@exec sleep 15\n"
                "test-failure:\n"
                "\t@echo Alarm clock; exit 7\n"
                "test-exit-142:\n"
                "\t@exit 142\n"
                "test-passed:\n"
                "\t@test \"$(NANOLANG_COMPILER)\" = \"$(CURDIR)/bin/nanoc_c\"\n"
                "\t@test \"$(CMD_TIMEOUT)\" = 600\n"
                "\t@test \"$$(readlink bin/nanoc)\" = nanoc_c\n"
                "test-after-timeout:\n"
                "\t@touch unexpected\n"
            )
            policy = Path("policy.json")
            policy.write_text(json.dumps({"cases": [{"id": case, "action": "tests"} for case in cases]}))
            report = Path("report.json")
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                status = runner.run_cases(policy, report, "tests", timeout=3)

            self.assertEqual(status, 1)
            self.assertEqual(os.readlink("bin/nanoc"), "nanoc_stage2")
            self.assertEqual(json.loads(report.read_text())["cases"], [
                {"id": case, "outcome": "failed" if case != "test-passed" else "passed", "reason": None}
                for case in cases[:-1]
            ])
            diagnostics = json.loads(output.getvalue())["cases"]
            self.assertEqual([item["status"] for item in diagnostics],
                             ["recipe_alarm", "recipe_alarm", "make_failed", "make_failed",
                              "passed", "case_deadline"])
            self.assertEqual([item["make_exit"] for item in diagnostics],
                             [2, 2, 2, 2, 0, -signal.SIGKILL])
            self.assertIn("Alarm clock", diagnostics[0]["alarm_diagnostic"])
            self.assertRegex(diagnostics[1]["alarm_diagnostic"], r"line \d+:\s+\d+ Alarm clock")
            self.assertEqual(diagnostics[-1]["deadline_seconds"], 3)
            self.assertFalse(Path("unexpected").exists())
            self.assertTrue(all(len(item["host_load_at_start"]) == 3 for item in diagnostics))
            self.assertTrue(all(Path(item["log"]).is_file() for item in diagnostics))


if __name__ == "__main__":
    unittest.main()
