"""I check record selection before my C seed runs shadows or publishes native code."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/cseed_conditional_projection.nano"


class CseedConditionalProjection(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.executable = self.directory / "program"
        self.report = self.directory / "shadows.json"
        self.diagnostics = self.directory / "diagnostics.json"

    def compile(self, source):
        return subprocess.run(
            [str(ROOT / "bin/nanoc_c"), "--json-errors", "--llm-diags-json",
             str(self.diagnostics), "--llm-shadow-json", str(self.report),
             str(source), "-o", str(self.executable)],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )

    def test_shared_record(self):
        result = self.compile(FIXTURE)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("Error at line", result.stderr)
        diagnostics = json.loads(result.stdout)["diagnostics"]
        self.assertEqual(diagnostics, [])
        report = json.loads(self.diagnostics.read_text())
        self.assertTrue(report["success"], report)
        self.assertEqual(report["diagnostics"], [])
        shadows = json.loads(self.report.read_text())
        self.assertTrue(shadows["success"], shadows)
        self.assertTrue(shadows["completed"], shadows)
        self.assertEqual(shadows["test_count"], 4)
        run = subprocess.run([str(self.executable)], capture_output=True, text=True, timeout=10)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def check_rejection(self, body, code, message):
        source = self.directory / "invalid.nano"
        source.write_text(
            "struct Item { value: int }\n"
            "struct Other { value: int }\n"
            "let item: Item = Item { value: 7 }\n"
            "let other: Other = Other { value: 7 }\n" + body
        )
        for destination_exists in (False, True):
            with self.subTest(destination_exists=destination_exists):
                if destination_exists:
                    self.executable.write_bytes(b"prior artifact")
                result = self.compile(source)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                diagnostics = json.loads(result.stdout)["diagnostics"]
                self.assertTrue(
                    any(d["severity"] == "error" and d["code"] == code
                        and message in d["message"] for d in diagnostics),
                    diagnostics,
                )
                report = json.loads(self.diagnostics.read_text())
                self.assertEqual(report["exit_code"], result.returncode, report)
                self.assertTrue(
                    any(d["severity_name"] == "error" and d["phase_name"] == "typecheck"
                        for d in report["diagnostics"]),
                    report,
                )
                self.assertFalse(self.report.exists())
                if destination_exists:
                    self.assertEqual(self.executable.read_bytes(), b"prior artifact")
                else:
                    self.assertFalse(self.executable.exists())

    def test_later_conditional_arm_has_distinct_nominal_type(self):
        self.check_rejection(
            "fn main() -> int { return 0 }\n"
            "shadow main { assert (== (cond (false item) (true other) (else item)).value 7) }\n",
            "E001", "common nominal record type",
        )

    def test_if_receiver_cannot_hide_a_nested_conditional_conflict(self):
        self.check_rejection(
            "fn main() -> int { return 0 }\n"
            "shadow main {\n"
            "    assert (== (if true { (cond (false other) (else item)) } else { item }).value 7)\n"
            "}\n",
            "E001", "common nominal record type",
        )

    def test_missing_field(self):
        self.check_rejection(
            "fn main() -> int { return (cond (true item) (else item)).missing }\n"
            "shadow main { assert (== (main) 7) }\n",
            "E004", "has no field 'missing'",
        )

    def test_match_receiver_cannot_hide_a_nested_conditional_conflict(self):
        self.check_rejection(
            "fn main() -> int { return 0 }\n"
            "shadow main {\n"
            "    assert (== (match 0 {\n"
            "        0 => { item }\n"
            "        _ => { (cond (false other) (else item)) }\n"
            "    }).value 7)\n"
            "}\n",
            "E001", "I require the same nominal record type in every continuing match arm.",
        )

    def check_guard_rejection(self, guard, code, message):
        self.check_rejection(
            "enum Flag { Present }\n"
            "fn main() -> int { return 0 }\n"
            "shadow main {\n"
            f"    assert (== (cond (true item) ({guard} item) (else item)).value 7)\n"
            "}\n",
            code, message,
        )

    def test_unknown_enum_variant_in_unreached_guard(self):
        self.check_guard_rejection("(== Flag.Missing 0)", "E005", "has no variant 'Missing'")

    def test_invalid_result_operand_in_unreached_guard(self):
        self.check_guard_rejection("(== (result_unwrap 0) 0)", "E001", "a Result<T, E> union value")


if __name__ == "__main__":
    unittest.main()
