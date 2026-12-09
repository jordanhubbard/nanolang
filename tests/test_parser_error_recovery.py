"""I reject malformed declarations without signals or published artifacts."""
import os
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ParserErrorRecovery(unittest.TestCase):
    def test_malformed_prefix_arguments(self):
        compiler = os.environ.get("NANOLANG_COMPILER", str(ROOT / "bin/nanoc_c"))
        for expression in ("(+ 1 int)", "(f 1 int)", "(+ (+ 1 2) int)", "(not int)", "(+ 1 2"):
            with self.subTest(expression=expression), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                source = path / "invalid.nano"
                source.write_text("fn main() -> int { return " + expression + " }\n")
                result = subprocess.run([compiler, str(source), "-o", str(path / "program")],
                                        cwd=ROOT, capture_output=True, text=True, timeout=5)
                self.assertGreater(result.returncode, 0, result.stderr)
                self.assertFalse((path / "program").exists())

    def test_reserved_local_names(self):
        compiler = os.environ.get("NANOLANG_COMPILER", str(ROOT / "bin/nanoc_c"))
        for name in ("byte", "int", "return", "if"):
            for expression in ("0", "(char_at line 0)"):
                with self.subTest(name=name, expression=expression), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)
                    source = path / "invalid.nano"
                    source.write_text('fn probe(line: string) -> int {\n'
                                      f'let {name}: int = {expression}\n'
                                      f'if (== {name} 34) {{ return 1 }}\n'
                                      'return 0\n}\nfn main() -> int { return 0 }\n')
                    result = subprocess.run([compiler, str(source), "-o", str(path / "program")],
                                            cwd=ROOT, capture_output=True, text=True, timeout=15)
                    self.assertGreater(result.returncode, 0, result.stderr)
                    self.assertFalse((path / "program").exists())
                    self.assertIn("Error", result.stderr)


    def test_anonymous_records_need_type_context_before_emission(self):
        compiler = os.environ.get("NANOLANG_COMPILER", str(ROOT / "bin/nanoc_c"))
        for expression in ("{ ..cur, position: 1 }", "{ position: 1 }"):
            for json_errors in (False, True):
                for prior_output in (False, True):
                    with self.subTest(expression=expression, json=json_errors, prior=prior_output), tempfile.TemporaryDirectory() as directory:
                        path = Path(directory)
                        source = path / "invalid.nano"
                        source.write_text("struct Cursor { position: int }\n"
                                          "fn step(p: Cursor) -> Cursor {\n"
                                          "let mut cur: Cursor = p\n"
                                          "set cur " + expression + "\nreturn cur\n}\n"
                                          "shadow step { assert (== (step Cursor { position: 0 }).position 1) }\n"
                                          "fn main() -> int { return 0 }\n"
                                          "shadow main { assert (== (main) 0) }\n")
                        output = path / "program"
                        if prior_output:
                            output.write_bytes(b"prior-output\n")
                        command = [compiler, str(source), "-o", str(output)]
                        if json_errors:
                            command.append("--json-errors")
                        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=15)
                        self.assertEqual(result.returncode, 1, result.stderr)
                        if prior_output:
                            self.assertEqual(output.read_bytes(), b"prior-output\n")
                        else:
                            self.assertFalse(output.exists())
                        if json_errors:
                            diagnostic = json.loads(result.stdout)
                            errors = [d for d in diagnostic["diagnostics"] if d["severity"] == "error"]
                            self.assertTrue(any(d["code"] == "E001" and "type context" in d["message"]
                                                and d["location"]["line"] == 4 for d in errors), diagnostic)
                        else:
                            self.assertIn("type context", result.stderr)

    def test_typed_record_spreads_keep_their_values(self):
        compiler = os.environ.get("NANOLANG_COMPILER", str(ROOT / "bin/nanoc_c"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source = path / "valid.nano"
            source.write_text("struct Cursor { position: int, label: string }\n"
                              "fn step(p: Cursor) -> Cursor {\n"
                              "let next: Cursor = { ..p, position: (+ p.position 1) }\n"
                              "return { ..next, label: \"next\" }\n}\n"
                              "shadow step {\n"
                              "let p: Cursor = Cursor { position: 3, label: \"original\" }\n"
                              "let next: Cursor = (step p)\n"
                              "assert (== next.position 4) assert (== next.label \"next\")\n"
                              "assert (== p.position 3) assert (== p.label \"original\")\n}\n"
                              "fn main() -> int { return 0 }\n"
                              "shadow main { assert (== (main) 0) }\n")
            output = path / "program"
            result = subprocess.run([compiler, str(source), "-o", str(output)], cwd=ROOT,
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            executed = subprocess.run([str(output)], capture_output=True, text=True, timeout=5)
            self.assertEqual(executed.returncode, 0, executed.stderr)


if __name__ == "__main__":
    unittest.main()
