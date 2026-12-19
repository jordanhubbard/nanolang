"""#1228: live REPL bindings keep their checked nominal annotations.

The checker registers each top-level `let` as a placeholder carrying the
checked struct name; evaluation then defines the real binding without it.
I drive the actual bin/nanolang-repl and compare its printed output, so a
lost annotation shows up as a wrong answer, not just a nonzero status.
Bare top-level expressions are not checked, so every field access I assert
also goes through a checked `let` initializer or function body.
"""

import os
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPL = os.environ.get("NANO_REPL", os.path.join(ROOT, "bin", "nanolang-repl"))


def run_repl(*lines):
    proc = subprocess.run(
        [REPL], input="\n".join(lines + (":quit",)) + "\n",
        capture_output=True, text=True, timeout=30, cwd=ROOT)
    return proc.returncode, proc.stdout, proc.stderr


def results(stdout):
    """The `=> value` lines the REPL printed, in order."""
    out = []
    for chunk in stdout.split("nano> "):
        for line in chunk.splitlines():
            if line.startswith("=> "):
                out.append(line[3:])
    return out


def bound_names(stdout):
    names, active = [], False
    for line in stdout.replace("nano> ", "\n").splitlines():
        if line.startswith("Bound variables:"):
            active, names = True, []
        elif active and line.startswith("  "):
            names.append(line.strip())
        else:
            active = False
    return names


@unittest.skipUnless(os.access(REPL, os.X_OK), "bin/nanolang-repl not built")
class ReplNominalBindingTests(unittest.TestCase):
    def assert_clean(self, rc, err):
        self.assertEqual(rc, 0, err)
        self.assertNotIn("Cannot determine struct type", err)
        self.assertNotIn("rejected by the type checker", err)

    def test_direct_record_field_access_on_next_input(self):
        rc, out, err = run_repl(
            "struct Point { value: int }",
            "let point: Point = Point { value: 7 }",
            "let v: int = point.value",
            "fn bump() -> int { return (+ point.value 1) }",
            "v",
            "(bump)")
        self.assert_clean(rc, err)
        self.assertEqual(results(out), ["7", "8"])

    def test_loaded_record_field_access(self):
        with tempfile.NamedTemporaryFile("w", suffix=".nano", delete=False) as f:
            f.write("struct Loaded { value: int }\n"
                    "let loaded: Loaded = Loaded { value: 9 }\n")
            path = f.name
        try:
            rc, out, err = run_repl(f":load {path}",
                                    "let lv: int = loaded.value", "lv")
        finally:
            os.unlink(path)
        self.assert_clean(rc, err)
        self.assertEqual(results(out), ["9"])

    def test_nested_record_and_record_parameter(self):
        rc, out, err = run_repl(
            "struct Point { value: int }",
            "struct Box { p: Point }",
            "let b: Box = Box { p: Point { value: 5 } }",
            "let inner: int = b.p.value",
            "inner",
            "fn get(p: Point) -> int { return p.value }",
            "let viaparam: int = (get b.p)",
            "viaparam")
        self.assert_clean(rc, err)
        self.assertEqual(results(out), ["5", "5"])

    def test_callable_and_container_annotations_survive(self):
        rc, out, err = run_repl(
            "struct Point { value: int }",
            "fn inc(x: int) -> int { return (+ x 1) }",
            "let f: fn(int) -> int = inc",
            "let ps: array<Point> = [Point { value: 3 }]",
            "let xs: array<int> = [1, 2, 3]",
            "let r: int = (f 4)",
            "let first: Point = (at ps 0)",
            "let fv: int = first.value",
            "let n: int = (array_length xs)",
            "r", "fv", "n")
        self.assert_clean(rc, err)
        self.assertEqual(results(out), ["5", "3", "3"])

    def test_checker_placeholders_do_not_stay_live(self):
        rc, out, err = run_repl(
            "struct Point { value: int }",
            "let point: Point = Point { value: 7 }",
            ":env")
        self.assert_clean(rc, err)
        self.assertEqual(bound_names(out), ["point"])

    def test_rebinding_does_not_inherit_stale_nominal_name(self):
        rc, out, err = run_repl(
            "struct Point { value: int }",
            "let point: Point = Point { value: 7 }",
            "let point: int = 3",
            "let p1: int = (+ point 1)",
            "p1")
        self.assert_clean(rc, err)
        self.assertEqual(results(out), ["4"])

    def test_rejected_input_is_not_evaluated(self):
        rc, out, err = run_repl('let bad: int = "x"', ":env")
        self.assertEqual(rc, 0, err)
        self.assertIn("rejected by the type checker", err)
        self.assertEqual(bound_names(out), [])

    def test_reload_adds_callable_function(self):
        with tempfile.NamedTemporaryFile("w", suffix=".nano", delete=False) as f:
            f.write("fn square(x: int) -> int {\n    return (* x x)\n}\n")
            path = f.name
        try:
            rc, out, err = run_repl(f":reload {path}", "(square 7)")
        finally:
            os.unlink(path)
        self.assertEqual(rc, 0, err)
        self.assertNotIn("Undefined function", err)
        self.assertEqual(results(out), ["49"])


if __name__ == "__main__":
    unittest.main()
