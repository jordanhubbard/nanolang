"""#1227: a rejected REPL admission publishes nothing.

Imports and the checker register declarations, aliases, generic instances and
module metadata before they decide whether an input is acceptable. I drive the
actual bin/nanolang-repl and compare its printed output: a declaration that
survives a rejection shows up as a later input that wrongly succeeds, and a
lost prior binding shows up as a wrong or missing answer.
"""

import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPL = os.environ.get("NANO_REPL", os.path.join(ROOT, "bin", "nanolang-repl"))
REJECTED = "rejected by the type checker"
BROKEN = "fn broken() -> int { return missing_value }"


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


def rejections(stderr):
    return stderr.count("error: input rejected")


@unittest.skipUnless(os.access(REPL, os.X_OK), "bin/nanolang-repl not built")
class ReplAdmissionRollbackTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="repl1227-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def module(self):
        return self.write("mathx.nano",
                          "pub fn triple(x: int) -> int {\n    return (* x 3)\n}\n"
                          "shadow triple { assert (== (triple 2) 6) }\n")

    # The original production observation: struct Phantom plus a broken
    # function is rejected, yet accept(Phantom) used to check and return 7.
    def test_rejected_struct_is_withdrawn(self):
        rc, out, err = run_repl(
            "struct Phantom { v: int } " + BROKEN,
            "fn accept(p: Phantom) -> int { return p.v }",
            "let r: int = (accept Phantom { v: 7 })",
            "r")
        self.assertEqual(rc, 0, err)
        self.assertEqual(rejections(err), 3, err)
        self.assertIn("Undefined struct 'Phantom'", err)
        self.assertEqual(results(out), [])

    def test_withdrawn_type_name_can_be_redeclared(self):
        rc, out, err = run_repl(
            "struct Phantom { v: int } enum Mode { A, B } " + BROKEN,
            "struct Phantom { w: string, v: int }",
            "enum Mode { C }",
            "fn width(p: Phantom) -> int { return (+ p.v (str_length p.w)) }",
            "let r: int = (width Phantom { w: \"ab\", v: 5 })",
            "r")
        self.assertEqual(rc, 0, err)
        self.assertEqual(rejections(err), 1, err)
        self.assertEqual(results(out), ["7"])

    def test_rejected_helper_and_shadow_are_withdrawn(self):
        rc, out, err = run_repl(
            "fn helper(x: int) -> int { return (+ x 1) } "
            "shadow helper { assert (== (helper 1) 2) } " + BROKEN,
            "let h: int = (helper 1)")
        self.assertEqual(rc, 0, err)
        self.assertEqual(rejections(err), 2, err)
        self.assertIn("helper", err)
        self.assertEqual(results(out), [])

    def test_rejected_generic_instance_is_withdrawn(self):
        rc, out, err = run_repl(
            "struct Cell { v: int } "
            "fn cells() -> List<Cell> { return (List_Cell_new) } " + BROKEN,
            "let c: Cell = Cell { v: 1 }")
        self.assertEqual(rc, 0, err)
        self.assertEqual(rejections(err), 2, err)
        self.assertIn("Undefined struct 'Cell'", err)

    def test_prior_function_variable_and_value_identity_survive(self):
        rc, out, err = run_repl(
            "struct Point { value: int }",
            "fn f() -> int { return 1 }",
            "let point: Point = Point { value: 7 }",
            "let n: int = 41",
            "fn f() -> int { return 2 } let n: string = \"x\" " + BROKEN,
            "let pv: int = point.value",
            "let fv: int = (f)",
            "let nv: int = (+ n 1)",
            "pv", "fv", "nv")
        self.assertEqual(rc, 0, err)
        self.assertEqual(rejections(err), 1, err)
        self.assertNotIn("Cannot determine struct type", err)
        self.assertEqual(results(out), ["7", "1", "42"])

    def test_rejected_import_alias_is_withdrawn_and_reimport_works(self):
        mod = self.module()
        rc, out, err = run_repl(
            f'import "{mod}" as M ' + BROKEN,
            "let a: int = (M.triple 2)",
            f'import "{mod}" as M',
            "let b: int = (M.triple 3)",
            "b")
        self.assertEqual(rc, 0, err)
        self.assertEqual(rejections(err), 2, err)
        self.assertIn("M.triple", err)
        self.assertNotIn("Circular import", err)
        self.assertEqual(results(out), ["9"])

    def test_failed_import_withdraws_sibling_declarations(self):
        rc, out, err = run_repl(
            f'import "{self.dir}/missing.nano" as N struct Lost {{ v: int }}',
            "fn useit(l: Lost) -> int { return l.v }")
        self.assertEqual(rc, 0, err)
        self.assertIn("an import failed; nothing published", err)
        self.assertIn("Undefined struct 'Lost'", err)

    def test_successful_dependency_survives_later_rejection(self):
        mod = self.module()
        rc, out, err = run_repl(
            f'import "{mod}" as M',
            f'import "{mod}" as M2 struct Gone {{ v: int }} ' + BROKEN,
            "let a: int = (M.triple 4)",
            "let g: int = (M2.triple 1)",
            ":modules",
            "a")
        self.assertEqual(rc, 0, err)
        self.assertEqual(rejections(err), 2, err)
        self.assertIn("M2.triple", err)
        self.assertEqual(results(out), ["12"])
        self.assertEqual(out.count("  mathx"), 1, out)

    def test_rejected_load_is_withdrawn_and_prior_state_kept(self):
        path = self.write("bad.nano", "struct FromFile { v: int }\n" + BROKEN + "\n")
        rc, out, err = run_repl(
            "let keep: int = 5",
            f":load {path}",
            "fn usef(x: FromFile) -> int { return x.v }",
            "let k: int = (+ keep 1)",
            "k")
        self.assertEqual(rc, 0, err)
        self.assertEqual(rejections(err), 2, err)
        self.assertIn("Undefined struct 'FromFile'", err)
        self.assertNotIn("; loaded", out)
        self.assertEqual(results(out), ["6"])

    def test_rejected_reload_patches_nothing(self):
        path = self.write("lib.nano", "fn base() -> int {\n    return 1\n}\n")
        rc, out, err = run_repl(f":load {path}", "let b1: int = (base)", "b1")
        self.assertEqual((rc, results(out)), (0, ["1"]), err)
        # The replacement checks on its own, but its new function needs a
        # struct a function-only reload does not publish: nothing is patched.
        self.write("lib2.nano",
                   "struct Fresh { v: int }\n"
                   "fn base() -> int {\n    return 2\n}\n"
                   "fn mk() -> Fresh {\n    return Fresh { v: 3 }\n}\n")
        bad = self.write("lib3.nano", "fn base() -> int {\n    return missing_value\n}\n")
        rc, out, err = run_repl(
            f":load {path}",
            f":reload {os.path.join(self.dir, 'lib2.nano')}",
            f":reload {bad}",
            "let b: int = (base)",
            "let m: Fresh = (mk)",
            "b")
        self.assertEqual(rc, 0, err)
        self.assertIn("new functions failed type checking", err)
        self.assertIn("failed type checking — nothing reloaded", err)
        self.assertNotIn("hot-patched", out)
        self.assertIn("I cannot find a function named `mk`", err)
        self.assertEqual(results(out), ["1"])

    def test_reload_still_patches_and_adds(self):
        path = self.write("lib.nano", "fn base() -> int {\n    return 1\n}\n")
        new = self.write("lib2.nano",
                         "fn base() -> int {\n    return 2\n}\n"
                         "fn more() -> int {\n    return 5\n}\n")
        rc, out, err = run_repl(f":load {path}", f":reload {new}",
                                "let b: int = (+ (base) (more))", "b")
        self.assertEqual(rc, 0, err)
        self.assertIn("1 function(s) hot-patched, 1 new", out)
        self.assertEqual(results(out), ["7"])

    def test_save_omits_rejected_input(self):
        saved = os.path.join(self.dir, "session.nano")
        rc, out, err = run_repl(
            "let ok: int = 3",
            "struct Phantom { v: int } " + BROKEN,
            f":save {saved}")
        self.assertEqual(rc, 0, err)
        with open(saved) as f:
            text = f.read()
        self.assertIn("let ok: int = 3", text)
        self.assertNotIn("Phantom", text)
        rc, out, err = run_repl(f":load {saved}", "ok")
        self.assertEqual(rc, 0, err)
        self.assertEqual(results(out), ["3"])

    def test_array_param_placeholders_survive_accept_reject_load_and_reload(self):
        loaded = self.write(
            "arr_lib.nano",
            "fn head_or(xs: array<int>) -> int {\n"
            "    return (array_length xs)\n"
            "}\n")
        bad_load = self.write(
            "arr_bad.nano",
            "fn bad_arr(xs: array<int>) -> int {\n"
            "    return missing_value\n"
            "}\n")
        reloaded = self.write(
            "arr_reload.nano",
            "fn head_or(xs: array<int>) -> int {\n"
            "    return (+ (array_length xs) 10)\n"
            "}\n"
            "fn extra_arr(ys: array<int>) -> int {\n"
            "    return (array_length ys)\n"
            "}\n")
        bad_reload = self.write(
            "arr_reload_bad.nano",
            "struct OnlyInTmp { v: int }\n"
            "fn head_or(xs: array<int>) -> int {\n"
            "    return (+ (array_length xs) 20)\n"
            "}\n"
            "fn broken_new(zs: array<int>) -> OnlyInTmp {\n"
            "    return OnlyInTmp { v: (array_length zs) }\n"
            "}\n")
        rc, out, err = run_repl(
            "fn ok_arr(xs: array<int>) -> int { return (array_length xs) }",
            "fn rej_arr(xs: array<int>) -> int { return missing_value }",
            f":load {loaded}",
            f":load {bad_load}",
            f":reload {reloaded}",
            f":reload {bad_reload}",
            "let a: array<int> = [1, 2, 3]",
            "(ok_arr a)",
            "(head_or a)",
            "(extra_arr a)")
        self.assertEqual(rc, 0, err)
        self.assertEqual(rejections(err), 2, err)
        self.assertIn("new functions failed type checking", err)
        self.assertEqual(results(out), ["3", "13", "3"])


if __name__ == "__main__":
    unittest.main()
