"""#1205: callable results through REPL display, :load and :reload.

I drive the strict-built bin/nanolang-repl and compare its printed results,
so a stale body, a dangling AST or a lost registration shows up as a wrong
answer rather than only a nonzero status. Each case loads real files; the
function bodies they define live in ASTs the REPL must keep alive until exit.
"""

import os
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPL = os.environ.get("NANO_REPL", os.path.join(ROOT, "bin", "nanolang-repl"))

LIB = """\
fn base(x: int) -> int {
    return (+ x 1)
}
shadow base { assert (== (base 1) 2) }
fn twice(x: int) -> int {
    return (base (base x))
}
shadow twice { assert (== (twice 1) 3) }
let seed: int = (twice 10)
"""

# Patches `base` and adds `extra`, which calls the live, unreloaded `twice`.
LIB_PATCH = """\
fn base(x: int) -> int {
    return (* x 10)
}
shadow base { assert (== (base 1) 10) }
fn extra(x: int) -> int {
    return (twice x)
}
shadow extra { assert (== (extra 1) 100) }
"""

# Same name, different return type: admitted callers would become unsound.
LIB_RETYPE = """\
fn base(x: int) -> string {
    return "no"
}
shadow base { assert (== (base 1) "no") }
"""

OTHER = """\
fn other(x: int) -> int {
    return (- (twice x) 1)
}
shadow other { assert (== (other 1) 2) }
"""


def run_repl(lines, files):
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w") as fh:
                fh.write(text)
        script = [line.replace("@", tmp + "/") for line in lines]
        proc = subprocess.run(
            [REPL], input="\n".join(script + [":quit"]) + "\n",
            capture_output=True, text=True, timeout=60, cwd=ROOT)
    return proc.returncode, proc.stdout, proc.stderr


def results(stdout):
    out = []
    for chunk in stdout.split("nano> "):
        for line in chunk.splitlines():
            if line.startswith("=> "):
                out.append(line[3:])
    return out


def listing(stdout, header):
    names, active = [], False
    for line in stdout.replace("nano> ", "\n").splitlines():
        if line.startswith(header):
            names, active = [], True
        elif active and line.startswith("  "):
            names.append(line.strip())
        else:
            active = False if line.strip() else active
    return names


class ReplCallableLifetimes(unittest.TestCase):
    def setUp(self):
        if not os.path.exists(REPL):
            self.skipTest(f"{REPL} is not built; run `make repl`")

    def check(self, lines, files, expected):
        rc, out, err = run_repl(lines, files)
        self.assertEqual(rc, 0, err)
        self.assertEqual(results(out), expected, out + err)
        return out, err

    def test_load_displays_and_calls_loaded_functions(self):
        out, _ = self.check([":load @lib.nano", "seed", "(twice 5)", ":env"],
                            {"lib.nano": LIB}, ["12", "7"])
        self.assertIn("; loaded 5 definition(s)", out)
        self.assertEqual(listing(out, "Bound variables:"), ["seed"])

    def test_loaded_functions_are_checker_registered(self):
        # A checked let can only call `twice` if :load registered it.
        _, err = self.check([":load @lib.nano", "let y: int = (twice 1)", "y",
                             "let s: string = (twice 1)", "y"],
                            {"lib.nano": LIB}, ["3", "3"])
        self.assertIn("input rejected by the type checker", err)

    def test_callable_binding_survives_a_second_load(self):
        self.check([":load @lib.nano", "let f: fn(int) -> int = twice", "(f 2)",
                    ":load @other.nano", "(other 4)", "(f 4)"],
                   {"lib.nano": LIB, "other.nano": OTHER}, ["4", "5", "6"])

    def test_reload_patches_through_callers_and_callable_bindings(self):
        out, _ = self.check([":load @lib.nano", "let f: fn(int) -> int = twice",
                             ":reload @patch.nano", "(twice 1)", "(f 1)", "seed"],
                            {"lib.nano": LIB, "patch.nano": LIB_PATCH},
                            ["100", "100", "12"])
        self.assertIn("1 function(s) hot-patched, 1 new", out)

    def test_reload_resolves_live_cross_references(self):
        out, err = self.check([":load @lib.nano", ":reload @patch.nano", "(extra 2)"],
                              {"lib.nano": LIB, "patch.nano": LIB_PATCH}, ["200"])
        self.assertNotIn("E027", err)
        self.assertNotIn("missing a shadow test", err)

    def test_reload_resolves_live_callable_in_patched_and_new_functions(self):
        patch = """\
fn twice(x: int) -> int { return (action (* x 2)) }
shadow twice { assert (== (twice 2) 5) }
fn extra(x: int) -> int { return (action (+ x 10)) }
shadow extra { assert (== (extra 2) 13) }
"""
        alternate = """\
fn alternate(x: int) -> int { return (+ x 100) }
shadow alternate { assert (== (alternate 2) 102) }
"""
        binding = "let mut action: fn(int) -> int = base"
        for repeated in (False, True):
            with self.subTest(repeated_declaration=repeated):
                source = binding + "\n" + patch if repeated else patch
                out, err = self.check([
                    ":load @lib.nano", ":load @alternate.nano", binding,
                    "set action alternate", ":reload @patch.nano",
                    "(twice 2)", "(extra 2)", "set action base",
                    "(twice 2)", "(extra 2)", ":env",
                ], {"lib.nano": LIB, "alternate.nano": alternate, "patch.nano": source},
                    ["104", "112", "5", "13"])
                self.assertEqual(err, "")
                self.assertIn("1 function(s) hot-patched, 1 new", out)
                self.assertEqual(listing(out, "Bound variables:"), ["seed", "action"])

    def test_reload_checks_against_the_live_callable_signature(self):
        patch = """\
let action: fn(string) -> int = str_length
fn twice(x: int) -> int { return (+ x (action "bad")) }
shadow twice { assert (== (twice 1) 4) }
"""
        out, err = self.check([
            ":load @lib.nano", "let action: fn(int) -> int = base",
            ":reload @patch.nano", "(twice 2)", "(action 7)",
        ], {"lib.nano": LIB, "patch.nano": patch}, ["4", "8"])
        self.assertIn("E001", err)
        self.assertIn("failed type checking — nothing reloaded", err)
        self.assertNotIn("hot-patched", out)

    def test_reload_leaves_no_checker_placeholders(self):
        out, _ = self.check([":load @lib.nano", ":reload @patch.nano", ":env"],
                            {"lib.nano": LIB, "patch.nano": LIB_PATCH}, [])
        self.assertEqual(listing(out, "Bound variables:"), ["seed"])

    def test_reload_of_a_reloaded_function(self):
        out, _ = self.check([":load @lib.nano", ":reload @patch.nano",
                             ":reload @patch.nano", "(extra 1)"],
                            {"lib.nano": LIB, "patch.nano": LIB_PATCH}, ["100"])
        self.assertIn("; base [unchanged]", out)
        self.assertIn("; extra [unchanged]", out)
        self.assertIn("0 function(s) hot-patched, 0 new", out)

    def test_reload_of_an_unchanged_lambda(self):
        factory = """\
fn make_adder() -> fn(int) -> int {
    return fn(x: int) -> int { return (+ x 1) }
}
shadow make_adder { assert (== ((make_adder) 2) 3) }
"""
        out, _ = self.check([":reload @lambda.nano", ":reload @lambda.nano",
                             "((make_adder) 3)"], {"lambda.nano": factory}, ["4"])
        self.assertIn("; make_adder [unchanged]", out)
        self.assertIn("0 function(s) hot-patched, 0 new", out)
        self.assertNotIn("__lambda_", out)

    def test_displayed_factory_result_keeps_callable_binding_live(self):
        factory = LIB + """\
fn pick() -> fn(int) -> int { return base }
shadow pick { assert (== ((pick) 2) 3) }
(pick)
"""
        self.check([":load @factory.nano", "let action: fn(int) -> int = (pick)",
                    "(pick)", "action", "(action 7)", "((pick) 7)"],
                   {"factory.nano": factory},
                   ["<function base>", "<function base>", "<function base>", "8", "8"])

    def test_cond_display_releases_only_owned_branches(self):
        factory = LIB + """\
fn pick() -> fn(int) -> int { return base }
shadow pick { assert (== ((pick) 2) 3) }
let action: fn(int) -> int = base
(cond (true (pick)) (else action))
"""
        self.check([
            ":load @factory.nano",
            "(cond (false action) (else base))",
            "(cond (true (cond (false base) (else action))) (else (pick)))",
            "(action 7)",
        ], {"factory.nano": factory},
            ["<function base>", "<function base>", "<function base>", "8"])

    def test_reload_rejects_a_changed_signature(self):
        out, err = self.check([":load @lib.nano", ":reload @retype.nano",
                               "(base 3)", "(twice 3)"],
                              {"lib.nano": LIB, "retype.nano": LIB_RETYPE}, ["4", "5"])
        self.assertIn("changes the signature of 'base'", err)
        self.assertNotIn("hot-patched", out)

    def test_modules_reports_imports(self):
        out, _ = self.check(['from "modules/std/math/vector2d.nano" import Vector2D, vec_new, vec_length',
                             ":modules", "let v: Vector2D = (vec_new 3.0 4.0)",
                             "(vec_length v)"], {}, ["5"])
        self.assertIn("vector2d", listing(out, "Loaded modules:"))


class ReplProgramLifetimes(unittest.TestCase):
    """I check output and process teardown across my former ownership limit."""

    def test_interactive_inputs_at_and_past_old_limit(self):
        for count in (4096, 4097):
            with self.subTest(count=count):
                rc, out, err = run_repl(["42"] * count, {})
                self.assertEqual(rc, 0, err)
                self.assertEqual(results(out), ["42"] * count)

    def test_loaded_and_reloaded_functions_past_old_limit(self):
        original = """\
fn answer() -> int { return 17 }
shadow answer { assert (== (answer) 17) }
"""
        replacement = """\
fn answer() -> int { return 23 }
shadow answer { assert (== (answer) 23) }
"""
        rc, out, err = run_repl(
            ["42"] * 4097 + [
                ":load @original.nano", "(answer)",
                ":reload @replacement.nano", "(answer)",
            ],
            {"original.nano": original, "replacement.nano": replacement},
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(results(out), ["42"] * 4097 + ["17", "23"])
        self.assertIn("1 function(s) hot-patched, 0 new", out)

    def test_load_releases_source_when_no_program_is_admitted(self):
        rc, out, err = run_repl(
            [":load @empty.nano", ":load @invalid.nano", "42"],
            {"empty.nano": "", "invalid.nano": ")"},
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("empty file", out)
        self.assertIn("parsing", err)
        self.assertEqual(results(out), ["42"])


if __name__ == "__main__":
    unittest.main()
