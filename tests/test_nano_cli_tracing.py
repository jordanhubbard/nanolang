"""#1209: I drive the native bin/nano tracing flags and automatic shadows.

Every check runs the real interpreter executable and inspects its actual
stdout/stderr/exit status. Nothing here links the tracing API directly.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
NANO = Path(os.environ.get("NANOLANG_INTERPRETER", ROOT / "bin/nano")).resolve()

PROGRAM = '''
extern fn get_argc() -> int
extern fn get_argv(index: int) -> string

fn helper(x: int) -> int {
    return (* x 2)
}
shadow helper { assert (== (helper 2) 4) }

fn inner(n: int) -> int {
    let mut acc: int = n
    set acc (+ acc 1)
    let doubled: int = (helper acc)
    return doubled
}
shadow inner { assert (== (inner 1) 4) }

fn outer(n: int) -> int {
    let first: int = (inner n)
    let second: int = (helper first)
    return second
}
shadow outer { assert (== (outer 1) 8) }

fn main() -> int {
    let mut counter: int = 1
    set counter (outer counter)
    let mut label: string = "old"
    set label (+ label "-new")
    (println (int_to_string counter))
    unsafe {
        let mut i: int = 2
        while (< i (get_argc)) {
            (println (+ "arg=" (get_argv i)))
            set i (+ i 1)
        }
    }
    return 0
}
shadow main { assert true }
'''

REFUSED = '''
fn broken(x: int) -> int {
    return (+ x 1)
}
shadow broken { assert (== (broken 1) 99) }

fn main() -> int {
    (println "UNEXPECTED_SHADOW_ACCEPT")
    return 0
}
shadow main { assert true }
'''

SLOW = '''
fn spin(x: int) -> int {
    let mut i: int = 0
    while (>= i 0) {
        set i (+ i 1)
        if (> i 2000000000) { set i 0 } else {}
    }
    return x
}
shadow spin { assert (== (spin 1) 1) }

fn main() -> int {
    (println "UNEXPECTED_DEADLINE_ACCEPT")
    return 0
}
shadow main { assert true }
'''

PROPERTY = '''
fn prop_add_commutes(a: int, b: int) -> bool {
    return (== (+ a b) (+ b a))
}
shadow prop_add_commutes { assert (prop_add_commutes 1 2) }

fn main() -> int {
    (println "UNEXPECTED_MAIN")
    return 0
}
shadow main { assert true }
'''

TRACE_HEADER = re.compile(r"^\[TRACE\] \S+ (FUNCTION_CALL|VAR_DECL|VAR_SET|VAR_READ|FUNCTION_DEF) (\S+?):\d+:\d+$")


def events(stdout):
    """I split trace output into (kind, name, body-lines) records."""
    out = []
    current = None
    for line in stdout.splitlines():
        match = TRACE_HEADER.match(line)
        if match:
            current = (match.group(1), match.group(2), [])
            out.append(current)
        elif current is not None and line.startswith("  "):
            current[2].append(line.strip())
        else:
            current = None
    return out


def field(event, key):
    for line in event[2]:
        if line.startswith(key + ":"):
            return line[len(key) + 1:].strip()
    return None


class NanoCliTracingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not NANO.exists():
            raise unittest.SkipTest(f"{NANO} is not built")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        for name, text in (("prog.nano", PROGRAM), ("refused.nano", REFUSED), ("slow.nano", SLOW),
                           ("prop.nano", PROPERTY)):
            (cls.dir / name).write_text(text)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_nano(self, *args, env=None, timeout=60):
        full_env = dict(os.environ)
        full_env.pop("NANO_SHADOW_TIMEOUT_SECONDS", None)
        if env:
            full_env.update(env)
        return subprocess.run([str(NANO), *args], cwd=self.dir, capture_output=True,
                              text=True, timeout=timeout, env=full_env)

    def assert_program_output(self, proc, extra=()):
        lines = [l for l in proc.stdout.splitlines() if not l.startswith("[TRACE]")
                 and not l.startswith("  ") and l != ""]
        self.assertEqual(lines, ["8", *extra], proc.stdout + proc.stderr)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_default_run_is_untraced(self):
        proc = self.run_nano("prog.nano")
        self.assertEqual(proc.stdout, "8\n", proc.stderr)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("[TRACE]", proc.stdout + proc.stderr)

    def test_trace_all_reports_calls_stacks_and_old_new_values(self):
        filters = ("--trace-function=helper", "--trace-var=acc",
                   "--trace-scope=helper", "--trace-regex=^helper$")
        for flags in (("--trace-all",), ("--trace-all", *filters), (*filters, "--trace-all")):
            with self.subTest(flags=flags):
                proc = self.run_nano(*flags, "prog.nano")
                self.assert_program_output(proc)
                evs = events(proc.stdout)
                calls = [e for e in evs if e[0] == "FUNCTION_CALL"]
                self.assertEqual([e[1] for e in calls], ["main", "outer", "inner", "helper", "helper"])
                stacks = [field(e, "call_stack") for e in calls]
                self.assertEqual(stacks[3], '["main", "outer", "inner", "helper"]')
                self.assertEqual(stacks[4], '["main", "outer", "helper"]')
                sets = {(e[1], field(e, "old_value"), field(e, "new_value"), field(e, "scope"))
                        for e in evs if e[0] == "VAR_SET"}
                self.assertIn(("acc", "1", "2", '"inner"'), sets)
                self.assertIn(("counter", "1", "8", '"main"'), sets)
                self.assertTrue(any(e[0] == "VAR_DECL" and e[1] == "first" for e in evs))
                self.assertTrue(any(e[0] == "VAR_READ" and e[1] == "first" for e in evs))

    def test_trace_function_selects_only_that_function(self):
        proc = self.run_nano("--trace-function=helper", "prog.nano")
        self.assert_program_output(proc)
        evs = events(proc.stdout)
        self.assertEqual([(e[0], e[1]) for e in evs], [("FUNCTION_CALL", "helper")] * 2)
        self.assertIn('- name: "x", type: "int", value: 2', proc.stdout)
        self.assertIn('- name: "x", type: "int", value: 4', proc.stdout)

    def test_trace_var_selects_only_that_variable(self):
        proc = self.run_nano("--trace-var=acc", "prog.nano")
        self.assert_program_output(proc)
        evs = events(proc.stdout)
        self.assertTrue(evs)
        self.assertEqual({e[1] for e in evs}, {"acc"})
        self.assertEqual({e[0] for e in evs}, {"VAR_DECL", "VAR_SET", "VAR_READ"})
        decl = [e for e in evs if e[0] == "VAR_DECL"][0]
        self.assertEqual(field(decl, "initial_value"), "1")
        self.assertEqual(field(decl, "mutable"), "true")
        var_set = [e for e in evs if e[0] == "VAR_SET"][0]
        self.assertEqual((field(var_set, "old_value"), field(var_set, "new_value")), ("1", "2"))

    def test_trace_var_reports_released_string_old_value(self):
        proc = self.run_nano("--trace-var=label", "prog.nano")
        self.assert_program_output(proc)
        sets = [e for e in events(proc.stdout) if e[0] == "VAR_SET"]
        self.assertEqual(len(sets), 1, proc.stdout)
        self.assertEqual((field(sets[0], "old_value"), field(sets[0], "new_value"),
                          field(sets[0], "scope")), ('"old"', '"old-new"', '"main"'))

    def test_trace_scope_follows_nested_calls_until_scope_exits(self):
        proc = self.run_nano("--trace-scope=outer", "prog.nano")
        self.assert_program_output(proc)
        evs = events(proc.stdout)
        calls = [e[1] for e in evs if e[0] == "FUNCTION_CALL"]
        self.assertEqual(calls, ["outer", "inner", "helper", "helper"])
        names = {e[1] for e in evs}
        # `doubled` is declared in inner after its nested helper returned, and
        # `second` in outer after inner returned: the scope stays active.
        self.assertIn("doubled", names)
        self.assertIn("second", names)
        self.assertIn("acc", names)
        # Nothing from main itself is in scope.
        self.assertNotIn("counter", names)
        self.assertNotIn("main", calls)
        for e in evs:
            if e[0] != "FUNCTION_CALL":
                self.assertIn(field(e, "scope"), ('"outer"', '"inner"', '"helper"'), e)

    def test_trace_regex_selects_matching_names(self):
        proc = self.run_nano("--trace-regex=^(inn|ac)", "prog.nano")
        self.assert_program_output(proc)
        evs = events(proc.stdout)
        self.assertTrue(evs)
        self.assertEqual({e[1] for e in evs}, {"inner", "acc"})
        self.assertIn(("FUNCTION_CALL", "inner"), [(e[0], e[1]) for e in evs])

    def test_script_arguments_are_not_nano_flags(self):
        proc = self.run_nano("prog.nano", "--trace-all", "--proptest", "plain")
        self.assertEqual(proc.stdout, "8\narg=--trace-all\narg=--proptest\narg=plain\n", proc.stderr)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_interpreter_flags_do_not_shift_script_arguments(self):
        proc = self.run_nano("--trace-function=nothing_matches", "prog.nano", "plain")
        self.assertEqual(proc.stdout, "8\narg=plain\n", proc.stderr)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_unknown_interpreter_flag_is_refused(self):
        proc = self.run_nano("--trace-bogus", "prog.nano")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--trace-bogus", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_shadows_resolve_checked_callable_bindings(self):
        fixture = (ROOT / "tests/eval_global_bindings.nano").read_text()
        (self.dir / "callable.nano").write_text(fixture + '''
fn prop_base_is_constant() -> bool { return (== (base) 41) }
shadow prop_base_is_constant { assert (prop_base_is_constant) }
''')
        proc = self.run_nano("--proptest", "--proptest-n", "1", "callable.nano")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("PASS [prop_base_is_constant] (1 cases)", proc.stdout)

    def test_main_releases_global_binding_fixture_temporaries(self):
        # Under #1709 I check callable returns and the empty static array through main.
        proc = self.run_nano(
            str(ROOT / "tests/eval_global_bindings.nano"),
            env={"ASAN_OPTIONS": "detect_leaks=1", "LSAN_OPTIONS": "",
                 "UBSAN_OPTIONS": "halt_on_error=1"},
        )
        self.assertEqual(proc.stdout, "42\n", proc.stderr)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_shadows_run_automatically(self):
        proc = self.run_nano("prog.nano", env={"NANO_SHADOW_TRACE": "1"})
        self.assertEqual(proc.stdout, "8\n", proc.stderr)
        started = re.findall(r'"event":"shadow-complete","name":"(\w+)"', proc.stderr)
        self.assertEqual(started, ["helper", "inner", "outer", "main"])

    def test_nested_array_fills_in_main_shadow(self):
        fixture = ROOT / "tests/fixtures/interpreter_nested_array_fills.nano"
        proc = self.run_nano(str(fixture), env={"NANO_SHADOW_TRACE": "1"})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn('"event":"shadow-complete","name":"main"', proc.stderr)

    def test_failing_shadow_refuses_to_run_main(self):
        proc = self.run_nano("refused.nano")
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("UNEXPECTED_SHADOW_ACCEPT", proc.stdout)
        self.assertIn("broken", proc.stderr)

    def test_shadow_deadline_is_enforced(self):
        start = time.monotonic()
        proc = self.run_nano("slow.nano", env={"NANO_SHADOW_TIMEOUT_SECONDS": "1"}, timeout=30)
        elapsed = time.monotonic() - start
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("UNEXPECTED_DEADLINE_ACCEPT", proc.stdout)
        self.assertIn("I stopped shadow execution after 1 seconds.", proc.stderr)
        self.assertLess(elapsed, 15)

    def test_invalid_shadow_deadline_is_refused(self):
        proc = self.run_nano("prog.nano", env={"NANO_SHADOW_TIMEOUT_SECONDS": "0"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "")
        self.assertIn("NANO_SHADOW_TIMEOUT_SECONDS", proc.stderr)

    def test_proptest_flags_still_parse_before_script(self):
        proc = self.run_nano("--proptest-n", "5", "--proptest-seed", "7", "--proptest", "prop.nano")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS [prop_add_commutes] (5 cases)", proc.stdout)
        self.assertNotIn("UNEXPECTED_MAIN", proc.stdout)


if __name__ == "__main__":
    unittest.main()
