"""I preserve named opaque identity at record fields (#1197) and locals (#1711).

Named opaque handles flatten to TYPE_STRUCT, so a bare base-type comparison
accepted `Set { raw: hm.raw }`. I compare the declared names at every
continuing value arm (if/cond/match/local alias/union variant) and refuse before
any artifact is published, while same-declaration handles stay accepted.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PRIOR = b"prior output"

PRELUDE = """opaque type HandleA
opaque type HandleB
struct Aw { raw: HandleA }
struct Bw { raw: HandleB }
union Box { Wrapped { raw: HandleB }, Empty {} }
union GenericBox<T> { Wrapped { raw: HandleB, value: T } }
"""

# Each body is checked with the distinct handle `a` (refused) and the
# same-declaration handle `b` (accepted).
BODIES = {
    "direct": "return Bw {{ raw: {v}.raw }}",
    "if": "return Bw {{ raw: if (> n 0) {{ b.raw }} else {{ {v}.raw }} }}",
    "cond": "return Bw {{ raw: (cond ((> n 0) b.raw) (else {v}.raw)) }}",
    "match": "return Bw {{ raw: match n {{ 0 => b.raw, _ => {v}.raw }} }}",
    "alias": "let r: {t} = {v}.raw\n        return Bw {{ raw: r }}",
    "union": "let u: Box = Box.Wrapped {{ raw: {v}.raw }}\n        return b",
}
COLLECTION = """from "std/collections/hashmap.nano" import HashMap, map_new
from "std/collections/set.nano" import Set, set_new

fn launder({param}) -> {result} {{
    unsafe {{ return {result} {{ raw: {source}.raw }} }}
}}
shadow launder {{ assert true }}

fn main() -> int {{ return 0 }}
shadow main {{ assert (== (main) 0) }}
"""


def program(body):
    return (PRELUDE + "fn f(a: Aw, b: Bw, n: int) -> Bw {\n    unsafe {\n        "
            + body + "\n    }\n}\nshadow f { assert true }\n"
            "fn main() -> int { return 0 }\nshadow main { assert (== (main) 0) }\n")


class NamedOpaqueRecordFields(unittest.TestCase):
    def compile(self, tmp, name, source, compiler="nano_virt"):
        path = Path(tmp) / (name + ".nano")
        path.write_text(source)
        output = Path(tmp) / (name + ".out")
        output.write_bytes(PRIOR)
        command = [ROOT / "bin" / compiler, path, "-o", output]
        if compiler != "nanoc_c":
            command.append("--emit-nvm")
        run = subprocess.run(list(map(str, command)), cwd=ROOT, capture_output=True,
                             text=True, timeout=120)
        return run, output.read_bytes()

    def test_distinct_handles_refuse_before_publication(self):
        with tempfile.TemporaryDirectory(prefix="nano-1197-") as tmp:
            for form, body in BODIES.items():
                with self.subTest(form=form):
                    run, output = self.compile(tmp, form, program(body.format(v="a", t="HandleA")))
                    self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)
                    self.assertIn("expects named type `HandleB`, got distinct `HandleA`",
                                  run.stdout + run.stderr)
                    self.assertEqual(output, PRIOR)

    def test_same_declaration_handles_stay_accepted(self):
        with tempfile.TemporaryDirectory(prefix="nano-1197-") as tmp:
            for form, body in BODIES.items():
                with self.subTest(form=form):
                    run, output = self.compile(tmp, form, program(body.format(v="b", t="HandleB")))
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    self.assertNotIn("Unused variable 'b'", run.stdout + run.stderr)
                    self.assertNotEqual(output, PRIOR)

    def test_annotated_locals_and_mutable_assignments_preserve_identity(self):
        bodies = {
            "initializer": "let raw: HandleB = {v}.raw",
            "if_block": (
                "let raw: HandleB = if (> n 0) {{ b.raw }} else {{\n"
                "            let candidate = (cond ((== n 0) b.raw) (else {v}.raw))\n"
                "            candidate\n"
                "        }}"
            ),
            "cond_alias": (
                "let candidate = (cond ((> n 0) b.raw) (else {v}.raw))\n"
                "        let raw: HandleB = candidate"
            ),
            "match": "let raw: HandleB = match n {{ 0 => b.raw, _ => {v}.raw }}",
            "assignment": "let mut raw: HandleB = b.raw\n        set raw {v}.raw",
            "assignment_inferred": (
                "let mut raw = b.raw\n"
                "        set raw (cond ((> n 0) b.raw) (else {v}.raw))"
            ),
        }
        with tempfile.TemporaryDirectory(prefix="nano-1711-") as tmp:
            for form, body in bodies.items():
                for compiler in ("nanoc_c", "nano_virt"):
                    for receiver in ("a", "b"):
                        with self.subTest(form=form, compiler=compiler, receiver=receiver):
                            source = program(body.format(v=receiver) + "\n        return Bw { raw: raw }")
                            run, output = self.compile(tmp, form, source, compiler)
                            diagnostics = run.stdout + run.stderr
                            if receiver == "a":
                                self.assertNotEqual(run.returncode, 0, diagnostics)
                                self.assertIn("I require binding 'raw' to keep its named opaque type "
                                              "`HandleB`. I got distinct `HandleA`.", diagnostics)
                                self.assertEqual(output, PRIOR)
                            else:
                                self.assertEqual(run.returncode, 0, diagnostics)
                                self.assertNotEqual(output, PRIOR)

    def test_local_initializer_ignores_exiting_arm(self):
        source = program("let raw: HandleB = if (> n 0) { return b } else { b.raw }\n"
                         "        return Bw { raw: raw }")
        with tempfile.TemporaryDirectory(prefix="nano-1711-") as tmp:
            for compiler in ("nanoc_c", "nano_virt"):
                with self.subTest(compiler=compiler):
                    run, output = self.compile(tmp, "early_return", source, compiler)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    self.assertNotEqual(output, PRIOR)

    def test_module_qualified_local_handles_use_declaration_identity(self):
        source = """module "handles.nano" as handles

fn keep(a: HandleA, b: handles.HandleA, c: handles.HandleB, n: int) -> int {
    let mut raw: handles.HandleA = a
    let plain: HandleA = b
    set raw (cond ((> n 0) plain) ((== n 0) b) (else {last}))
    return n
}
shadow keep { assert (== (keep 0 0 0 1) 1) }

fn main() -> int { return 0 }
shadow main { assert (== (main) 0) }
"""
        with tempfile.TemporaryDirectory(prefix="nano-1711-") as tmp:
            (Path(tmp) / "handles.nano").write_text(
                "module Handles\nopaque type HandleA\nopaque type HandleB\n")
            for compiler in ("nanoc_c", "nano_virt"):
                with self.subTest(compiler=compiler, last="a"):
                    run, output = self.compile(tmp, "qualified", source.replace("{last}", "a"), compiler)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    self.assertNotEqual(output, PRIOR)
                with self.subTest(compiler=compiler, last="c"):
                    run, output = self.compile(tmp, "qualified", source.replace("{last}", "c"), compiler)
                    diagnostics = run.stdout + run.stderr
                    self.assertNotEqual(run.returncode, 0, diagnostics)
                    self.assertIn("I require binding 'raw' to keep its named opaque type "
                                  "`handles.HandleA`. I got distinct `handles.HandleB`.", diagnostics)
                    self.assertEqual(output, PRIOR)

    def test_reassignment_after_mixed_qualification_inference(self):
        source = """module "handles.nano" as handles

fn keep(a: HandleA, b: handles.HandleA, c: handles.HandleB, n: int) -> int {{
    {binding}
    set raw {replacement}
    return n
}}
shadow keep {{
    assert (== (keep 0 0 0 1) 1)
    assert (== (keep 0 0 0 0) 0)
}}

fn main() -> int {{ return 0 }}
shadow main {{ assert (== (main) 0) }}
"""
        with tempfile.TemporaryDirectory(prefix="nano-1711-") as tmp:
            (Path(tmp) / "handles.nano").write_text(
                "module Handles\nopaque type HandleA\nopaque type HandleB\n")
            for compiler in ("nanoc_c", "nano_virt"):
                for first, second, expected in (("a", "b", "HandleA"), ("b", "a", "handles.HandleA")):
                    initializer = f"(cond ((> n 0) {first}) (else {second}))"
                    bindings = (f"let mut raw = {initializer}",
                                f"let candidate = {initializer}\n    let mut raw = candidate")
                    for binding in bindings:
                        for replacement in (second, "c"):
                            with self.subTest(compiler=compiler, binding=binding, replacement=replacement):
                                run, output = self.compile(
                                    tmp, "inferred", source.format(
                                        binding=binding, replacement=replacement), compiler)
                                diagnostics = run.stdout + run.stderr
                                if replacement == "c":
                                    self.assertNotEqual(run.returncode, 0, diagnostics)
                                    self.assertIn(f"I require binding 'raw' to keep its named opaque type "
                                                  f"`{expected}`. I got distinct `handles.HandleB`.",
                                                  diagnostics)
                                    self.assertEqual(output, PRIOR)
                                else:
                                    self.assertEqual(run.returncode, 0, diagnostics)
                                    self.assertNotEqual(output, PRIOR)

    def test_unnamed_opaque_and_concrete_generic_locals_stay_accepted(self):
        source = program(
            "let mut empty: opaque = (null_opaque)\n"
            "        set empty (null_opaque)\n"
            "        let wrapped: GenericBox<int> = GenericBox<int>.Wrapped { raw: b.raw, value: 1 }\n"
            "        let raw: HandleB = match wrapped { Wrapped(item) => item.raw }\n"
            "        return Bw { raw: raw }"
        )
        with tempfile.TemporaryDirectory(prefix="nano-1711-") as tmp:
            for compiler in ("nanoc_c", "nano_virt"):
                with self.subTest(compiler=compiler):
                    run, output = self.compile(tmp, "unnamed_and_generic", source, compiler)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    self.assertNotEqual(output, PRIOR)

    def test_nested_values_and_inferred_aliases(self):
        deep = "(cond ((> n 0) b.raw) (else " * 70 + "{v}.raw" + "))" * 70
        bodies = {
            "deep_cond": "return Bw {{ raw: " + deep + " }}",
            "inferred_alias_chain": (
                "let raw = (cond ((> n 0) b.raw) (else {v}.raw))\n"
                "        let copied = raw\n"
                "        return Bw {{ raw: if (> n 1) {{ b.raw }} else {{ copied }} }}"
            ),
            "generic_variant_match": (
                "let _wrapped: GenericBox<int> = GenericBox<int>.Wrapped {{ "
                "raw: match n {{ 0 => b.raw, _ => {v}.raw }}, value: 1 }}\n"
                "        return b"
            ),
            "variant_alias": (
                "let raw = (cond ((> n 0) b.raw) (else {v}.raw))\n"
                "        let _wrapped: Box = Box.Wrapped {{ raw: raw }}\n"
                "        return b"
            ),
        }
        with tempfile.TemporaryDirectory(prefix="nano-1197-") as tmp:
            for form, body in bodies.items():
                for compiler in ("nanoc_c", "nano_virt"):
                    for receiver in ("a", "b"):
                        with self.subTest(form=form, compiler=compiler, receiver=receiver):
                            source = program(body.format(v=receiver))
                            run, output = self.compile(tmp, form, source, compiler)
                            diagnostics = run.stdout + run.stderr
                            if receiver == "a":
                                self.assertNotEqual(run.returncode, 0, diagnostics)
                                self.assertIn("expects named type `HandleB`, got distinct `HandleA`",
                                              diagnostics)
                                self.assertEqual(output, PRIOR)
                            else:
                                self.assertEqual(run.returncode, 0, diagnostics)
                                self.assertNotEqual(output, PRIOR)

    def test_if_and_match_field_values_run(self):
        source = """opaque type HandleB
struct Bw { raw: HandleB }

fn null_handle() -> HandleB { return 0 }
shadow null_handle {
    let wrapped: Bw = Bw { raw: (null_handle) }
    assert (== (f wrapped 1) 11)
}

fn f(b: Bw, n: int) -> int {
    let mut selected: int = 0
    unsafe {
        let picked: Bw = Bw { raw: if (> n 0) {
            let raw: HandleB = b.raw
            set selected 11
            raw
        } else if (== n 0) {
            set selected 22
            b.raw
        } else {
            set selected 33
            b.raw
        } }
        let matched: Bw = Bw { raw: match n { 0 => b.raw, _ => picked.raw } }
        let _kept: HandleB = matched.raw
    }
    return selected
}

shadow f {
    let b: Bw = Bw { raw: (null_handle) }
    assert (== (f b 1) 11)
    assert (== (f b 0) 22)
    assert (== (f b -1) 33)
}

fn main() -> int {
    let b: Bw = Bw { raw: (null_handle) }
    assert (== (f b 1) 11)
    assert (== (f b 0) 22)
    assert (== (f b -1) 33)
    return 0
}
shadow main { assert (== (main) 0) }
"""
        with tempfile.TemporaryDirectory(prefix="nano-1650-") as tmp:
            for compiler in ("nano_virt", "nanoc_c"):
                with self.subTest(compiler=compiler):
                    run, _ = self.compile(tmp, compiler, source, compiler)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    self.assertNotIn("Unused variable 'b'", run.stdout + run.stderr)
                    executable = [Path(tmp) / (compiler + ".out")]
                    if compiler == "nano_virt":
                        executable.insert(0, ROOT / "bin/nano_vm")
                    run = subprocess.run(list(map(str, executable)), cwd=ROOT,
                                         capture_output=True, text=True, timeout=30)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_if_field_arms_are_checked(self):
        body = "return Bw { raw: if (> n 0) { b.raw } else { false } }"
        with tempfile.TemporaryDirectory(prefix="nano-1650-") as tmp:
            for compiler in ("nano_virt", "nanoc_c"):
                with self.subTest(compiler=compiler):
                    run, output = self.compile(tmp, compiler, program(body), compiler)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn("I require the value arms of an if expression to have the same type.",
                                  run.stdout + run.stderr)
                    self.assertEqual(output, PRIOR)

    def test_unnamed_opaque_and_null_rules_unchanged(self):
        source = """opaque type HandleB
struct Bw { raw: HandleB }
extern fn nl_take(_h: HandleB) -> int
fn g(b: Bw) -> int {
    unsafe { return (nl_take 0) }
}
shadow g { assert true }
fn main() -> int { return 0 }
shadow main { assert (== (main) 0) }
"""
        with tempfile.TemporaryDirectory(prefix="nano-1197-") as tmp:
            run, output = self.compile(tmp, "null_arg", source)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotEqual(output, PRIOR)
            run, output = self.compile(tmp, "nonzero_arg", source.replace("(nl_take 0)", "(nl_take 7)"))
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Argument 1 expects opaque type `HandleB` or 0 (null)", run.stdout + run.stderr)
            self.assertEqual(output, PRIOR)

    def test_original_hashmap_set_red_cases(self):
        cases = {
            "set_from_map": dict(param="hm: HashMap", result="Set", source="hm",
                                 message="`NLStringSet`, got distinct `NLHashMap`"),
            "map_from_set": dict(param="s: Set", result="HashMap", source="s",
                                 message="`NLHashMap`, got distinct `NLStringSet`"),
        }
        compilers = ["nanoc_c", "nano_virt"]
        if (ROOT / "bin/nanoc_stage2").exists():
            compilers.append("nanoc_stage2")
        with tempfile.TemporaryDirectory(prefix="nano-1197-") as tmp:
            for name, case in cases.items():
                for compiler in compilers:
                    with self.subTest(case=name, compiler=compiler):
                        run, output = self.compile(tmp, name + "_" + compiler,
                                                   COLLECTION.format(**case), compiler)
                        self.assertNotEqual(run.returncode, 0)
                        self.assertEqual(output, PRIOR)
                        if compiler != "nanoc_stage2":
                            self.assertIn("expects named type " + case["message"],
                                          run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
