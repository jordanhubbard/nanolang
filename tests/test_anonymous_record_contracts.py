"""I retain declared anonymous record identity through my source routes."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts


class AnonymousRecordContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise

    def test_original_complete_fixtures(self):
        fixtures = (
            ("test_anonymous_struct_literal.nano",
             "c8410364c61378c5687ef1764857366f538172c2c54fe2f6415a918197c1f81a",
             "✅ All anonymous struct literal tests passed!\n"),
            ("test_anonymous_struct_function_args.nano",
             "60946f35971cc28acdc59b996b6564d98d78c37a10c463ecea22a1314acc4e28",
             "20\n"),
        )
        for name, digest, stdout in fixtures:
            with self.subTest(fixture=name):
                source = ROOT / "tests" / name
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
                self.exercise(None, stdout, source_path=source, check_direct=True)
                if not self.direct_seed:
                    output = ROOT / ".test_output" / self.artifact_directory
                    work = Path(tempfile.mkdtemp(prefix="original-native-", dir=output))
                    product = work / "program"
                    self.command(work, "build", [self.compiler, source, "-o", product], build=True)
                    self.assertEqual(self.command(work, "run", [product]).stdout, stdout)
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)

    def test_nominal_let_return_and_argument(self):
        self.exercise("""struct First { value: int }
struct Second { value: int }
fn first() -> First { return { value: 7 } }
shadow first { assert (== (first).value 7) }
fn take(value: Second) -> int { return value.value }
shadow take { assert (== (take { value: 11 }) 11) }
fn main() -> int {
    let left: First = (first)
    let right: Second = { value: 9 }
    assert (== left.value 7)
    assert (== (take right) 9)
    assert (== (take { value: 13 }) 13)
    return 0
}
shadow main { assert (== (main) 0) }
""", check_direct=True, expected_opcode="AGG_PACK")

    def test_nested_reordered_and_empty_records(self):
        self.exercise("""struct Point { x: int, y: int }
struct Outer { child: Point, label: string, enabled: bool, weight: float }
struct Empty {}
fn make() -> Outer {
    return { weight: 2.5, enabled: true, label: "héllo", child: { y: 9, x: 7 } }
}
shadow make {
    let value: Outer = (make)
    assert (== value.child.x 7)
    assert (== value.weight 2.5)
}
fn empty() -> Empty { return {} }
shadow empty {
    let values: array<Empty> = [(empty)]
    assert (== (array_length values) 1)
}
fn main() -> int {
    if false {}
    let value: Outer = (make)
    assert (== value.child.y 9)
    assert (== value.label "héllo")
    assert value.enabled
    let nothing: Empty = {}
    let points: array<Point> = [{ x: 2, y: 3 }, { y: 5, x: 4 }]
    assert (== (at points 0).x 2)
    assert (== (at points 1).y 5)
    return 0
}
shadow main { assert (== (main) 0) }
""", check_direct=True, expected_opcode="AGG_GET")

    def test_named_empty_record_array(self):
        self.exercise("""struct Empty {}
fn main() -> int {
    let values: array<Empty> = [Empty {}, Empty {}]
    return (- (array_length values) 2)
}
""", check_direct=True)

    def test_same_spelled_module_records_remain_distinct(self):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="modules-", dir=output))
        for name in ("left", "right"):
            (work / f"{name}.nano").write_text("pub struct Entry { value: int }\n")
        imports = 'module "left.nano" as left\nmodule "right.nano" as right\n'
        source = work / "valid.nano"
        source.write_text(imports + """fn main() -> int {
    let entry: left.Entry = { value: 9 }
    assert (== entry.value 9)
    return 0
}
shadow main { assert (== (main) 0) }
""")
        self.exercise(None, source_path=source, check_direct=True)
        invalid = work / "wrong-module.nano"
        invalid.write_text(imports + """fn main() -> int {
    let entry: left.Entry = right.Entry { value: 9 }
    return 0
}
""")
        self.assert_refusal(work, "wrong-module", invalid)

    def assert_refusal(self, work, label, source, diagnostic=r"\b(?:E0001|E0010|E00[134])\b"):
        previous = b"I retain my previous program.\0\n"
        for route, compiler, options in self.refusal_routes:
            with self.subTest(case=label, route=route):
                product = work / f"{label}-{route}.prior"
                product.write_bytes(previous)
                result = self.command(work, f"{label}-{route}",
                                      [compiler, source, *options, "-o", product],
                                      build=True, accepted=False)
                self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(product.read_bytes(), previous)
                self.assertRegex(result.stdout + result.stderr, diagnostic)

    def test_invalid_contexts_refuse_before_replacing_output(self):
        cases = (
            ("contextless", "let point = { x: 7, y: 9 }"),
            ("missing", "let point: Point = { x: 7 }"),
            ("extra", "let point: Point = { x: 7, y: 9, z: 11 }"),
            ("duplicate", "let point: Point = { x: 7, x: 9 }"),
            ("wrong-type", "let point: Point = { x: true, y: 9 }"),
            ("wrong-record", "let point: Point = Other { x: 7, y: 9 }"),
            ("wrong-nested-type", "let outer: Outer = { child: { x: true, y: 9 } }"),
            ("wrong-nested-record", "let outer: Outer = { child: Other { x: 7, y: 9 } }"),
            ("later-wrong-record", "let points: array<Point> = [Point { x: 7, y: 9 }, Other { x: 7, y: 9 }]"),
        )
        declarations = (
            "struct Point { x: int, y: int }\n"
            "struct Other { x: int, y: int }\n"
            "struct Outer { child: Point }\n"
        )
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="refusal-", dir=output))
        for label, statement in cases:
            source = work / f"{label}.nano"
            source.write_text(declarations + f"fn main() -> int {{ {statement} return 0 }}\n")
            self.assert_refusal(work, label, source)

    def test_incompatible_named_record_values_preserve_output(self):
        declarations = """struct Point { x: int }
struct Other { x: int }
struct Outer { child: Point }
let global_other: Other = Other { x: 7 }
fn make_other() -> Other { return Other { x: 7 } }
shadow make_other { assert (== (make_other).x 7) }
"""
        cases = (
            ("binding-reference", "", "let other: Other = (make_other) let bad: Point = other"),
            ("binding-result", "", "let bad: Point = (make_other)"),
            ("field-reference", "", "let other: Other = (make_other) let bad: Outer = { child: other }"),
            ("field-result", "", "let bad: Outer = { child: (make_other) }"),
            ("global-literal", "let bad: Point = Other { x: 7 }", ""),
            ("global-reference", "let bad: Point = global_other", ""),
            ("global-result", "let bad: Point = (make_other)", ""),
        )
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="named-refusal-", dir=output))
        for label, global_binding, local_binding in cases:
            source = work / f"{label}.nano"
            source.write_text(declarations + f"{global_binding}\nfn main() -> int {{ {local_binding} return 0 }}\n")
            self.assert_refusal(work, label, source)

    def test_function_value_argument_and_mutable_record(self):
        self.exercise("""struct Point { x: int }
fn take(value: Point) -> int { return value.x }
shadow take { assert (== (take { x: 11 }) 11) }
fn main() -> int {
    let mut point: Point = { x: 7 }
    set point Point { x: 9 }
    let call: fn(Point) -> int = take
    assert (== (call point) 9)
    assert (== (call { x: 13 }) 13)
    return 0
}
shadow main { assert (== (main) 0) }
""", check_direct=True)

    def test_incompatible_assignment_and_arguments_preserve_output(self):
        declarations = """struct Point { x: int }
struct Other { x: int }
fn take(value: Point) -> int { return value.x }
shadow take { assert (== (take { x: 11 }) 11) }
fn make_other() -> Other { return Other { x: 7 } }
shadow make_other { assert (== (make_other).x 7) }
"""
        cases = (
            ("mutable-binding", "let mut point: Point = { x: 7 } set point (make_other) return (- point.x 7)"),
            ("direct-argument", "return (- (take (make_other)) 7)"),
            ("function-value-argument", "let call: fn(Point) -> int = take return (- (call (make_other)) 7)"),
            ("malformed-function-value-argument", "let call: fn(Point) -> int = take return (call { x: true })"),
        )
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="argument-assignment-refusal-", dir=output))
        for label, body in cases:
            source = work / f"{label}.nano"
            source.write_text(declarations + f"fn main() -> int {{ {body} }}\n")
            self.assert_refusal(work, label, source)

    def test_tuple_and_match_record_values(self):
        self.exercise("""struct Point { x: int }
struct Outer { child: Point }
fn main() -> int {
    let pair: (Point, int) = (Point { x: 7 }, 0)
    let projected: Outer = { child: pair.0 }
    let selected: Outer = { child: (match 0 {
        0 => { Point { x: 9 } }
        _ => { Point { x: 11 } }
    }) }
    assert (== projected.child.x 7)
    assert (== selected.child.x 9)
    return 0
}
shadow main { assert (== (main) 0) }
""", check_direct=True)

    def test_declared_match_record_values(self):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="match-record-", dir=output))
        (work / "left.nano").write_text("pub struct Entry { value: int }\n")
        (work / "right.nano").write_text("pub struct Entry { value: int }\n")
        source = work / "main.nano"
        source.write_text("""module "left.nano" as left
module "right.nano" as right

struct Point { x: int }
union Choice { Number { value: int }, Named { point: Point }, Stop {} }

fn from_int(selector: int) -> int {
    let point: Point = (match selector {
        0 => { { x: 7 } }
        _ => { { x: 9 } }
    })
    return point.x
}
shadow from_int {
    assert (== (from_int 0) 7)
    assert (== (from_int 1) 9)
}

fn from_union(choice: Choice) -> int {
    let point: Point = (match choice {
        Stop(_) => { return 13 }
        Number(payload) if (> payload.value 0) => {
            let x: int = (+ payload.value 1)
            { x: x }
        }
        Number(_) => { Point { x: 0 } }
        Named(payload) => payload.point
    })
    return point.x
}
shadow from_union {
    assert (== (from_union Choice.Stop {}) 13)
    assert (== (from_union Choice.Number { value: 16 }) 17)
    assert (== (from_union Choice.Number { value: -1 }) 0)
    assert (== (from_union Choice.Named { point: Point { x: 19 } }) 19)
}

fn main() -> int {
    let named: left.Entry = left.Entry { value: 23 }
    let entry: left.Entry = (match 1 { 0 => named _ => { { value: 29 } } })
    let other: right.Entry = (match 0 { 0 => { { value: 31 } } _ => { { value: 37 } } })
    assert (== entry.value 29)
    assert (== other.value 31)
    assert (== (from_int 0) 7)
    assert (== (from_int 1) 9)
    assert (== (from_union Choice.Stop {}) 13)
    assert (== (from_union Choice.Number { value: 16 }) 17)
    assert (== (from_union Choice.Number { value: -1 }) 0)
    assert (== (from_union Choice.Named { point: Point { x: 19 } }) 19)
    return 0
}
shadow main { assert (== (main) 0) }
""")
        self.exercise(None, source_path=source, check_direct=True, expected_opcodes=("AGG_PACK", "AGG_GET"))
        if not self.direct_seed:
            product = work / "direct-native"
            self.command(work, "build-direct", [self.compiler, source, "-o", product], build=True)
            pin = hashlib.sha256(product.read_bytes()).hexdigest()
            self.command(work, "run-direct", [product])
            self.assertEqual(hashlib.sha256(product.read_bytes()).hexdigest(), pin)

    def test_declared_match_record_refusals_preserve_output(self):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="match-record-refusal-", dir=output))
        for label, arm in (
            ("missing", "{ x: 9 }"),
            ("extra", "{ x: 9, y: 11, z: 13 }"),
            ("duplicate", "{ x: 9, x: 11 }"),
            ("wrong-field-type", "{ x: true, y: 11 }"),
            ("wrong-named-value", "other"),
            ("wrong-named-literal", "Other { x: 9, y: 11 }"),
        ):
            source = work / f"{label}.nano"
            source.write_text(f"""struct Point {{ x: int, y: int }}
struct Other {{ x: int, y: int }}
fn main() -> int {{
    let other: Other = Other {{ x: 9, y: 11 }}
    let point: Point = (match 0 {{
        0 => {{ {{ x: 7, y: 8 }} }}
        _ => {{ {arm} }}
    }})
    return (- point.x 7)
}}
""")
            self.assert_refusal(work, label, source, diagnostic=r"\b(?:E0001|E0010|E001)\b")

        for name in ("left", "right"):
            (work / f"{name}.nano").write_text("pub struct Entry { value: int }\n")
        source = work / "wrong-module.nano"
        source.write_text("""module "left.nano" as left
module "right.nano" as right
fn main() -> int {
    let other: right.Entry = right.Entry { value: 9 }
    let entry: left.Entry = (match 0 { 0 => { { value: 7 } } _ => other })
    return (- entry.value 7)
}
""")
        self.assert_refusal(work, "wrong-module", source, diagnostic=r"\b(?:E0001|E0010|E001)\b")

    def test_empty_match_record_values(self):
        self.exercise("""struct Empty {}
fn select_empty(selector: int) -> Empty {
    let ordered: Empty = (match selector {
        0 if true => { ({}) }
        _ => Empty {}
    })
    let selected: Empty = (match selector {
        0 => ordered
        _ => { ({}) }
    })
    return selected
}
shadow select_empty {
    let first: Empty = (select_empty 0)
    let second: Empty = (select_empty 1)
    assert (== (consume_empty first) 1)
    assert (== (consume_empty second) 1)
}
fn consume_empty(value: Empty) -> int { return 1 }
shadow consume_empty { assert (== (consume_empty Empty {}) 1) }
fn main() -> int {
    let first: int = (consume_empty (select_empty 0))
    let second: int = (consume_empty (select_empty 1))
    return (- (+ first second) 2)
}
""", check_direct=True, expected_opcode="AGG_PACK")

    def test_match_refuses_payload_as_named_record_in_either_order(self):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="match-payload-refusal-", dir=output))
        payload_arm = "Number(payload) => payload"
        record_arm = "Stop(_) => { { x: 9 } }"
        for label, first, second in (
            ("payload-first", payload_arm, record_arm),
            ("record-first", record_arm, payload_arm),
        ):
            source = work / f"{label}.nano"
            source.write_text(f"""struct Point {{ x: int }}
union Choice {{ Number {{ x: int }}, Stop {{}} }}
fn main() -> int {{
    let choice: Choice = Choice.Number {{ x: 7 }}
    let point: Point = (match choice {{
        {first}
        {second}
    }})
    return (- point.x 7)
}}
""")
            self.assert_refusal(work, label, source, diagnostic=r"\b(?:E0001|E0010|E001)\b")

    def test_incompatible_tuple_and_match_records_preserve_output(self):
        declarations = """struct Point { x: int }
struct Other { x: int }
struct Outer { child: Point }
union Choice { Like { value: Point } Unlike { value: Other } }
"""
        cases = (
            ("tuple-field", "let pair: (Other, int) = (Other { x: 7 }, 0)", "pair.0"),
            ("match-field", "", "(match 0 { 0 => { Other { x: 7 } } _ => { Other { x: 9 } } })"),
            ("later-match-arm", "", "(match 0 { 0 => { Point { x: 7 } } _ => { Other { x: 9 } } })"),
            ("inferred-match", "let selected = match 0 { 0 => { Point { x: 7 } } _ => { Other { x: 9 } } }",
             "selected"),
            ("payload-match", """let choice: Choice = Choice.Like { value: Point { x: 7 } }
    let selected = match choice { Like(payload) => payload.value Unlike(payload) => payload.value }
""", "selected"),
        )
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="derived-record-refusal-", dir=output))
        for label, setup, child in cases:
            source = work / f"{label}.nano"
            source.write_text(declarations + f"""fn main() -> int {{
    {setup}
    let bad: Outer = {{ child: {child} }}
    return (- bad.child.x 7)
}}
shadow main {{ assert (== (main) 0) }}
""")
            self.assert_refusal(work, label, source, diagnostic=r"\b(?:E0001|E0010|E001)\b")

    def test_conditional_declared_record_values(self):
        self.exercise("""struct Point { x: int }
struct Outer { inner: Point }

fn make_point() -> Point { return Point { x: 42 } }
shadow make_point { assert (== (make_point).x 42) }

fn choose_return(use_call: bool) -> Point {
    return (if use_call { (make_point) } else { { x: 41 } })
}
shadow choose_return {
    assert (== (choose_return true).x 42)
    assert (== (choose_return false).x 41)
}

fn choose_cond(flag: bool) -> Point {
    return (cond (flag { x: 10 }) (else { x: 20 }))
}
shadow choose_cond {
    assert (== (choose_cond true).x 10)
    assert (== (choose_cond false).x 20)
}

fn take(p: Point) -> int { return p.x }
shadow take { assert (== (take { x: 5 }) 5) }

fn apply(callback: fn(Point) -> int, flag: bool) -> int {
    return (callback (if flag { { x: 7 } } else { { x: 8 } }))
}
shadow apply {
    assert (== (apply take true) 7)
    assert (== (apply take false) 8)
}

fn early_exit(stop: bool) -> int {
    let point: Point = (if stop { return 99 } else { { x: 11 } })
    return point.x
}
shadow early_exit {
    assert (== (early_exit true) 99)
    assert (== (early_exit false) 11)
}

fn main() -> int {
    let mut point: Point = (if true { { x: 1 } } else { { x: 2 } })
    set point (if false { { x: 3 } } else { { x: 4 } })
    let outer: Outer = Outer { inner: (if true { { x: 9 } } else { { x: 10 } }) }
    let direct: int = (take (if false { { x: 5 } } else { { x: 6 } }))
    let nested: Point = (if true { (if false { { x: 12 } } else { { x: 13 } }) } else { { x: 14 } })
    assert (== point.x 4)
    assert (== outer.inner.x 9)
    assert (== direct 6)
    assert (== nested.x 13)
    assert (== (choose_return true).x 42)
    assert (== (choose_return false).x 41)
    assert (== (choose_cond true).x 10)
    assert (== (choose_cond false).x 20)
    assert (== (apply take true) 7)
    assert (== (early_exit true) 99)
    assert (== (early_exit false) 11)
    return 0
}
shadow main { assert (== (main) 0) }
""", check_direct=True, expected_opcodes=("AGG_PACK", "AGG_GET"))

    def test_imported_conditional_return_record(self):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="imported-if-return-", dir=output))
        (work / "lib.nano").write_text("""module witness_library
pub struct Function { value: int }
pub fn make() -> Function { return Function { value: 42 } }
shadow make { assert (== (make).value 42) }
""")
        source = work / "main.nano"
        source.write_text("""module witness_caller
module "lib.nano" as library
struct Function { value: int }

fn choose(use_call: bool) -> library.Function {
    return (if use_call { (library.make) } else { { value: 41 } })
}
shadow choose {
    assert (== (choose true).value 42)
    assert (== (choose false).value 41)
}
fn main() -> int {
    assert (== (choose true).value 42)
    assert (== (choose false).value 41)
    return 0
}
shadow main { assert (== (main) 0) }
""")
        self.exercise(None, source_path=source, check_direct=False, expected_opcodes=("AGG_PACK", "AGG_GET"))

        bad = work / "bad.nano"
        bad.write_text("""module witness_caller
module "lib.nano" as library
struct Function { value: int }

fn choose(use_call: bool) -> library.Function {
    return (if use_call { (library.make) } else { Function { value: 41 } })
}
fn main() -> int { return (- (choose false).value 41) }
""")
        self.assert_refusal(work, "imported-vs-local-if", bad, diagnostic=r"\b(?:E0001|E0010|E001)\b")

    def test_conditional_record_refusals_preserve_output(self):
        declarations = """struct Point { x: int }
struct Other { x: int }
struct Outer { inner: Point }
fn take(p: Point) -> int { return p.x }
"""
        cases = (
            ("return-wrong-named-arm", "fn choose(c: bool) -> Point { return (if c { Other { x: 1 } } else { { x: 2 } }) }\nfn main() -> int { return (choose false).x }"),
            ("return-wrong-field-type", "fn choose(c: bool) -> Point { return (if c { Point { x: 1 } } else { { x: true } }) }\nfn main() -> int { return (choose false).x }"),
            ("let-wrong-arm", "fn main() -> int { let p: Point = (if true { Other { x: 1 } } else { { x: 2 } }) return p.x }"),
            ("set-wrong-arm", "fn main() -> int { let mut p: Point = { x: 1 } set p (if true { Other { x: 2 } } else { { x: 3 } }) return p.x }"),
            ("direct-call-wrong-arm", "fn main() -> int { return (take (if true { Other { x: 1 } } else { { x: 2 } })) }"),
            ("indirect-call-wrong-arm", "fn main() -> int { let f: fn(Point) -> int = take return (f (if true { Other { x: 1 } } else { { x: 2 } })) }"),
            ("field-wrong-arm", "fn main() -> int { let o: Outer = Outer { inner: (if true { Other { x: 1 } } else { { x: 2 } }) } return o.inner.x }"),
        )
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="conditional-record-refusal-", dir=output))
        for label, body in cases:
            source = work / f"{label}.nano"
            source.write_text(declarations + body + "\n")
            self.assert_refusal(work, label, source, diagnostic=r"\b(?:E0001|E0010|E001)\b")


class CSeedAnonymousRecords(AnonymousRecordContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    scope = "I exercise both original C seeds."
    artifact_directory = "anonymous-records-c-seed"
    direct_seed = True
    refusal_routes = (("vm", compiler, ("--emit-nvm",)), ("native", BIN / "nanoc_c", ()))


class SourceAnonymousRecords(AnonymousRecordContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_ANONYMOUS_RECORD_COMPILER", BIN / "nanoc_stage2")).resolve()
    scope = "I exercise my source-built compiler through NanoVM and native execution."
    artifact_directory = "anonymous-records-" + compiler.name
    direct_seed = False
    refusal_routes = (("vm", compiler, ("--emit-nvm",)), ("native", compiler, ()))
