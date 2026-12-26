"""I preserve my existing uppercase condition and statement-block distinction."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts

ORIGINAL = ROOT / "tests/test_top_level_constants.nano"

ORIGINAL_STDOUT = (
    '=== Testing Top-Level Constants ===\n\nPI = 3.14159\nMAX_SCORE = 100\n'
    'GAME_TITLE = Nanolang Game\nDEBUG_MODE = false\n\n'
    'Circle area (radius=10): 314.159\n\n✅ All top-level constant tests passed!\n'
)


class UppercaseConditionContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise

    def test_original_complete_top_level_constants_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
                         "a5d77f48640dab2b75ab7f716db9f43fbf7bcdf3c9e25c702f6381db848f538a")
        self.exercise(None, ORIGINAL_STDOUT, source_path=ORIGINAL, check_direct=True)

    def test_each_existing_statement_head_keeps_identifier_condition(self):
        self.exercise('''fn choose(FLAG:bool)->int{if FLAG {return 7} else {return 2}}
shadow choose{assert (== (choose true) 7) assert (== (choose false) 2)}
fn local(FLAG:bool)->int{if FLAG {let value:int=8 return value} return 2}
shadow local{assert (== (local true) 8) assert (== (local false) 2)}
fn nested(FLAG:bool)->int{if FLAG {if true {return 9}} return 2}
shadow nested{assert (== (nested true) 9) assert (== (nested false) 2)}
fn loop_while(FLAG:bool)->int{let mut value:int=0 if FLAG {while (< value 3) {set value (+ value 1)}} return value}
shadow loop_while{assert (== (loop_while true) 3) assert (== (loop_while false) 0)}
fn loop_for(FLAG:bool)->int{let mut value:int=0 if FLAG {for index in (range 0 4) {set value (+ value 1)}} return value}
shadow loop_for{assert (== (loop_for true) 4) assert (== (loop_for false) 0)}
struct Flags { ENABLED: bool }
fn qualified(flag: bool) -> int {
 let flags: Flags = Flags { ENABLED: flag }
 if flags.ENABLED { return 7 }
 return 2
}
shadow qualified { assert (== (qualified true) 7) assert (== (qualified false) 2) }
fn main()->int{
 assert (== (choose true) 7) assert (== (choose false) 2)
 assert (== (local true) 8) assert (== (local false) 2)
 assert (== (nested true) 9) assert (== (nested false) 2)
 assert (== (loop_while true) 3) assert (== (loop_while false) 0)
 assert (== (loop_for true) 4) assert (== (loop_for false) 0)
 assert (== (qualified true) 7) assert (== (qualified false) 2)
 return 0
}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_named_qualified_and_empty_record_literals(self):
        self.exercise("""module "tests/fixtures/qualified_record_provider.nano" as vectors
struct Point { value: int }
struct Empty {}
fn main() -> int {
    let point: Point = Point { value: 7 }
    let vector: vectors.Vector2D = vectors.Vector2D { x: 3.0, y: 4.0 }
    let empty: Empty = Empty {}
    assert (== point.value 7)
    assert (== vector.x 3.0)
    assert (== vector.y 4.0)
    return 0
}
""", check_direct=True)

    def test_malformed_literal_and_conditions_preserve_prior_output(self):
        cases = (
            ("statement-head", "struct Point { value: int } "
             "fn main() -> int { let point: Point = Point { return 1 } return 0 }",
             r"I cannot find (?:a variable named `Point`|this name in the current scope: Point)"),
            ("missing-colon", "struct Point { value: int } "
             "fn main() -> int { let point: Point = Point { value 1 } return 0 }",
             r"Expected ':' after field name|unexpected token '1'"),
            ("malformed-block", "fn main() -> int { let FLAG: bool = true if FLAG { let } return 0 }",
             r"Expected variable name|unexpected token ''"),
            ("wrong-condition-type", "fn main() -> int { let FLAG: int = 1 if FLAG { return 1 } return 0 }",
             r"[Ii]f condition must be (?:a )?bool"),
        )
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="refusal-", dir=output))
        previous = b"I retain my previous program.\n"
        for label, source, diagnostic in cases:
            path = work / f"{label}.nano"
            path.write_text(source + "\n")
            for route, compiler, options in self.refusal_routes:
                with self.subTest(case=label, route=route):
                    product = work / f"{label}-{route}.prior"
                    product.write_bytes(previous)
                    result = self.command(work, f"{label}-{route}",
                                          [compiler, path, *options, "-o", product],
                                          build=True, accepted=False)
                    self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(product.read_bytes(), previous)
                    self.assertRegex(result.stdout + result.stderr, diagnostic)


class CSeedUppercaseConditions(UppercaseConditionContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    scope = "I exercise my original C seed routes."
    artifact_directory = "uppercase-conditions-seed"
    direct_seed = True
    refusal_routes = (("vm", compiler, ("--emit-nvm",)), ("native", BIN / "nanoc_c", ()))


class SourceUppercaseConditions(UppercaseConditionContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_UPPERCASE_COMPILER", BIN / "nanoc_match_or_source")).resolve()
    scope = "I exercise my source-built compiler through NanoVM and sanitized native execution."
    artifact_directory = "uppercase-conditions-" + compiler.name
    direct_seed = False
    refusal_routes = (("vm", compiler, ("--emit-nvm",)), ("native", compiler, ()))

    def test_original_fixture_native_driver(self):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="direct-native-", dir=output))
        product = work / "original-native"
        self.command(work, "build", [self.compiler, ORIGINAL, "-o", product], build=True)
        result = self.command(work, "run", [product])
        self.assertEqual(result.stdout, ORIGINAL_STDOUT)
