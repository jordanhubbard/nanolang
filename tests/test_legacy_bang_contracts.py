"""I retain my standalone bang spelling through the original producer routes."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts


ORIGINAL = ROOT / "tests/test_symbol_scoping.nano"
ORIGINAL_SHA256 = "9091092184e01a76b209e430e8d8be952f91a4be14fe864b3a30988eb9c64a3c"


class BangContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise
    direct_seed = False

    def test_unchanged_scoping_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, "symbol scoping tests passed\n", source_path=ORIGINAL, check_direct=True)

    def test_unary_spellings_and_inequality(self):
        self.exercise("""let mut calls: int = 0

fn mark(value: bool) -> bool {
    set calls (+ calls 1)
    return value
}
shadow mark {
    set calls 0
    assert (mark true)
    assert (== calls 1)
}

fn main() -> int {
    set calls 0
    let bare_keyword: bool = not true
    assert (== bare_keyword false)
    assert (!false)
    assert (== (! true) (not true))
    assert (== (not false) true)
    assert (== (!(mark true)) false)
    assert (== calls 1)
    assert (== (!(!(mark false))) false)
    assert (== calls 2)
    assert (!= 7 8)
    assert (!(!= 7 7))
    return 0
}
shadow main { assert (== (main) 0) }
""", check_direct=True, expected_opcode="BOOL_NOT")

    def test_wrong_operands_and_malformed_calls_preserve_prior_output(self):
        routes = [(self.compiler, ["--emit-nvm"])]
        routes.append((BIN / "nanoc_c" if self.direct_seed else self.compiler, []))
        cases = (
            ("(! 1)", r"(?i)bool"),
            ("!1", r"(?i)bool"),
            ('(! "wrong")', r"(?i)bool"),
            ("!(+ 1 2)", r"(?i)bool"),
            ("(!)", r"(?i)(parse|expected|unexpected|argument|arity)"),
            ("(! true false)", r"(?i)(parse|expected|unexpected|argument|arity)"),
        )
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        previous = b"I retain my prior program.\n"
        for expression, diagnostic in cases:
            for compiler, options in routes:
                with self.subTest(expression=expression, compiler=compiler.name, options=options):
                    work = Path(tempfile.mkdtemp(prefix="refusal-", dir=output))
                    source = work / "main.nano"
                    source.write_text(f"fn main() -> int {{\n    assert {expression}\n    return 0\n}}\n")
                    product = work / "program"
                    product.write_bytes(previous)
                    result = self.command(
                        work, "refuse", [compiler, source, *options, "-o", product],
                        build=True, accepted=False,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertRegex(result.stdout + result.stderr, diagnostic)
                    self.assertEqual(product.read_bytes(), previous)


class CSeedBangContracts(BangContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    direct_seed = True
    artifact_directory = "bang-cseed"
    scope = "I execute C-created NanoISA in NanoVM and native C, and run the native C seed."


class SourceBangContracts(BangContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_BANG_COMPILER", BIN / "nanoc_match_or_source")).resolve()
    artifact_directory = "bang-source-" + compiler.name
    scope = "I execute source-created NanoISA in NanoVM and sanitized native C."

    def test_default_native_emission_of_scoping_fixture(self):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="original-native-", dir=output))
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        product = work / "scoping"
        self.command(work, "build", [self.compiler, ORIGINAL, "-o", product], build=True)
        self.assertEqual(self.command(work, "run", [product]).stdout, "symbol scoping tests passed\n")
