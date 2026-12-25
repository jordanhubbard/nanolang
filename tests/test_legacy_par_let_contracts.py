"""I keep legacy par-let body effects, result discards, and binding scope."""

import hashlib
import os
from pathlib import Path
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts


ORIGINAL = ROOT / "tests/test_par_let.nano"
ORIGINAL_SHA256 = "8a30dd1c936d4ead48e1cdf9151b74f316d162c6ed08dc11b0226006283c5797"
ORIGINAL_OUTPUT = "3\n55\n42\n20\npar-let tests PASSED\n"


class LegacyParLetContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise
    refuse = OrPatternContracts.refuse
    direct_seed = False

    def test_original_complete_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, ORIGINAL_OUTPUT, source_path=ORIGINAL,
                      check_direct=True, expected_opcode="PRINTLN")

    def test_void_and_value_bodies_preserve_order_and_scope(self):
        self.exercise("""let mut trace: int = 0
fn note(value: int) -> int {
    set trace (+ (* trace 10) value)
    return value
}
shadow note {
    set trace 0
    assert (== (note 7) 7)
    assert (== trace 7)
}
fn finish(value: int) -> void {
    (note value)
}
shadow finish {
    set trace 0
    (finish 7)
    assert (== trace 7)
}
fn main() -> int {
    set trace 0
    par-let first=(note 2) second=(note 3) in (finish first)
    assert (== (+ first second) 5)
    assert (== trace 232)
    par-let third=4 fourth=5 in (note (+ third fourth))
    assert (== (+ third fourth) 9)
    par-let left=6 right=7 in (print left)
    par-let last=8 end=9 in (println last)
    assert (== (+ left right) 13)
    assert (== (+ last end) 17)
    assert (== trace 2329)
    return 0
}
shadow main { assert (== (main) 0) }
""", "68\n", check_direct=True)

    def test_bound_println_result_is_dropped_once(self):
        self.exercise("""let mut calls: int = 0
fn value(number: int) -> int {
    set calls (+ calls 1)
    return (+ number 100)
}
shadow value {
    set calls 0
    assert (== (value 7) 107)
    assert (== calls 1)
}
fn main() -> int {
    set calls 0
    let println: fn(int)->int = value
    par-let left=7 right=9 in (println left)
    assert (== calls 1)
    assert (== (+ left right) 16)
    return 0
}
shadow main { assert (== (main) 0) }
""", check_direct=True)

    def test_sibling_dependency_preserves_prior_output(self):
        source = """fn main() -> int {
    let right: int = 99
    par-let left=right right=8 in (println left)
    return 0
}
shadow main { assert true }
"""
        self.refuse("dependent-sibling", source)
        if self.direct_seed:
            self.refuse("dependent-sibling-direct", source, direct=True)


class CSeedLegacyParLetContracts(LegacyParLetContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    direct_seed = True
    artifact_directory = "legacy-par-let-cseed"
    scope = "I execute both C seed routes and sanitized AOT from the C-produced module."


class SourceLegacyParLetContracts(LegacyParLetContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_PAR_LET_COMPILER", BIN / "nanoc_match_or_source")).resolve()
    artifact_directory = "legacy-par-let-" + compiler.name
    scope = "I execute source-created NanoISA and sanitized native C AOT."
