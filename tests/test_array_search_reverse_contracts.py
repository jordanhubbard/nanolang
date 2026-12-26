"""I preserve typed array reverse and first-match search through my NanoISA producers."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts


ORIGINAL = ROOT / "tests/test_array_search_reverse.nano"
ORIGINAL_SHA256 = "bb266a905a16ce6eb3e091d57f810703f4a1fbea696fa6be51a6fa95373866aa"


class ArraySearchReverseContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise
    direct_seed = False

    def test_unchanged_complete_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, source_path=ORIGINAL, check_direct=True, expected_opcode="ARR_SLICE")

    def test_float_bits_first_match_and_independent_storage(self):
        self.exercise("""fn main() -> int {
    let negative: float = (float_from_bits -9223372036854775808)
    let payload: float = (float_from_bits 9221120237041090626)
    let source: array<float> = [negative, payload, 2.0]
    let reversed = (array_reverse source)
    assert (!= source reversed)
    assert (== (at reversed 0) 2.0)
    assert (== (float_to_bits (at reversed 1)) 9221120237041090626)
    assert (== (float_to_bits (at reversed 2)) -9223372036854775808)
    assert (== (array_index_of source 0.0) 0)
    assert (== (array_index_of source payload) -1)
    assert (not (array_contains source payload))
    (array_set reversed 2 7.0)
    assert (== (float_to_bits (at source 0)) -9223372036854775808)
    assert (== (array_index_of ["same", "later", "same"] "same") 0)
    assert (array_contains ["café", "茶"] "茶")
    assert (== (array_index_of [true, false, true] true) 0)
    assert (not (array_contains [true] false))
    return 0
}
shadow main { assert (== (main) 0) }
""")

    def test_byte_elements_and_empty_storage(self):
        self.exercise("""fn main() -> int {
    let bytes: array<u8> = [255, 0]
    let reversed: array<u8> = (array_reverse bytes)
    assert (!= bytes reversed)
    assert (== (cast_int (at reversed 0)) 0)
    assert (== (cast_int (at reversed 1)) 255)
    assert (== (array_index_of bytes (at bytes 0)) 0)
    assert (array_contains bytes (at bytes 1))
    let empty: array<u8> = []
    let copied: array<u8> = (array_reverse empty)
    assert (== (array_length copied) 0)
    assert (!= empty copied)
    assert (== (array_index_of empty (at bytes 0)) -1)
    assert (not (array_contains empty (at bytes 1)))
    return 0
}
shadow main { assert (== (main) 0) }
""")

    def test_lexical_bindings_keep_their_signatures(self):
        self.exercise("""fn kept(value: int) -> int { return (+ value 1) }
shadow kept { assert (== (kept 2) 3) }
fn main() -> int {
    let array_reverse: fn(int) -> int = kept
    let array_contains: fn(int) -> int = kept
    let array_index_of: fn(int) -> int = kept
    assert (== (array_reverse 7) 8)
    assert (== (array_contains 8) 9)
    assert (== (array_index_of 9) 10)
    return 0
}
shadow main { assert (== (main) 0) }
""")

    def test_declared_bindings_keep_their_signatures(self):
        self.exercise("""fn array_reverse(value: int) -> int { return (+ value 1) }
shadow array_reverse { assert (== (array_reverse 4) 5) }
fn array_contains(value: int, other: int) -> int { return (+ value other) }
shadow array_contains { assert (== (array_contains 5 6) 11) }
fn array_index_of(value: int, other: int) -> int { return (- value other) }
shadow array_index_of { assert (== (array_index_of 8 3) 5) }
fn main() -> int {
    assert (== (array_reverse 7) 8)
    assert (== (array_contains 8 2) 10)
    assert (== (array_index_of 9 3) 6)
    return 0
}
shadow main { assert (== (main) 0) }
""")

    def test_wrong_operands_preserve_prior_output(self):
        expressions = (
            "(array_reverse)", "(array_reverse 1)", "(array_reverse [1] [2])",
            "(array_index_of [1])", "(array_index_of [1] true)",
            '(array_contains ["a"] 1)', "(array_contains [1.0] 1)",
            "(array_contains true false)", '(array_contains (array_reverse ["a"]) 1)',
        )
        declarations = [f"let result = {expression}" for expression in expressions]
        declarations.append('let result: array<int> = (array_reverse ["a"])')
        routes = [(self.compiler, ["--emit-nvm"])]
        if self.direct_seed:
            routes.append((BIN / "nanoc_c", []))
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        previous = b"I retain my prior array search program.\n"
        for declaration in declarations:
            for compiler, options in routes:
                with self.subTest(declaration=declaration, compiler=compiler.name):
                    work = Path(tempfile.mkdtemp(prefix=f"refuse-{compiler.name}-", dir=output))
                    source = work / "main.nano"
                    source.write_text(f"fn main() -> int {{\n    {declaration}\n    return 0\n}}\n")
                    product = work / "program"
                    product.write_bytes(previous)
                    result = self.command(work, "refuse", [compiler, source, *options, "-o", product],
                                          build=True, accepted=False)
                    self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
                    self.assertRegex(result.stdout + result.stderr, r"(?i)(type|operand|argument|arity)")
                    self.assertEqual(product.read_bytes(), previous)


class CSeedArraySearchReverseContracts(ArraySearchReverseContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    direct_seed = True
    artifact_directory = "array-search-reverse-cseed"
    scope = "I execute C-created NanoISA in NanoVM and sanitized native C, plus the original direct C route."


class SourceArraySearchReverseContracts(ArraySearchReverseContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_ARRAY_SEARCH_COMPILER", BIN / "nanoc_stage2")).resolve()
    artifact_directory = "array-search-reverse-source-" + compiler.name
    scope = "I execute self-hosted NanoISA in NanoVM and sanitized native C."
