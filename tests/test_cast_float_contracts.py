"""I retain my whole original casting fixture and existing conversion semantics."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts


ORIGINAL = ROOT / "tests/test_casting.nano"
ORIGINAL_SHA256 = "fa9c31667314f0c9fd50b613753932ce4830b2016fa0b78e26d9d78fc09ef651"
EXPECTED = (
    "=== Type Casting Tests ===\n\ncast_int(3.7) = 3\n"
    "cast_float(42) = 42.0\ncast_bool(0) = false\ncast_bool(42) = true\n"
    "cast_string(42) = 42\ncast_string(true) = true\n\n✅ All casting tests passed!\n"
)


class CastFloatContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise
    direct_seed = False
    native_expected = EXPECTED

    def workspace(self, label):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=label + "-", dir=output))

    def test_original_complete_casting_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, EXPECTED, source_path=ORIGINAL, expected_opcode="CAST_FLOAT")

    def test_original_native_driver(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        work = self.workspace("original-native")
        product = work / "original-native"
        self.command(work, "build-native", [self.native_compiler, ORIGINAL, "-o", product], build=True)
        self.assertEqual(self.command(work, "run-native", [product]).stdout, self.native_expected)

    def test_existing_scalar_bits_fallback_and_once_only_operand(self):
        self.exercise('''let mut trace:int=0
fn next()->int{set trace (+ trace 1) return 42}
shadow next{let old:int=trace set trace 0 assert (== (next) 42) assert (== trace 1) set trace old}
fn main()->int{
 set trace 0
 let converted:float=(cast_float (next))
 assert (== trace 1)
 assert (== (float_to_bits converted) 4631107791820423168)
 assert (== (float_to_bits (cast_float true)) 4607182418800017408)
 assert (== (float_to_bits (cast_float false)) 0)
 assert (== (float_to_bits (cast_float "2.5tail")) 4612811918334230528)
 assert (== (float_to_bits (cast_float "invalid")) 0)
 let bytes:array<u8> = [255]
 assert (== (float_to_bits (cast_float (at bytes 0))) 4643176031446892544)
 let signed_zero:float=(float_from_bits -9223372036854775808)
 let quiet:float=(float_from_bits 9221120237041090626)
 let signaling:float=(float_from_bits 9218868437227405313)
 assert (== (float_to_bits (cast_float signed_zero)) -9223372036854775808)
 assert (== (float_to_bits (cast_float quiet)) 9221120237041090626)
 assert (== (float_to_bits (cast_float signaling)) 9218868437227405313)
 let values:array<int> = [9]
 assert (== (float_to_bits (cast_float values)) 0)
 assert (== (array_length values) 1)
 assert (== (at values 0) 9)
 return 0
}
shadow main{let old:int=trace assert (== (main) 0) set trace old}
''', expected_opcode="CAST_FLOAT")

    def test_lexical_binding_keeps_its_signature(self):
        self.exercise('''fn word(value:int)->string{return "kept"}
shadow word{assert (== (word 7) "kept")}
fn main()->int{
 let cast_float:fn(int)->string=word
 assert (== (cast_float 7) "kept")
 return 0
}
shadow main{assert (== (main) 0)}
''')

    def test_wrong_arity_preserves_prior_output(self):
        routes = [(self.compiler, ["--emit-nvm"]), (self.native_compiler, [])]
        for compiler, flags in routes:
            for expression in ["(cast_float)", "(cast_float 1 2)"]:
                with self.subTest(compiler=compiler.name, flags=flags, expression=expression):
                    work = self.workspace("wrong-arity")
                    path, product = work / "main.nano", work / "prior-output"
                    path.write_text("fn main()->int{let result:float=" + expression + " return 0}")
                    previous = b"I keep my prior casting output.\n"
                    product.write_bytes(previous)
                    result = self.command(work, "refuse", [compiler, path, *flags, "-o", product],
                                          build=True, accepted=False)
                    self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
                    self.assertRegex(result.stdout + result.stderr, r"cast_float.*argument|argument.*cast_float")
                    self.assertEqual(product.read_bytes(), previous)


class CSeedCastFloatContracts(CastFloatContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    native_compiler = BIN / "nanoc_c"
    native_expected = EXPECTED.replace("cast_float(42) = 42.0\n", "cast_float(42) = 42\n")
    artifact_directory = "cast-float-cseed"
    scope = "I execute my C frontend's verified NanoISA and sanitized native products."


class SourceCastFloatContracts(CastFloatContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_CAST_FLOAT_COMPILER", BIN / "nanoc_match_or_source")).resolve()
    native_compiler = compiler
    artifact_directory = "cast-float-" + compiler.name
    scope = "I execute my Nano frontend's verified NanoISA and sanitized native products."
