"""I preserve my existing bare byte alias through checking and execution."""
import hashlib
import os
from pathlib import Path
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts


class ByteAliasRoutes:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise
    refuse = OrPatternContracts.refuse
    direct_seed = False


class SourceByteAlias(ByteAliasRoutes, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_BYTE_ALIAS_COMPILER", BIN / "nanoc_match_or_source")).resolve()
    scope = "I check the bare byte alias through my NanoLang source frontend."
    artifact_directory = "source-byte-alias-" + compiler.name

    def test_alias_arguments_returns_arrays_and_computed_narrowing(self):
        self.exercise("""fn keep(value: byte) -> byte { return value }
shadow keep { assert (== (keep 255) 255) }

fn main() -> int {
    let octet: byte = 255
    let callback: fn(u8) -> u8 = keep
    let result: byte = (callback octet)
    assert (== result 255)
    let values: array<byte> = [0, 7, 255]
    let canonical: array<u8> = values
    assert (== (at canonical 2) 255)
    let computed: byte = (+ 255 2)
    assert (== computed 1)
    return 0
}
shadow main { assert (== (main) 0) }
""", expected_opcode="ARR_LITERAL")

    def test_alias_refuses_wrong_values_and_preserves_prior_output(self):
        cases = {
            "bool": "let value: byte = true",
            "string": 'let value: byte = "wrong"',
            "literal": "let value: byte = 256",
            "storage": "let values: array<int> = [7] let octets: array<byte> = values",
        }
        for name, declarations in cases.items():
            with self.subTest(name=name):
                self.refuse(name, f"fn main() -> int {{ {declarations} return 0 }}")


class CSeedByteFixture(ByteAliasRoutes, unittest.TestCase):
    compiler = BIN / "nano_virt"
    scope = "I retain both original C routes for my unchanged byte fixture."
    artifact_directory = "c-seed-byte-fixture"
    direct_seed = True

    def test_unchanged_complete_u8_fixture(self):
        source = ROOT / "tests/test_u8_basic.nano"
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                         "54c5a303620dc539728d860491f325d3b9ce123fe8ef45c58df443887000d629")
        self.exercise(None, source_path=source, check_direct=True)
