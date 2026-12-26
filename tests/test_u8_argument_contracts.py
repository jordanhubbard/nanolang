"""I retain directed scalar call arguments and exact array storage."""
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts


WIDENING_HELPERS = """let mut trace: int = 0
fn note(value: u8, digit: int) -> u8 {
    set trace (+ (* trace 10) digit)
    return value
}
shadow note {
    set trace 0
    assert (== (note 255 7) 255)
    assert (== trace 7)
    set trace 0
}
fn take(left: int, right: int) -> int {
    return (- left right)
}
shadow take { assert (== (take 255 7) 248) }
fn add(left: int, right: int) -> int {
    return (+ left right)
}
shadow add { assert (== (add 255 7) 262) }
fn choose() -> fn(int, int) -> int {
    set trace (+ (* trace 10) 1)
    return take
}
shadow choose {
    set trace 0
    assert (== ((choose) 255 7) 248)
    assert (== trace 1)
    set trace 0
}
"""

QUALIFIED_IMPORT = 'module "tests/fixtures/u8_argument_provider.nano" as bytes\n'


class U8ArgumentContracts:
    direct_seed = False
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise

    def test_cast_int_and_once_only_operand_order(self):
        cases = (
            ("", "take", 248, 23),
            ("let take: fn(int, int) -> int = add", "take", 262, 23),
            ("", "(choose)", 248, 123),
        )
        for binding, callee, expected, trace in cases:
            with self.subTest(binding=binding, callee=callee):
                self.exercise(WIDENING_HELPERS + f"""fn main() -> int {{
    {binding}
    set trace 0
    let result: int = ({callee} (note 255 2) (note 7 3))
    assert (== result {expected})
    assert (== trace {trace})
    return 0
}}
shadow main {{ assert (== (main) 0) set trace 0 }}
""", expected_opcode="CAST_INT")

    def test_qualified_cast_int_and_once_only_operand_order(self):
        self.exercise(QUALIFIED_IMPORT + """let mut trace: int = 0
fn note(value: u8, digit: int) -> u8 {
    set trace (+ (* trace 10) digit)
    return value
}
shadow note {
    (note 255 7)
    assert (== trace 7)
    set trace 0
}
fn take(left: int, right: int) -> int { return (+ left right) }
shadow take { assert (== (take 255 7) 262) }
fn main() -> int {
    set trace 0
    let result: int = (bytes.take (note 255 2) (note 7 3))
    assert (== result 248)
    assert (== trace 23)
    return 0
}
shadow main { assert (== (main) 0) set trace 0 }
""", expected_opcode="CAST_INT")

    def test_forward_cast_int(self):
        self.exercise("""fn call_later(value: u8) -> int {
    let result: int = (later value)
    return result
}
shadow call_later { assert (== (call_later 255) 256) }
fn later(value: int) -> int { return (+ value 1) }
shadow later { assert (== (later 255) 256) }
fn main() -> int {
    assert (== (call_later 255) 256)
    return 0
}
shadow main { assert (== (main) 0) }
""", expected_opcode="CAST_INT")

    def test_qualified_callable_cast_int(self):
        self.exercise(QUALIFIED_IMPORT + """fn call_apply(value: u8) -> int {
    return (bytes.apply value 7)
}
shadow call_apply { assert (== (call_apply 255) 248) }
fn main() -> int {
    assert (== (call_apply 255) 248)
    return 0
}
shadow main { assert (== (main) 0) }
""", expected_opcode="CAST_INT")

    def test_typed_byte_element_caller(self):
        self.exercise("""fn push_u8(buffer: array<u8>, value: int) -> array<u8> {
    return (array_push buffer value)
}
shadow push_u8 {
    let bytes: array<u8> = [1]
    let result: array<u8> = (push_u8 bytes 255)
    assert (== (at result 1) 255)
}
fn copy(values: array<u8>) -> array<u8> {
    let mut result: array<u8> = []
    for value in values { set result (push_u8 result value) }
    return result
}
shadow copy {
    let bytes: array<u8> = [7, 255]
    let result: array<u8> = (copy bytes)
    assert (== (array_length result) 2)
    assert (== (at result 1) 255)
}
fn main() -> int {
    let bytes: array<u8> = [0, 7, 255]
    let result: array<u8> = (copy bytes)
    assert (== (array_length result) 3)
    assert (== (at result 0) 0)
    assert (== (at result 1) 7)
    assert (== (at result 2) 255)
    return 0
}
shadow main { assert (== (main) 0) }
""", expected_opcode="CAST_INT")

    def test_cast_u8_at_existing_byte_destinations(self):
        self.exercise(QUALIFIED_IMPORT + """fn keep(value: u8) -> u8 { return value }
shadow keep { assert (== (keep 255) 255) }
fn choose() -> fn(u8) -> u8 { return keep }
shadow choose { assert (== ((choose) 255) 255) }
fn main() -> int {
    let call: fn(u8) -> u8 = keep
    assert (== (keep (+ 255 2)) 1)
    assert (== (call (- 0 1)) 255)
    assert (== ((choose) (+ 255 2)) 1)
    assert (== (bytes.keep (+ 255 2)) 1)
    return 0
}
shadow main { assert (== (main) 0) }
""", expected_opcode="CAST_U8")

    def check_refusal(self, declarations, body, label, diagnostic, *, foreign_module=None):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=label + "-", dir=output))
        if foreign_module is not None:
            (work / "foreign.nano").write_text(foreign_module)
        source, product = work / "refused.nano", work / "program.nvm"
        source.write_text(declarations + "\nfn main() -> int { " + body + " }\n")
        previous = b"I retain my prior program.\n"
        product.write_bytes(previous)
        result = self.command(work, "refuse",
                              [self.compiler, source, "--emit-nvm", "-o", product],
                              build=True, accepted=False)
        self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout + result.stderr, diagnostic)
        self.assertEqual(product.read_bytes(), previous)

    def test_wrong_scalar_and_array_storage_preserve_output(self):
        mismatch = r"\bE0010?\b"
        for bound in (False, True):
            call = "call" if bound else "take"
            binding = "let call: fn(int) -> int = take " if bound else ""
            for argument in ("true", '"wrong"', "[7]"):
                with self.subTest(argument=argument, bound=bound):
                    self.check_refusal("fn take(value: int) -> int { return value }",
                                       f"{binding}return ({call} {argument})",
                                       "wrong-scalar", mismatch)
            binding = "let call: fn(array<int>) -> int = take " if bound else ""
            with self.subTest(bound=bound):
                self.check_refusal("fn take(values: array<int>) -> int { return (array_length values) }",
                                   f"{binding}let bytes: array<u8> = [7] return ({call} bytes)",
                                   "wrong-storage", mismatch)
        for argument in ("true", '"wrong"', "[7]"):
            with self.subTest(argument=argument, qualified=True):
                self.check_refusal(QUALIFIED_IMPORT, f"return (bytes.take {argument} 7)",
                                   "qualified-wrong-scalar", mismatch)
        self.check_refusal(QUALIFIED_IMPORT,
                           "let values: array<u8> = [7] return (bytes.count values)",
                           "qualified-wrong-storage", mismatch)
        self.check_refusal("fn keep(value: u8) -> u8 { return value }",
                           "let call: fn(u8) -> u8 = keep let byte_value: u8 = (call 256) return 0",
                           "byte-literal-overflow", r"E0010|I require a byte literal from 0 through 255")
        self.check_refusal(QUALIFIED_IMPORT, "let byte_value: u8 = (bytes.keep 256) return 0",
                           "qualified-byte-literal-overflow",
                           r"E0010?|I require a byte literal from 0 through 255")


class CSeedU8Arguments(U8ArgumentContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    scope = "I emit typed arguments through my C bytecode seed."
    artifact_directory = "u8-arguments-c-seed"


class SourceU8Arguments(U8ArgumentContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_U8_ARGUMENT_COMPILER", BIN / "nanoc_stage2")).resolve()
    scope = "I emit typed arguments through my NanoLang compiler."
    artifact_directory = "u8-arguments-" + compiler.name

    def test_foreign_guard_preserves_output(self):
        self.check_refusal("extern fn take(value: int) -> int",
                           "let byte_value: u8 = 255 unsafe { return (take byte_value) } return 0",
                           "foreign-argument", r"E0010")
        self.check_refusal('module "foreign.nano" as host',
                           "let byte_value: u8 = 255 unsafe { return (host.take byte_value) } return 0",
                           "qualified-foreign-argument", r"E0010",
                           foreign_module="module foreign_provider\npub extern fn take(value: int) -> int\n")
