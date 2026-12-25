"""#1105: I keep checked U8/INT scalar arithmetic promotion in my source NanoISA emitter.

I exercise the self-hosted emitter (bin/nanoisa_emit, built from
src_nano/compiler/nanoisa_codegen.nano) and the C nano_virt route on the same
sources, then verify, run in NanoVM and run as sanitized native C through nvm2c.

Set NANOISA_EMIT_BASELINE to an emitter built from the unfixed source to
retain the original refusal; without it I skip only that retention method.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/test_u8_basic.nano"
EMITTER = Path(os.environ.get("NANOISA_EMIT", ROOT / "bin/nanoisa_emit"))
BASELINE = os.environ.get("NANOISA_EMIT_BASELINE", "")
ORIGINAL_REFUSAL = "I require the declared byte value type"

ARITHMETIC = '''let mut trace: int = 0
fn note(value: u8, digit: int) -> u8 { set trace (+ (* trace 10) digit) return value }
shadow note { let old: int = trace set trace 0 assert (== (note 255 7) 255) assert (== trace 7) set trace old }
fn main() -> int {
    let left: u8 = 250
    let right: u8 = 7
    let sum: int = (+ left right)
    assert (== sum 257)
    assert (== (+ left 2) 252)
    assert (== (+ 2 left) 252)
    assert (== (- left right) 243)
    assert (== (- 255 right) 248)
    assert (== (- 2 right) -5)
    assert (== (* left right) 1750)
    assert (== (/ left right) 35)
    assert (== (% left right) 5)
    assert (< right left)
    let narrowed: u8 = (+ left right)
    assert (== narrowed 1)
    let negative: u8 = (- right left)
    assert (== negative 13)
    set trace 0
    let once: int = (+ (note 250 1) (note 7 2))
    assert (== once 257)
    assert (== trace 12)
    set trace 0
    let reversed: int = (- (note 7 3) (note 250 4))
    assert (== reversed -243)
    assert (== trace 34)
    return 0
}
shadow main { let old: int = trace assert (== (main) 0) set trace old }
'''

REFUSED = {
    "bool": "fn main()->int{let value:u8=7 let result:int=(+ value true) return result}\nshadow main{assert (== (main) 0)}\n",
    "string": "fn main()->int{let value:u8=7 let result:int=(+ value \"wrong\") return result}\nshadow main{assert (== (main) 0)}\n",
    "float": "fn main()->int{let value:u8=7 let result:int=(+ value 1.5) return result}\nshadow main{assert (== (main) 0)}\n",
    "array": "fn main()->int{let value:u8=7 let result:int=(+ value [7]) return result}\nshadow main{assert (== (main) 0)}\n",
    "unary": "fn main()->int{let value:u8=7 let result:int=(- value) return result}\nshadow main{assert (== (main) 0)}\n",
    "literal": "fn main()->int{let value:u8=256 return 0}\nshadow main{assert (== (main) 0)}\n",
}


def whole_fixture_program():
    """I run the unchanged fixture shadow body verbatim from an ordinary main."""
    text = FIXTURE.read_text()
    start = text.index("shadow main {") + len("shadow main {")
    body = text[start:].rstrip()
    assert body.endswith("}")
    return ("fn fixture_body() -> int {" + body[:-1] + "    return 0\n}\n"
            "shadow fixture_body { assert (== (fixture_body) 0) }\n"
            "fn main() -> int { return (fixture_body) }\n"
            "shadow main { assert (== (main) 0) }\n")


def fixture_scalar_program():
    """I keep the fixture through its last assertion before dynamic array_pop (#1096)."""
    head, tail = whole_fixture_program().split("    let v: u8 = (array_pop arr)", 1)
    return head + "    return 0\n}" + tail.split("    return 0\n}", 1)[1]


class U8ScalarArithmeticSource(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="nano-u8-arith-"))

    def run_tool(self, *args, expected=0):
        args = [str(arg) for arg in args]
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=240)
        if expected is not None:
            self.assertEqual(result.returncode, expected, f"{args!r}\n{result.stdout}\n{result.stderr}")
        return result

    def emit(self, emitter, source, module, expected=0):
        return self.run_tool(emitter, source, "--emit-nvm", "-o", module, expected=expected)

    def execute(self, label, source_text, opcodes=()):
        source = self.work / f"{label}.nano"
        source.write_text(source_text)
        for emitter in (EMITTER, ROOT / "bin/nano_virt"):
            with self.subTest(emitter=emitter.name):
                module = self.work / f"{label}-{emitter.name}.nvm"
                self.emit(emitter, source, module)
                self.run_tool(ROOT / "bin/nano_vm", "--verify-only", module)
                self.run_tool(ROOT / "bin/nano_vm", module)
                assembly = self.run_tool(ROOT / "bin/nanoisa", "dump", module).stdout
                for opcode in opcodes:
                    self.assertIn(opcode, assembly)
                generated = self.work / f"{label}-{emitter.name}.c"
                native = self.work / f"{label}-{emitter.name}-native"
                self.run_tool(ROOT / "bin/nvm2c", module, "-o", generated)
                self.run_tool(os.environ.get("CC", "cc"), "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror",
                              "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                              generated, "-lm", "-o", native)
                self.run_tool(native)
        return source

    def test_scalar_arithmetic_both_orders_once_and_narrowing(self):
        self.execute("arithmetic", ARITHMETIC, opcodes=("CAST_INT", "I64_ADD", "I64_SUB", "CAST_U8"))

    def test_wrong_expectation_fails_at_runtime(self):
        # I keep the runtime assertions meaningful: a false U8 sum must fail in VM and native.
        wrong = ARITHMETIC.replace("assert (== sum 257)", "assert (== sum 1)")
        self.assertNotEqual(wrong, ARITHMETIC)
        source = self.work / "wrong.nano"
        source.write_text(wrong)
        module = self.work / "wrong.nvm"
        self.emit(EMITTER, source, module)
        self.assertNotEqual(self.run_tool(ROOT / "bin/nano_vm", module, expected=None).returncode, 0)
        generated, native = self.work / "wrong.c", self.work / "wrong-native"
        self.run_tool(ROOT / "bin/nvm2c", module, "-o", generated)
        self.run_tool(os.environ.get("CC", "cc"), "-std=c11", "-O1", generated, "-lm", "-o", native)
        self.assertNotEqual(self.run_tool(native, expected=None).returncode, 0)

    def test_other_operand_types_unary_and_literal_range_still_refuse(self):
        for label, text in REFUSED.items():
            with self.subTest(case=label):
                source = self.work / f"refused-{label}.nano"
                source.write_text(text)
                module = self.work / f"refused-{label}.nvm"
                prior = b"prior output\n"
                module.write_bytes(prior)
                result = self.emit(EMITTER, source, module, expected=None)
                self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
                # The bool operand is refused by assembler verification, before publication.
                self.assertRegex(result.stdout + result.stderr,
                                 r"I refused that program|failed verification: .*expects int but the operand is bool")
                self.assertEqual(module.read_bytes(), prior)
                if label == "literal":
                    self.assertIn("I require a byte literal from 0 through 255", result.stdout)
                if label == "string":
                    self.assertIn("I require two string operands for this string operation.", result.stdout)

    def test_whole_fixture_clears_scalar_arithmetic(self):
        # I execute the arithmetic, bare byte and array storage assertions on both routes.
        prefix = fixture_scalar_program()
        self.assertIn("let c: u8 = (+ b 1)", prefix)
        self.assertIn("let d: byte = 7", prefix)
        self.execute("fixture-scalar", prefix, opcodes=("CAST_INT", "I64_ADD", "CAST_U8"))

        source = self.work / "whole.nano"
        source.write_text(whole_fixture_program())
        module = self.work / "whole.nvm"
        prior = b"prior output\n"
        module.write_bytes(prior)
        result = self.emit(EMITTER, source, module, expected=None)
        output = result.stdout + result.stderr
        if result.returncode == 0:
            self.run_tool(ROOT / "bin/nano_vm", "--verify-only", module)
            self.run_tool(ROOT / "bin/nano_vm", module)
        else:
            # I reach dynamic array_pop (#1096) only after the passing prefix above.
            # The older arithmetic refusal and this tail refusal share the diagnostic.
            self.assertEqual(result.returncode, 1, output)
            self.assertEqual(output, f"I refused that program: {ORIGINAL_REFUSAL}\n")
            self.assertEqual(module.read_bytes(), prior)

    @unittest.skipUnless(BASELINE, "set NANOISA_EMIT_BASELINE to retain the original refusal")
    def test_baseline_emitter_retains_original_refusal(self):
        # I keep a canonical prefix for the historical emitter, which predates #1102.
        scalar = fixture_scalar_program().replace("let d: byte = 7", "let d: u8 = 7")
        for label, text in (("whole", whole_fixture_program()), ("scalar", scalar)):
            source = self.work / f"base-{label}.nano"
            source.write_text(text)
            result = self.run_tool(BASELINE, source, "--emit-nvm", "-o", self.work / f"base-{label}.nvm", expected=1)
            self.assertIn(ORIGINAL_REFUSAL, result.stdout + result.stderr)
        arithmetic = self.work / "arithmetic.nano"
        arithmetic.write_text(ARITHMETIC)
        result = self.run_tool(BASELINE, arithmetic, "--emit-nvm", "-o", self.work / "base-a.nvm", expected=1)
        self.assertIn(ORIGINAL_REFUSAL, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
