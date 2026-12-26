"""I execute typed array arithmetic through my source, VM and sanitized native routes."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from tests import test_aggregate_binary64_policy as policy
from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts

ORIGINAL = ROOT / "tests/test_array_operators.nano"
ORIGINAL_SHA256 = "dab73c6a00525ff4f17e0bfe4d2d3510a438572827145ecd583320e48185b638"
ARRAY_OPCODES = ("ARRAY_ADD", "ARRAY_SUB", "ARRAY_MUL", "ARRAY_DIV")


class ArrayArithmeticContracts:
    command = OrPatternContracts.command

    def workspace(self, label):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=label + "-", dir=output))

    def exercise(self, source, expected="", **kwargs):
        return OrPatternContracts.exercise(self, source, expected,
            native_flags=("-ffp-contract=off", "-fno-fast-math"), **kwargs)

    def test_original_complete_array_operators(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, "PASSED\n", source_path=ORIGINAL, check_direct=True,
                      expected_opcodes=ARRAY_OPCODES)

    def test_original_fixed_bit_oracle(self):
        self.exercise(policy.arithmetic_source(),
                      expected_opcodes=ARRAY_OPCODES)

    def test_original_order_alias_growth_and_empty_neighbors(self):
        self.exercise(policy.ORDER, expected_opcodes=('ARRAY_SUB', 'ARRAY_DIV'))

    def test_inferred_results_keep_their_exact_element_kind(self):
        self.exercise('''fn main() -> int {
    let ints = (+ (+ [1] 2) [4])
    let floats = (/ (/ [8.0] 2.0) 2.0)
    let words = (+ (+ "a" ["b"]) "c")
    assert (== (at ints 0) 7)
    assert (== (float_to_bits (at floats 0)) 4611686018427387904)
    assert (== (at words 0) "abc")
    return 0
}
shadow main { assert (== (main) 0) }
''', expected_opcodes=('ARRAY_ADD', 'ARRAY_DIV'))

    def test_integer_wrap_total_division_and_shorter_lengths(self):
        self.exercise('''fn main()->int{
 let high:array<int> = [9223372036854775807]
 let low:array<int> = [-9223372036854775808]
 let added:array<int> = (+ high 1)
 let subtracted:array<int> = (- low 1)
 let multiplied:array<int> = (* high 2)
 let divided:array<int> = (/ low -1)
 let zero:array<int> = (/ low 0)
 assert (== (at added 0) -9223372036854775808)
 assert (== (at subtracted 0) 9223372036854775807)
 assert (== (at multiplied 0) -2)
 assert (== (at divided 0) -9223372036854775808)
 assert (== (at zero 0) 0)
 assert (== (at high 0) 9223372036854775807)
 assert (== (at low 0) -9223372036854775808)
 assert (!= high added)
 let shorter:array<int> = (+ [1,2,3] [10])
 assert (== (array_length shorter) 1)
 assert (== (at shorter 0) 11)
 let left:array<int> = (- 10 [2,3])
 assert (== (at left 0) 8)
 assert (== (at left 1) 7)
 return 0
}
shadow main{assert (== (main) 0)}
''', expected_opcodes=ARRAY_OPCODES)

    def test_typed_empty_results_keep_independent_storage(self):
        self.exercise('''fn main()->int{
 let integers:array<int> = []
 let int_result:array<int> = (+ integers integers)
 assert (!= integers int_result)
 let grown_ints:array<int> = (array_push int_result 7)
 assert (== (at grown_ints 0) 7)
 assert (== (array_length integers) 0)
 let floats:array<float> = []
 let float_result:array<float> = (/ floats floats)
 assert (!= floats float_result)
 let grown_floats:array<float> = (array_push float_result 1.5)
 assert (== (float_to_bits (at grown_floats 0)) 4609434218613702656)
 assert (== (array_length floats) 0)
 let words:array<string> = []
 let word_result:array<string> = (+ words words)
 assert (!= words word_result)
 let grown_words:array<string> = (array_push word_result "kept")
 assert (== (at grown_words 0) "kept")
 assert (== (array_length words) 0)
 return 0
}
shadow main{assert (== (main) 0)}
''', expected_opcodes=('ARRAY_ADD', 'ARRAY_DIV'))

    def test_string_broadcast_shorter_lengths_and_repeated_lifetimes(self):
        self.exercise('''let mut trace:int=0
fn prefix()->string{set trace (+ (* trace 10) 1) return "("}
shadow prefix{let old:int=trace set trace 0 assert (== (prefix) "(") assert (== trace 1) set trace old}
fn grown(values:array<string>)->array<string>{
 set trace (+ (* trace 10) 2)
 return (array_push values "extra")
}
shadow grown{let old:int=trace set trace 0 let values:array<string> = ["a"] let result:array<string> = (grown values) assert (== (array_length result) 2) assert (== trace 2) set trace old}
fn together(values:array<string>)->array<string>{return (+ values "!")}
shadow together{let result:array<string> = (together ["a"]) assert (== (at result 0) "a!")}
fn main()->int{
 set trace 0
 let values:array<string> = ["é","λ"]
 let result:array<string> = (+ (prefix) (grown values))
 assert (== trace 12)
 assert (== (array_length result) 3)
 assert (== (at result 0) "(é")
 assert (== (at result 2) "(extra")
 assert (== (at values 0) "é")
 assert (!= values result)
 let shortest:array<string> = (+ result ["suffix"])
 assert (== (array_length shortest) 1)
 assert (== (at shortest 0) "(ésuffix")
 for index in (range 0 2000){
  let copy:array<string> = (together values)
  assert (== (at copy 0) "é!")
  assert (== (at copy 2) "extra!")
 }
 assert (== (at result 0) "(é")
 return 0
}
shadow main{let old:int=trace assert (== (main) 0) set trace old}
''', expected_opcodes=('ARRAY_ADD',))

    def test_known_mismatched_source_operands_preserve_output(self):
        for expression in ['(+ [1] 1.0)', '(+ [1.0] 1)',
                           '(+ [1] [1.0])', '(+ ["a"] 1)',
                           '(- ["a"] "b")', '(- 0 [1.5])']:
            with self.subTest(expression=expression):
                self.refuse_source(expression, ("matching",))

    def test_byte_array_arithmetic_preserves_prior_module(self):
        cases = (
            ("let bytes: array<u8> = []", "(+ bytes bytes)"),
            ("let bytes: array<byte> = [7]", "(- bytes 1)"),
            ("let bytes: array<u8> = [7]", "(* 2 bytes)"),
            ("let byte_value: u8 = 7", "(/ [14] byte_value)"),
            ("let byte_value: u8 = 7", "(+ byte_value [14])"),
        )
        for setup, expression in cases:
            with self.subTest(setup=setup, expression=expression):
                self.refuse_source(expression, ("matching",), setup=setup)

    def test_unary_array_negation_refuses_before_publication(self):
        work = self.workspace("unary-array-refusal")
        source, product = work / "main.nano", work / "prior.nvm"
        source.write_text('''fn main() -> int {
    let integer: int = 3
    let real: float = 1.5
    assert (== (- integer) -3)
    assert (== (- real) -1.5)
    assert (== (at (- 0.0 [1.5]) 0) -1.5)
    return 0
}
shadow main { assert (== (main) 0) }
''')
        emit = [self.compiler, source, "--emit-nvm", "-o", product]
        self.command(work, "emit-prior", emit, build=True)
        self.command(work, "verify-prior", [BIN / "nano_vm", "--verify-only", product])
        self.command(work, "run-prior", [BIN / "nano_vm", product])
        previous = product.read_bytes()

        for element_type, value in (("int", "1"), ("float", "1.5")):
            array_main = f"""fn main() -> int {{
    let result = (- [{value}])
    return (array_length result)
}}
"""
            cases = {
                "unshadowed": array_main,
                "shadowed": array_main + "shadow main { assert (== (main) 1) }\n",
                "shadow-only": f"""fn main() -> int {{ return 0 }}
shadow main {{
    let values: array<{element_type}> = [{value}]
    let result = (- values)
    assert (== (array_length result) 1)
}}
""",
            }
            for label, program in cases.items():
                with self.subTest(element_type=element_type, case=label):
                    source.write_text(program)
                    product.write_bytes(previous)
                    refusal = self.command(work, f"{element_type}-{label}", emit,
                                           build=True, accepted=False)
                    diagnostic = refusal.stdout + refusal.stderr
                    self.assertGreater(refusal.returncode, 0, diagnostic)
                    self.assertEqual(product.read_bytes(), previous)
                    self.assertIn("I do not lower unary array negation to NanoISA", diagnostic)
                    self.assertNotIn("I require matching flat numeric array", diagnostic)
                    self.assertNotIn("NEG requires", diagnostic)

    def refuse_source(self, expression, diagnostics, *, setup=""):
        work = self.workspace("source-refusal")
        source, product = work / "main.nano", work / "prior.nvm"
        source.write_text(f"fn main()->int{{\n{setup}\n{self.refusal_binding}{expression}\nreturn 0\n}}\n"
                          "shadow main { assert (== (main) 0) }\n")
        previous = b"I retain my prior array arithmetic module.\n"
        product.write_bytes(previous)
        refusal = self.command(work, "refuse",
            [self.compiler, source, "--emit-nvm", "-o", product], build=True, accepted=False)
        self.assertGreater(refusal.returncode, 0, refusal.stdout + refusal.stderr)
        for diagnostic in diagnostics:
            self.assertIn(diagnostic, refusal.stdout + refusal.stderr)
        self.assertEqual(product.read_bytes(), previous)


class CSeedArrayArithmetic(ArrayArithmeticContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    artifact_directory = "array-arithmetic-cseed"
    scope = "I execute the C producer with NanoVM and sanitized C AOT."
    direct_seed = True
    refusal_binding = "let result="

    def test_direct_seed_retains_unary_negation_element_kind(self):
        cases = (
            ("inline-float", "float", "1.5", "", "(- values)"),
            ("named-float", "float", "1.5", "    let negated: array<float> = (- values)\n", "negated"),
            ("inline-int", "int", "3", "", "(- values)"),
        )
        for label, element, value, binding, receiver in cases:
            with self.subTest(case=label):
                work = self.workspace(label)
                source, product = work / "main.nano", work / "program"
                source.write_text(f"""fn main() -> int {{
    let values: array<{element}> = [{value}]
{binding}    assert (== (at {receiver} 0) -{value})
    return 0
}}
shadow main {{ assert (== (main) 0) }}
""")
                self.command(work, "build", [BIN / "nanoc_c", source, "--keep-c", "-o", product],
                             build=True)
                self.command(work, "run", [product])
                generated = product.with_suffix(".c").read_text()
                self.assertRegex(generated, rf"if \(!\([^\n]*\bnl_array_at_{element}\(")

    def test_unannotated_empty_literals_keep_nano_virt_int_storage(self):
        self.exercise('''fn main() -> int {
    let empty = []
    let result = (+ [] empty)
    assert (== (array_length result) 0)
    assert (== (at (array_push result 7) 0) 7)
    return 0
}
shadow main { assert (== (main) 0) }
''', expected_opcodes=('ARRAY_ADD',))

    def test_unsupported_array_operators_preserve_prior_module(self):
        for expression in ('(% [1] 1)', '(< [1] [2])'):
            with self.subTest(expression=expression):
                self.refuse_source(expression, ("I require a supported array operator",))

    def test_excluded_raw_profiles_preserve_native_output(self):
        cases = {
            'scalars': 'PUSH_I64 1\nPUSH_I64 2\nARRAY_ADD\n',
            'mixed': 'PUSH_I64 1\nARR_LITERAL 1 1\nPUSH_F64 2.0\nARRAY_ADD\n',
            'bool': 'PUSH_BOOL 1\nARR_LITERAL 4 1\nDUP\nARRAY_ADD\n',
            'byte': 'PUSH_U8 7\nARR_LITERAL 2 1\nDUP\nARRAY_ADD\n',
            'nested': 'PUSH_I64 1\nARR_LITERAL 1 1\nARR_LITERAL 7 1\nDUP\nARRAY_ADD\n',
            'string-sub': 'PUSH_STR text\nARR_LITERAL 5 1\nDUP\nARRAY_SUB\n',
            'unknown': 'PUSH_VOID\nPUSH_I64 1\nARR_LITERAL 1 1\nARRAY_ADD\n',
        }
        for label, body in cases.items():
            with self.subTest(case=label):
                work = self.workspace("raw-" + label)
                assembly, module, prior = [work/name for name in ['input.nasm', 'module.nvm', 'prior.c']]
                assembly.write_text('.entry main\n.string text "kept"\n.function main 0 0 0 int 1\n'+
                                    body+'POP\nPUSH_I64 0\nRET\n.end\n')
                self.command(work, 'assemble', [ROOT/'bin/nanoisa', 'asm', assembly, '-o', module])
                self.command(work, 'verify', [ROOT/'bin/nano_vm', '--verify-only', module])
                if label == 'mixed':
                    self.command(work, 'vm-mixed', [ROOT/'bin/nano_vm', module])
                sentinel = b'I retain my prior array arithmetic C output.\n'
                prior.write_bytes(sentinel)
                result = self.command(work, 'native-refusal',
                    [ROOT/'bin/nvm2c', module, '-o', prior], build=True, accepted=False)
                self.assertGreater(result.returncode, 0, result.stdout+result.stderr)
                self.assertIn("matching known flat", result.stderr)
                self.assertEqual(prior.read_bytes(), sentinel)


    def test_malformed_array_stack_underflow_preserves_module(self):
        work = self.workspace("raw-malformed")
        assembly, module = work / "input.nasm", work / "module.nvm"
        assembly.write_text(""".entry main
.function main 0 0 0 int 1
PUSH_I64 1
ARRAY_ADD
RET
.end
""")
        sentinel = b"I retain my prior array arithmetic module.\n"
        module.write_bytes(sentinel)
        refusal = self.command(work, "assemble", [BIN / "nanoisa", "asm", assembly, "-o", module],
                               accepted=False)
        self.assertGreater(refusal.returncode, 0, refusal.stdout + refusal.stderr)
        self.assertIn("stack underflow at offset 9 (ARRAY_ADD needs 2, has 1)", refusal.stderr)
        self.assertEqual(module.read_bytes(), sentinel)


class NanoSourceArrayArithmetic(ArrayArithmeticContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_ARRAY_ARITHMETIC_COMPILER",
                                   BIN / "nanoc_match_or_source")).resolve()
    artifact_directory = "array-arithmetic-" + compiler.name
    scope = "I execute the Nano producer with NanoVM and sanitized C AOT."
    direct_seed = False
    refusal_binding = ""

    def test_unsupported_array_operators_preserve_prior_module(self):
        for expression in ('(% [1] 1)', '(< [1] [2])'):
            with self.subTest(expression=expression):
                self.refuse_source(expression, ("I require a supported array operator",))

    def test_original_native_driver(self):
        work = self.workspace("original-native")
        product = work / "original"
        self.command(work, "build-native", [self.compiler, ORIGINAL, "-o", product], build=True)
        self.assertEqual(self.command(work, "run-native", [product]).stdout, "PASSED\n")
