"""I retain whole dynamic-array fixtures and source removal identity."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts

ORIGINAL = ROOT / "tests/test_dynamic_arrays.nano"
ORIGINAL_SHA256 = "cb1870a024d737575590d58fb241a3f415fde21b6c2ed42275f0e247bfda53d4"
EXPECTED = (
    "=== Dynamic Array Tests ===\n\n"
    "✓ test_push_pop_int passed\n✓ test_remove_at passed\n"
    "✓ test_float_array passed\n✓ test_string_array passed\n"
    "✓ test_bool_array passed\n✓ test_large_array passed\n\n"
    "=== All tests passed! ===\n"
)


class DynamicArrayContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise
    direct_seed = False

    def test_original_complete_dynamic_array_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, EXPECTED, source_path=ORIGINAL, check_direct=True,
                      expected_opcodes=("ARR_POP", "ARR_REMOVE"))

    def test_exact_scalar_bits_and_mutation_aliases(self):
        self.exercise('''fn main()->int{
 let values:array<float> = [(float_from_bits -9223372036854775808),(float_from_bits 9221120237041090626)]
 let alias:array<float> = values
 let result=(array_pop values)
 assert (== (float_to_bits result) 9221120237041090626)
 assert (== (array_length alias) 1)
 assert (== (float_to_bits (at alias 0)) -9223372036854775808)
 let words:array<string> = ["é","kept","末"]
 let same = (array_remove_at words 1)
 assert (== (array_length words) 2)
 assert (== (at same 1) "末")
 let popped=(array_pop same)
 assert (== popped "末")
 assert (== (array_length words) 1)
 let flags:array<bool> = [true,false]
 assert (== (array_pop flags) false)
 assert (== (array_length flags) 1)
 let bytes:array<u8> = [7,9]
 let byte_value=(array_pop bytes)
 assert (== byte_value 9)
 assert (== (array_length bytes) 1)
 return 0
}
shadow main{assert (== (main) 0)}
''', expected_opcodes=('ARR_POP', 'ARR_REMOVE'))

    def test_inferred_nested_record_and_callable_elements(self):
        self.exercise('''struct Item { text: string, value: int }
fn double(value: int) -> int { return (* value 2) }
shadow double { assert (== (double 3) 6) }

fn main() -> int {
    let items: array<Item> = [Item { text: "first", value: 1 }, Item { text: "last", value: 9 }]
    let same_items = (array_remove_at items -1)
    let item = (array_pop same_items)
    assert (== (array_length items) 1)
    assert (== item.text "last")
    assert (== item.value 9)
    let rows: array<array<float>> = [[1.5], [2.5]]
    let row = (array_pop rows)
    assert (== (at row 0) 2.5)
    let callbacks: array<fn(int)->int> = [double]
    let callback = (array_pop callbacks)
    assert (== (callback 7) 14)
    return 0
}
shadow main { assert (== (main) 0) }
''', expected_opcodes=("ARR_POP", "ARR_REMOVE"))

    def test_receiver_then_index_once_with_alias_growth(self):
        self.exercise('''let mut trace:int=0
let mut values:array<int> = [10,20]
fn receiver()->array<int>{set trace (+ (* trace 10) 1) return values}
shadow receiver{let old:int=trace set trace 0 let same:array<int> = (receiver) assert (== trace 1) assert (== (array_length same) (array_length values)) set trace old}
fn index()->int{set trace (+ (* trace 10) 2) set values (array_push values 30) return 1}
shadow index{let old_trace:int=trace let old:array<int> = values set values [10,20] set trace 0 assert (== (index) 1) assert (== trace 2) assert (== (array_length values) 3) set values old set trace old_trace}
fn main()->int{
 set values [10,20] set trace 0
 let same:array<int> = (array_remove_at (receiver) (index))
 assert (== trace 12)
 assert (== (array_length values) 2)
 assert (== (at same 0) 10)
 assert (== (at same 1) 30)
 set trace 0
 let popped:int=(array_pop (receiver))
 assert (== trace 1)
 assert (== popped 30)
 assert (== (array_length same) 1)
 return 0
}
shadow main{let old_trace:int=trace let old:array<int> = values assert (== (main) 0) set values old set trace old_trace}
''')

    def test_lexical_bindings_keep_declared_signatures(self):
        self.exercise('''fn word(value:int)->string{return "kept"}
shadow word{assert (== (word 7) "kept")}
fn choose(left:bool,right:string)->string{if left{return right} return "other"}
shadow choose{assert (== (choose true "kept") "kept")}
fn main()->int{
 let array_pop:fn(int)->string=word
 let array_remove_at:fn(bool,string)->string=choose
 assert (== (array_pop 7) "kept")
 assert (== (array_remove_at true "kept") "kept")
 return 0
}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_declared_functions_keep_their_signatures(self):
        self.exercise('''fn array_pop(value:int)->string{return "kept"}
shadow array_pop{assert (== (array_pop 7) "kept")}
fn array_remove_at(value:bool,word:string)->string{if value{return word} return "other"}
shadow array_remove_at{assert (== (array_remove_at true "kept") "kept")}
fn main()->int{
 assert (== (array_pop 7) "kept")
 assert (== (array_remove_at true "kept") "kept")
 return 0
}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_existing_empty_pop_and_out_of_range_removal(self):
        self.exercise('''fn main()->int{
 let values:array<int> = [10,20]
 let same:array<int> = (array_remove_at values -1)
 assert (== (array_length same) 2)
 let unchanged:array<int> = (array_remove_at same 99)
 assert (== (at unchanged 0) 10)
 assert (== (at unchanged 1) 20)
 let empty:array<string> = []
 let still_empty:array<string> = (array_remove_at empty 0)
 (array_pop still_empty)
 assert (== (array_length still_empty) 0)
 return 0
}
shadow main{assert (== (main) 0)}
''')

    def test_malformed_operands_preserve_prior_output(self):
        for expression in ['(array_pop)', '(array_pop [1] 0)', '(array_pop 1)',
                           '(array_remove_at [1])', '(array_remove_at [1] 0 1)',
                           '(array_remove_at true 0)', '(array_remove_at [1] true)']:
            with self.subTest(expression=expression):
                self.refuse("fn main()->int{" + expression + " return 0}", self.compiler,
                            ("--emit-nvm",))
                if self.direct_seed:
                    self.refuse("fn main()->int{" + expression + " return 0}", BIN / "nanoc_c", ())

    def refuse(self, source, compiler, flags):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="refused-", dir=output))
        path, product = work / "main.nano", work / "prior-output"
        path.write_text(source)
        previous = b"I keep my prior array removal output.\n"
        product.write_bytes(previous)
        result = self.command(work, "refuse", [compiler, path, *flags, "-o", product],
                              build=True, accepted=False)
        self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("I require the array removal arity", result.stdout + result.stderr)
        self.assertEqual(product.read_bytes(), previous)


class CSeedDynamicArrayContracts(DynamicArrayContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    artifact_directory = "dynamic-array-cseed"
    scope = "I execute the C frontend's verified NanoISA and sanitized native products."
    direct_seed = True


class SourceDynamicArrayContracts(DynamicArrayContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_DYNAMIC_ARRAY_COMPILER", BIN / "nanoc_stage1")).resolve()
    artifact_directory = "dynamic-array-" + compiler.name
    scope = "I execute the Nano frontend's verified NanoISA and sanitized native products."
