"""I execute the exact scalar sort contract through my source, VM and native routes."""
import hashlib
import os
import shlex
import signal
import sys
import tempfile
import unittest
from pathlib import Path

from tests.native_process import native_link_flags
from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts


class SourceSortContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise
    refuse = OrPatternContracts.refuse
    direct_seed = False

    def test_original_complete_array_stdlib_fixture(self):
        path = ROOT/'tests/test_stdlib_arrays.nano'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         '38cf9438f702a44ec70e4166e635aa0fbc122e0bc73968170e6c6a33ab5d006a')
        self.exercise(None, 'OK: test_array_sort passed\n'
                      'OK: test_array_reverse passed\nOK: test_array_contains passed\n'
                      'OK: test_array_index_of passed\n', source_path=path, check_direct=True)

    def test_five_scalar_kinds_typed_empty_and_detached_storage(self):
        self.exercise('''fn main()->int{
 let integers:array<int> = [9223372036854775807,-9223372036854775808,0,7,-1]
 let sorted:array<int> = (array_sort integers)
 assert (== (at sorted 0) -9223372036854775808)
 assert (== (at sorted 4) 9223372036854775807)
 (array_set integers 0 3)
 (array_set sorted 0 -7)
 assert (== (at integers 1) -9223372036854775808)
 assert (== (at sorted 4) 9223372036854775807)
 let high:u8=255 let low:u8=0 let middle:u8=128
 let bytes:array<u8> = [high,low,middle]
 let byte_order:array<u8> = (array_sort bytes)
 assert (== (at byte_order 0) low) assert (== (at byte_order 2) high)
 (array_set bytes 0 low) (array_set byte_order 0 middle)
 assert (== (at byte_order 2) high) assert (== (at bytes 1) low)
 let direct_bytes:array<u8> = (array_sort [high,low,middle])
 assert (== (at direct_bytes 0) low) assert (== (at direct_bytes 2) high)
 let floats:array<float> = [2.5,-1.5,0.0]
 let float_order:array<float> = (array_sort floats)
 assert (== (at float_order 0) -1.5) assert (== (at floats 0) 2.5)
 (array_set floats 1 3.5) (array_set float_order 2 6.5)
 assert (== (at float_order 0) -1.5) assert (== (at floats 0) 2.5)
 let source_flags:array<bool> = [true,false,true]
 let flags:array<bool> = (array_sort source_flags)
 assert (not (at flags 0)) assert (at flags 2)
 (array_set source_flags 1 true) (array_set flags 2 false)
 assert (at source_flags 2) assert (not (at flags 0))
 let unicode_words:array<string> = (array_sort ["é","茶","z","Ä","a"])
 assert (== (at unicode_words 0) "a") assert (== (at unicode_words 1) "z")
 assert (== (at unicode_words 2) "Ä") assert (== (at unicode_words 3) "é") assert (== (at unicode_words 4) "茶")
 let words:array<string> = ["z","café","a"]
 let word_order:array<string> = (array_sort words)
 assert (== (at word_order 0) "a") assert (== (at word_order 2) "z")
 (array_set words 0 "changed") (array_set word_order 0 "other")
 assert (== (at word_order 2) "z") assert (== (at words 2) "a")
 let empty_int:array<int> = [] let empty_byte:array<u8> = []
 let empty_float:array<float> = [] let empty_bool:array<bool> = [] let empty_string:array<string> = []
 let sorted_empty_int:array<int> = (array_sort empty_int)
 assert (== (array_length sorted_empty_int) 0)
 let sorted_empty_byte:array<u8> = (array_sort empty_byte)
 assert (== (array_length sorted_empty_byte) 0)
 let sorted_empty_float:array<float> = (array_sort empty_float)
 assert (== (array_length sorted_empty_float) 0)
 let sorted_empty_bool:array<bool> = (array_sort empty_bool)
 assert (== (array_length sorted_empty_bool) 0)
 let sorted_empty_string:array<string> = (array_sort empty_string)
 assert (== (array_length sorted_empty_string) 0)
 return 0
}
shadow main{assert (== (main) 0)}
''')

    def test_float_payload_multiset_and_nan_last_without_tie_order(self):
        self.exercise('''fn bit_count(values:array<float>,bits:int)->int{
 let mut count:int=0
 for value in values {if (== (float_to_bits value) bits) {set count (+ count 1)}}
 return count
}
shadow bit_count{assert (== (bit_count [0.0,0.0] 0) 2)}
fn main()->int{
 let nan_a:float=(float_from_bits 9221120237041090561)
 let nan_b:float=(float_from_bits -2251799813685245)
 let negative_zero:float=(float_from_bits -9223372036854775808)
 let positive_inf:float=(float_from_bits 9218868437227405312)
 let negative_inf:float=(float_from_bits -4503599627370496)
 let original:array<float> = [nan_a,positive_inf,negative_zero,nan_b,negative_inf,0.0]
 let sorted:array<float> = (array_sort original)
 assert (== (float_to_bits (at sorted 0)) -4503599627370496)
 assert (== (float_to_bits (at sorted 3)) 9218868437227405312)
 assert (not (== (at sorted 4) (at sorted 4)))
 assert (not (== (at sorted 5) (at sorted 5)))
 assert (== (bit_count sorted 9221120237041090561) 1)
 assert (== (bit_count sorted -2251799813685245) 1)
 assert (== (bit_count sorted -9223372036854775808) 1)
 assert (== (bit_count sorted 0) 1)
 (array_set original 0 0.0)
 assert (== (bit_count sorted 9221120237041090561) 1)
 return 0
}
shadow main{assert (== (main) 0)}
''')

    def test_once_only_lexical_identity_and_surviving_string_owners(self):
        self.exercise('''let mut calls:int=0
let mut saved:array<string> = []
fn build()->array<string>{
 set calls (+ calls 1)
 return [(str_concat "z" "ebra"),(str_concat "a" "pple"),(str_concat "c" "afé")]
}
shadow build{let old:int=calls let values:array<string> = (build) assert (== (at values 1) "apple") set calls old}
fn sorted_words()->array<string>{return (array_sort (build))}
shadow sorted_words{let old:int=calls let values:array<string> = (sorted_words) assert (== (at values 0) "apple") set calls old}
fn keep(value:int)->int{return (+ value 100)}
shadow keep{assert (== (keep 7) 107)}
fn main()->int{
 set calls 0
 set saved (sorted_words)
 assert (== calls 1)
 let original:array<string> = (build)
 let sorted:array<string> = (array_sort original)
 assert (== calls 2)
 (array_push original "aardvark")
 (array_set original 1 "changed")
 assert (== (array_length sorted) 3) assert (== (at sorted 0) "apple")
 for index in (range 0 5000) {
  let trash:string = (str_concat "temporary temporary " (int_to_string index))
  assert (> (str_length trash) 0)
 }
 assert (== (at saved 0) "apple") assert (== (at saved 2) "zebra")
 let array_sort:fn(int)->int=keep
 assert (== (array_sort 7) 107)
 return 0
}
shadow main{let old_calls:int=calls let old_saved:array<string> = saved assert (== (main) 0) set calls old_calls set saved old_saved}
''')

    def test_nominal_enum_array_keeps_existing_integer_storage(self):
        self.exercise('''enum Rank{Low=1,High=9}
fn sort_ranks(values:array<Rank>)->array<Rank>{return (array_sort values)}
shadow sort_ranks{let result:array<Rank> = (sort_ranks [Rank.High,Rank.Low]) assert (== (at result 0) Rank.Low)}
fn main()->int{
 let original:array<Rank> = [Rank.High,Rank.Low]
 let result:array<Rank> = (sort_ranks original)
 assert (== (at result 0) Rank.Low) assert (== (at result 1) Rank.High)
 assert (== (at original 0) Rank.High)
 return 0
}
shadow main{assert (== (main) 0)}
''')

    def test_typed_function_array_arguments_and_result_storage(self):
        self.exercise('''fn sort_int(values:array<int>)->array<int>{return (array_sort values)}
shadow sort_int{assert (== (at (sort_int [2,1]) 0) 1)}
fn sort_byte(values:array<u8>)->array<u8>{return (array_sort values)}
shadow sort_byte{let a:u8=2 let b:u8=1 assert (== (at (sort_byte [a,b]) 0) b)}
fn sort_float(values:array<float>)->array<float>{return (array_sort values)}
shadow sort_float{assert (== (at (sort_float [2.5,1.5]) 0) 1.5)}
fn sort_bool(values:array<bool>)->array<bool>{return (array_sort values)}
shadow sort_bool{assert (not (at (sort_bool [true,false]) 0))}
fn sort_string(values:array<string>)->array<string>{return (array_sort values)}
shadow sort_string{assert (== (at (sort_string ["z","a"]) 0) "a")}
fn main()->int{
 let a:u8=2 let b:u8=1
 assert (== (at (sort_int [2,1]) 0) 1)
 assert (== (at (sort_byte [a,b]) 0) b)
 assert (== (at (sort_float [2.5,1.5]) 0) 1.5)
 assert (not (at (sort_bool [true,false]) 0))
 assert (== (at (sort_string ["z","a"]) 0) "a")
 return 0
}
shadow main{assert (== (main) 0)}
''')

class SortRefusals:
    def test_wrong_operands_and_arities_preserve_prior_output(self):
        for label, source in {
            'missing': 'fn main()->int{(array_sort) return 0}',
            'scalar': 'fn main()->int{(array_sort true) return 0}',
            'extra': 'fn main()->int{(array_sort [1] [2]) return 0}',
            'nested': 'fn main()->int{(array_sort [[1]]) return 0}',
            'record': 'struct Item{value:int} fn main()->int{(array_sort [Item{value:1}]) return 0}',
            'callable': 'fn keep(x:int)->int{return x} fn main()->int{(array_sort [keep]) return 0}',
            'malformed': 'fn main()->int{(array_sort [1) return 0}',
            'result-mismatch': 'fn main()->int{let wrong:array<int> = (array_sort [1.5]) return 0}',
        }.items():
            with self.subTest(label=label):
                self.refuse(label, source)


class CSeedSortContracts(SourceSortContracts, SortRefusals, unittest.TestCase):
    compiler = BIN / 'nano_virt'
    scope = 'C seed'
    artifact_directory = 'array-sort-seed'
    direct_seed = True

    def refuse(self, label, source, *, diagnostic=None):
        for direct in (False, True):
            route = 'native' if direct else 'vm'
            with self.subTest(route=route):
                result = super().refuse(f'{label}-{route}', source, direct=direct)
                if diagnostic:
                    self.assertIn(diagnostic, result.stderr)
                elif label != 'malformed':
                    self.assertRegex(result.stderr, r'I require (?:exactly one operand for array_sort|'
                                     r'one flat scalar array operand for array_sort|'
                                     r'the array_sort result to match the declared array element type)')

    def test_enum_result_identity_preserves_prior_output(self):
        declarations = 'enum Rank{Low=1,High=9} enum Other{Low=1,High=9}'
        for element in ('int', 'Other'):
            with self.subTest(element=element):
                self.refuse(f'enum-as-{element}', declarations + f'''
fn main() -> int {{
    let sorted = (array_sort [Rank.High, Rank.Low])
    let wrong: array<{element}> = (array_sort sorted)
    return 0
}}
''')

    def test_byte_result_preserves_prior_output_for_int_binding(self):
        self.refuse('byte-as-int', '''fn main() -> int {
    let value: u8 = 1
    let wrong: array<int> = (array_sort [value])
    return 0
}
''')

    def test_composed_receivers_reject_unproven_element_types(self):
        self.refuse('reverse-nested',
                    'fn main() -> int { (array_sort (array_reverse [[1]])) return 0 }')
        self.refuse('split-as-int', '''fn main() -> int {
    let wrong: array<int> = (array_sort (str_split "b,a" ","))
    return 0
}
''')

    def test_conditional_receivers_require_exact_element_identity(self):
        self.refuse('if-float-as-int', '''fn main() -> int {
    let wrong: array<int> = (array_sort (if true { [3.5] } else { [1.5] }))
    return 0
}
''', diagnostic='I require the array_sort result to match the declared array element type.')
        self.refuse('cond-mixed-storage', '''fn main() -> int {
    (array_sort (cond (true [1.5]) (else [2])))
    return 0
}
''', diagnostic='I require one flat scalar array operand for array_sort.')
        self.refuse('if-mixed-enums', '''enum Rank { Low = 1 }
enum Other { Low = 1 }
fn main() -> int {
    (array_sort (if true { [Rank.Low] } else { [Other.Low] }))
    return 0
}
''', diagnostic='I require one flat scalar array operand for array_sort.')

    def test_pushed_enum_result_preserves_prior_output(self):
        for element in ('int', 'Other'):
            with self.subTest(element=element):
                self.refuse(f'push-enum-as-{element}', f'''enum Rank {{ Low = 1, High = 9 }}
enum Other {{ Low = 1, High = 9 }}
fn main() -> int {{
    let ranks: array<Rank> = [Rank.High]
    let wrong: array<{element}> = (array_sort (array_push ranks Rank.Low))
    return 0
}}
''', diagnostic='I require the array_sort result to match the declared array element type.')

    def test_inferred_enum_result_and_lexical_callable(self):
        self.exercise('''enum Rank{Low=1,High=9}
fn keep(value: int) -> int { return (+ value 100) }
shadow keep { assert (== (keep 7) 107) }
fn main() -> int {
    let original = [Rank.High, Rank.Low]
    let sorted = (array_sort original)
    let ranks: array<Rank> = (array_sort sorted)
    let array_sort: fn(int) -> int = keep
    if (!= (array_sort 7) 107) { return 1 }
    if (!= (at ranks 0) Rank.Low) { return 2 }
    return 0
}
''', check_direct=True)

    def test_declared_function_named_array_sort_keeps_its_signature(self):
        self.exercise('''fn array_sort(value: int) -> int { return (+ value 100) }
shadow array_sort { assert (== (array_sort 7) 107) }
fn main() -> int {
    if (!= (array_sort 7) 107) { return 1 }
    return 0
}
''', check_direct=True)

    def exercise_seeds(self, source_text):
        output = ROOT / '.test_output' / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=self._testMethodName + '-', dir=output))
        source, module, native = work / 'main.nano', work / 'main.nvm', work / 'main'
        source.write_text(source_text)
        with self.subTest(route='vm'):
            self.command(work, 'emit', [self.compiler, source, '--emit-nvm', '-o', module], build=True)
            self.command(work, 'verify', [BIN / 'nano_vm', '--verify-only', module])
            self.command(work, 'vm', [BIN / 'nano_vm', module])
        with self.subTest(route='native'):
            self.command(work, 'build-direct', [BIN / 'nanoc_c', source, '-o', native], build=True)
            self.command(work, 'run-direct', [native])

    def test_concat_literal_order(self):
        self.exercise_seeds('''fn main() -> int {
    let combined: array<float> = (array_concat [1.5] [3.5, 2.5])
    assert (== (array_length combined) 3)
    assert (== (at combined 0) 1.5)
    assert (== (at combined 1) 3.5)
    assert (== (at combined 2) 2.5)
    return 0
}
shadow main {
    assert (== (main) 0)
}
''')

    def test_concat_preserves_named_and_aliased_inputs(self):
        self.exercise_seeds('''fn main() -> int {
    let left: array<float> = [1.5]
    let right: array<float> = [3.5, 2.5]
    let joined = (array_concat left right)
    assert (== (array_length joined) 3)
    assert (== (at joined 0) 1.5)
    assert (== (at joined 1) 3.5)
    assert (== (at joined 2) 2.5)
    (array_set joined 0 9.5)
    (array_set joined 1 8.5)
    assert (== (array_length left) 1)
    assert (== (at left 0) 1.5)
    assert (== (array_length right) 2)
    assert (== (at right 0) 3.5)
    assert (== (at right 1) 2.5)

    let repeated = (array_concat right right)
    assert (== (array_length repeated) 4)
    assert (== (at repeated 0) 3.5)
    assert (== (at repeated 1) 2.5)
    assert (== (at repeated 2) 3.5)
    assert (== (at repeated 3) 2.5)
    (array_set right 0 7.5)
    assert (== (array_length right) 2)
    assert (== (at repeated 0) 3.5)
    assert (== (at repeated 2) 3.5)

    let empty: array<float> = []
    let grown = (array_concat empty empty)
    (array_push grown 4.5)
    assert (== (at grown 0) 4.5)
    assert (== (array_length empty) 0)
    return 0
}
shadow main {
    assert (== (main) 0)
}
''')

    def test_concat_accepts_inline_match_operands(self):
        self.exercise_seeds('''union Input {
    Values { items: array<float> },
    Other { fallback: array<float> },
    Missing {}
}

fn main() -> int {
    let input: Input = Input.Values { items: [1.5] }
    let joined: array<float> = (array_concat
        (match input {
            Values(payload) => payload.items
            Other(payload) => payload.fallback
            Missing() => { return 1 }
        })
        (match 1 {
            1 => [3.5, 2.5]
            _ => [9.5]
        }))
    if (!= (array_length joined) 3) { return 2 }
    if (!= (at joined 0) 1.5) { return 3 }
    if (!= (at joined 1) 3.5) { return 4 }
    if (!= (at joined 2) 2.5) { return 5 }
    return 0
}
shadow main {
    assert (== (main) 0)
}
''')

    def test_concat_infers_empty_match_arms(self):
        self.exercise_seeds('''fn main() -> int {
    let empty_selected = (array_concat [1.5] (match 0 {
        0 => { [] }
        _ => [2.5]
    }))
    if (!= (array_length empty_selected) 1) { return 1 }
    if (!= (at empty_selected 0) 1.5) { return 2 }

    let populated_selected = (array_concat (match 1 {
        0 => []
        _ => [2.5]
    }) [1.5])
    if (!= (array_length populated_selected) 2) { return 3 }
    if (or (!= (at populated_selected 0) 2.5) (!= (at populated_selected 1) 1.5)) { return 4 }

    let inferred_from_operand = (array_concat (match 0 { 0 => [] _ => [] }) [3.5])
    if (!= (at inferred_from_operand 0) 3.5) { return 5 }

    let inferred_from_result: array<float> = (array_concat [] (match 0 { 0 => [] _ => [] }))
    (array_push inferred_from_result 4.5)
    if (!= (at inferred_from_result 0) 4.5) { return 6 }

    let nested = (array_concat (match 0 {
        0 => (if true { (cond (false [9.5]) (else [])) } else { [8.5] })
        _ => [7.5]
    }) [6.5])
    if (!= (array_length nested) 1) { return 7 }
    if (!= (at nested 0) 6.5) { return 8 }
    return 0
}
shadow main {
    assert (== (main) 0)
}
''')

    def test_concat_keeps_typed_storage_and_both_inputs(self):
        self.exercise_seeds('''struct Entry { value: int }

fn main() -> int {
    let left: array<string> = ["left"]
    let right: array<string> = ["right"]
    let joined = (array_concat left right)
    let repeated = (array_concat left left)
    (array_set joined 0 "new")
    (array_set right 0 "changed")
    assert (== (at joined 1) "right")
    assert (== (at left 0) "left")
    assert (== (at right 0) "changed")
    assert (== (array_length left) 1)
    assert (== (array_length right) 1)
    assert (== (array_length repeated) 2)
    assert (== (at repeated 1) "left")

    let empty: array<float> = []
    let grows = (array_concat empty empty)
    (array_push grows 2.5)
    assert (== (array_length empty) 0)
    assert (== (at (array_concat empty grows) 0) 2.5)
    assert (== (at (array_concat grows empty) 0) 2.5)
    assert (== (at (array_concat [] grows) 0) 2.5)
    assert (== (at (array_concat grows []) 0) 2.5)
    let literal_empty: array<float> = (array_concat [] [])
    (array_push literal_empty 3.5)
    assert (== (at literal_empty 0) 3.5)

    let rows: array<array<float>> = (array_concat [[1.5]] [[2.5, 3.5]])
    assert (== (at (at rows 1) 1) 3.5)

    let entries: array<Entry> = (array_concat [] [])
    let right_entries: array<Entry> = [Entry { value: 2 }]
    let joined_entries: array<Entry> = (array_concat entries right_entries)
    (array_push entries Entry { value: 1 })
    let first: Entry = (at joined_entries 0)
    assert (== first.value 2)
    assert (== (array_length joined_entries) 1)

    let sorted: array<string> = (array_sort ["z", "a"])
    let mixed = (array_concat ["first"] sorted)
    (array_set mixed 1 "new")
    (array_set sorted 1 "changed")
    assert (== (at sorted 0) "a")
    assert (== (at mixed 0) "first")
    assert (== (at mixed 2) "z")
    return 0
}
shadow main {
    assert (== (main) 0)
}
''')

    def test_concat_evaluates_operands_once_in_order(self):
        self.exercise_seeds('''let mut trace: int = 0

fn record_operand(value: int) -> array<int> {
    set trace (+ (* trace 10) value)
    return [value]
}
shadow record_operand {
    set trace 0
    assert (== (at (record_operand 3) 0) 3)
    assert (== trace 3)
}

fn main() -> int {
    let joined = (array_concat (record_operand 1) (record_operand 2))
    assert (== trace 12)
    assert (== (at joined 0) 1)
    assert (== (at joined 1) 2)
    let array_concat: fn(int) -> array<int> = record_operand
    assert (== (at (array_concat 4) 0) 4)
    assert (== trace 124)
    return 0
}
shadow main {
    set trace 0
    assert (== (main) 0)
}
''')

    def test_concat_refuses_mismatched_types_before_publication(self):
        for label, expression in {
            'operands': '(array_concat [1.5] [2])',
            'nonarray': '(array_concat 1 [2.5])',
            'result': '(array_concat [1] [2])',
            'match-arms': '(array_concat [1.5] (match 1 { 1 => [2.5] _ => [3] }))',
            'match-arms-with-empty': '(array_concat [1.5] (match 1 { 0 => [] 1 => [2.5] _ => [3] }))',
            'typed-empty-arm': '(array_concat [1.5] (match 1 { 1 => empty_ints _ => [] }))',
        }.items():
            with self.subTest(label=label):
                source = f'''fn main() -> int {{
    let empty_ints: array<int> = []
    let result: array<float> = {expression}
    return 0
}}
'''
                for direct in (True, False):
                    with self.subTest(route='c' if direct else 'vm'):
                        result = OrPatternContracts.refuse(self, f'concat-{label}', source, direct=direct)
                        self.assertIn('I require matching array element types for array_concat.', result.stderr)

    def test_composed_receivers_keep_their_storage_kind(self):
        self.exercise_seeds('''fn main() -> int {
    let floats: array<float> = (array_sort (array_reverse [1.5, 3.5, 2.5]))
    let words: array<string> = (array_sort (array_slice (str_split "b,a" ",") 0 2))
    let high: u8 = 2
    let low: u8 = 1
    let bytes: array<u8> = (array_sort [high, low])
    if (!= (at floats 1) 2.5) { return 1 }
    if (!= (at words 0) "a") { return 2 }
    if (!= (at bytes 0) low) { return 3 }
    return 0
}
''')

    def test_conditional_float_receivers_keep_their_storage_kind(self):
        self.exercise_seeds('''fn main() -> int {
    let floats: array<float> = (array_sort (if true { [3.5, 1.5] } else { [2.5] }))
    let choice = (cond (false [2.5]) (else [3.5, 1.5]))
    let more: array<float> = (array_sort choice)
    if (!= (at floats 0) 1.5) { return 1 }
    if (!= (at more 1) 3.5) { return 2 }
    return 0
}
''')

    def test_pushed_enum_receivers_keep_their_nominal_type(self):
        self.exercise_seeds('''enum Rank { Low = 1, High = 9 }
fn main() -> int {
    let ranks: array<Rank> = [Rank.High]
    let sorted: array<Rank> = (array_sort (array_push ranks Rank.Low))
    let pushed = (array_push [] Rank.High)
    let single: array<Rank> = (array_sort pushed)
    if (!= (at sorted 0) Rank.Low) { return 1 }
    if (!= (at sorted 1) Rank.High) { return 2 }
    if (!= (at single 0) Rank.High) { return 3 }
    return 0
}
''')

    def test_sorted_string_arrays_stay_detached_in_shadow_and_execution(self):
        self.exercise_seeds('''fn sorted_copy() -> array<string> {
    let local_words: array<string> = ["z", "café", "a"]
    return (array_sort local_words)
}
shadow sorted_copy {
    let detached: array<string> = (sorted_copy)
    assert (== (at detached 0) "a")
    assert (== (at detached 1) "café")
    assert (== (at detached 2) "z")
}
fn main() -> int {
    let words: array<string> = ["z", "café", "a"]
    let sorted: array<string> = (array_sort words)
    assert (== (at sorted 2) "z")
    (array_set words 0 "changed")
    (array_set sorted 0 "other")
    assert (== (at sorted 0) "other")
    assert (== (at sorted 1) "café")
    assert (== (at sorted 2) "z")
    assert (== (at words 0) "changed")
    assert (== (at words 1) "café")
    assert (== (at words 2) "a")
    let detached: array<string> = (sorted_copy)
    assert (== (at detached 0) "a")
    assert (== (at detached 1) "café")
    assert (== (at detached 2) "z")
    return 0
}
shadow main {
    let words: array<string> = ["z", "café", "a"]
    let sorted: array<string> = (array_sort words)
    assert (== (at sorted 2) "z")
    (array_set words 0 "changed")
    (array_set sorted 0 "other")
    assert (== (at sorted 0) "other")
    assert (== (at sorted 1) "café")
    assert (== (at sorted 2) "z")
    assert (== (at words 0) "changed")
    assert (== (at words 1) "café")
    assert (== (at words 2) "a")
    assert (== (main) 0)
}
''')


class NanoSourceSortContracts(SourceSortContracts, SortRefusals, unittest.TestCase):
    compiler = BIN / 'nanoc_match_or_source'
    scope = 'C-seed-created Nano source compiler'
    artifact_directory = 'array-sort-source'


class Stage1SortContracts(SourceSortContracts, SortRefusals, unittest.TestCase):
    compiler = BIN / 'nanoc_stage1'
    scope = 'fresh Stage 1'
    artifact_directory = 'array-sort-stage1'


class Stage2SortContracts(SourceSortContracts, SortRefusals, unittest.TestCase):
    compiler = BIN / 'nanoc_stage2'
    scope = 'fresh Stage 2'
    artifact_directory = 'array-sort-stage2'


class RawSortContracts(unittest.TestCase):
    command = OrPatternContracts.command

    def assemble(self, text):
        output = ROOT / '.test_output' / 'array-sort-raw'
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=self._testMethodName+'-', dir=output))
        asm, module = work / 'test.nasm', work / 'test.nvm'
        asm.write_text(text)
        self.command(work, 'assemble', [BIN/'nanoisa', 'asm', asm, '-o', module])
        self.command(work, 'verify', [BIN/'nano_vm', '--verify-only', module])
        return work, module

    def exercise_raw(self, text, *, invalid_utf8=False):
        work, module = self.assemble(text)
        vm = self.command(work, 'vm', [BIN/'nano_vm', module], accepted=not invalid_utf8)
        if invalid_utf8:
            self.assertNotEqual(vm.returncode, 0)
            self.assertRegex(vm.stderr, r'(?i)utf-?8|marshal|foreign')
        generated = work / 'sort.c'
        self.command(work, 'translate', [BIN/'nvm2c', module, '-o', generated])
        code = generated.read_text()
        self.assertIn('nhost_array_sort', code)
        self.assertNotIn('nhost_walk_', code)
        self.assertNotIn('nano_host_import_', code)
        for opt in ('-O0', '-O2'):
            binary = work / ('native'+opt)
            self.command(work, 'build'+opt, [
                *shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc')), '-std=c11',
                opt, '-g', '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
                '-fno-sanitize-recover=all', generated, BIN/'nano_aot_runtime.o',
                '-lm', *native_link_flags(), *(['-ldl'] if sys.platform.startswith('linux') else []),
                '-o', binary], build=True)
            result = self.command(work, 'run'+opt, [binary], accepted=not invalid_utf8)
            if invalid_utf8:
                self.assertEqual(result.returncode, -signal.SIGABRT, result.stderr)
                self.assertNotIn('ERROR: AddressSanitizer', result.stderr)
            else:
                self.assertEqual(result.stdout, vm.stdout)

    def test_wrong_native_signatures_and_array_families_preserve_output(self):
        cases = [
            ('other.so', 'vm_array_sort', 'array', 'array', 'PUSH_I64 1\nARR_LITERAL 1 1'),
            ('', 'vm_array_sort', 'int', 'array', 'PUSH_I64 1\nARR_LITERAL 1 1'),
            ('', 'vm_array_sort', 'array', 'int', 'PUSH_I64 1'),
            ('', 'vm_array_sort', 'array', 'array array', 'PUSH_I64 1\nARR_LITERAL 1 1\nDUP'),
            ('', 'vm_array_sort', 'array', 'array', 'PUSH_I64 1\nARR_LITERAL 1 1\nARR_LITERAL 7 1'),
            ('', 'vm_array_sort', 'array', 'array', 'AGG_PACK 0 0 0 0\nARR_LITERAL 8 1'),
            ('', 'vm_array_sort', 'array', 'array', 'FUNCREF 0\nARR_LITERAL 11 1'),
        ]
        for library, symbol, result, parameters, operands in cases:
            with self.subTest(library=library, parameters=parameters, operands=operands):
                work, module = self.assemble(
                    f'.import "{library}" "{symbol}" {result} {parameters}\n.entry main\n'
                    f'.function main 0 0 0 int 1\n{operands}\nCALL_EXTERN 0\nPOP\n'
                    'PUSH_I64 0\nRET\n.end\n')
                target = work / 'prior.c'
                prior = b'I retain my previous native output.\n'
                target.write_bytes(prior)
                rejected = self.command(work, 'translate-refusal',
                                        [BIN/'nvm2c', module, '-o', target], accepted=False)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertRegex(rejected.stderr, r'(?i)exact builtin host ABI|flat scalar array_sort storage')
                self.assertEqual(target.read_bytes(), prior)

    def test_raw_string_sort_keeps_utf8_array_boundary(self):
        self.exercise_raw('.string bad "\\xc3"\n.import "" "vm_array_sort" array array\n.entry main\n'
            '.function main 0 0 0 int 1\nPUSH_STR bad\nARR_LITERAL 5 1\n'
            'CALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n',
            invalid_utf8=True)

    def test_raw_five_storage_families_preserve_result_shape(self):
        cases = [
            ('PUSH_I64 7\nPUSH_I64 -1\nARR_LITERAL 1 2', 'PUSH_I64 -1\nI64_EQ\nASSERT'),
            ('PUSH_U8 255\nPUSH_U8 0\nARR_LITERAL 2 2', 'PUSH_U8 0\nEQ\nASSERT'),
            ('PUSH_F64 1.5\nPUSH_F64 -2.5\nARR_LITERAL 3 2', 'PUSH_F64 -2.5\nF64_EQ\nASSERT'),
            ('PUSH_BOOL 1\nPUSH_BOOL 0\nARR_LITERAL 4 2', 'BOOL_NOT\nASSERT'),
            ('PUSH_STR z\nPUSH_STR a\nARR_LITERAL 5 2', 'PUSH_STR a\nSTR_EQ\nASSERT'),
        ]
        for values, check in cases:
            with self.subTest(values=values):
                self.exercise_raw('.string a "a"\n.string z "z"\n'
                    '.import "" "vm_array_sort" array array\n.entry main\n'
                    '.function main 0 0 0 int 1\n'+values+'\nCALL_EXTERN 0\n'
                    'PUSH_I64 0\nARR_GET\n'+check+'\nPUSH_I64 0\nRET\n.end\n')
