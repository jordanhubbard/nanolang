"""I keep nested-array record results that share a type with an empty factory (#1204).

I run each valid case through the native C compiler and check each producer's
module in NanoVM and under ASan/UBSan after C AOT translation. I include my
native Stage 2 producer when NANOLANG_TRANSLATOR_SOURCE_COMPILER names it.
I check flat and nested input, direct and sliced returns, record, string and integer
elements, and empty-record factory branches in both orders. Each selected
frontend must refuse a wrong element type and preserve the prior module.
"""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def source(nested, sliced, factory, first, element='int'):
    zero = '"a"' if element == 'string' else '7'
    one = '"b"' if element == 'string' else '8'
    put = '"z"' if element == 'string' else '9'
    zero_expected, one_expected, put_expected = zero, one, put
    declaration = ''
    project = ''
    if element == 'Item':
        declaration = 'struct Item { value: int }\n'
        project = '.value'
        zero, one, put = (f'Item {{ value: {value} }}' for value in (zero, one, put))
    rows_type = f'array<array<{element}>>' if nested else f'array<{element}>'
    rows = f'[[{zero},{one}]]' if nested else f'[{zero},{one}]'
    empty = f'array_new 0 {zero}' if element == 'string' else ''
    select = '(at data.rows 0)' if nested else 'data.rows'
    if sliced:
        select = f'(array_slice {select} 0 2)'
    row = '(at data.rows 0)' if nested else 'data.rows'
    blank_fields = f'({empty})' if empty else '[]'
    blank_rows = f'({empty})' if empty and not nested else '[]'
    eq = 'str_equals' if element == 'string' else '=='
    check_empty = '(== (array_length data.rows) 0)'
    early = f' if {check_empty} {{ return (blank) }}\n' if factory and first else ''
    late = f' if {check_empty} {{ return (blank) }}\n' if factory and not first else ''
    if factory and not first:
        body = (f' if (not {check_empty}) {{\n  let values: array<{element}> = {select}\n'
                f'  return Reply {{ fields: values }}\n }}\n' + late +
                ' return (blank)\n')
    else:
        body = early + (f' let values: array<{element}> = {select}\n'
                        ' return Reply { fields: values }\n')
    alias_expect = zero_expected if sliced else put_expected
    empty_main = ''
    if factory:
        empty_main = (f' let none: Reply = (select_rows Data {{ rows: {blank_rows} }})\n'
                      ' assert (== (array_length none.fields) 0)\n')
    return f'''{declaration}struct Data {{ rows: {rows_type} }}
struct Reply {{ fields: array<{element}> }}
fn blank() -> Reply {{ return Reply {{ fields: {blank_fields} }} }}
shadow blank {{ assert (== (array_length (blank).fields) 0) }}
fn select_rows(data: Data) -> Reply {{
{body}}}
shadow select_rows {{ assert ({eq} (at (select_rows Data {{ rows: {rows} }}).fields 0){project} {zero_expected}) }}
fn main() -> int {{
 let data: Data = Data {{ rows: {rows} }}
 let answer: Reply = (select_rows data)
 assert (== (array_length answer.fields) 2)
 (array_set answer.fields 0 {put})
 assert ({eq} (at {row} 0){project} {alias_expect})
 assert ({eq} (at answer.fields 0){project} {put_expected})
 assert ({eq} (at answer.fields 1){project} {one_expected})
{empty_main} return 0
}}
shadow main {{ assert (== (main) 0) }}
'''


CASES = [
    (nested, sliced, factory, first, element)
    for element in ('int', 'string', 'Item')
    for nested in (False, True)
    for sliced in (False, True)
    for factory, first in ((False, True), (True, True), (True, False))
]


class NestedArrayRecordResults(unittest.TestCase):
    def setUp(self):
        self.producers = {'c': ROOT / 'bin/nano_virt'}
        stage2 = os.environ.get('NANOLANG_TRANSLATOR_SOURCE_COMPILER')
        if stage2:
            self.producers['nanolang'] = Path(stage2).resolve(strict=True)

    def command(self, command, expect=0):
        result = subprocess.run(list(map(str, command)), cwd=ROOT,
                                capture_output=True, text=True, timeout=600)
        if expect == 0:
            self.assertEqual(result.returncode, 0, ' '.join(map(str, command)) + '\n' +
                             result.stdout + result.stderr)
        else:
            self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_valid_matrix_translates_and_executes(self):
        cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc'))
        for case in CASES:
            with self.subTest(case=case), tempfile.TemporaryDirectory(prefix='nano-1204-') as tmp:
                work = Path(tmp)
                program = work / 'case.nano'
                program.write_text(source(*case))
                native = work / 'native'
                self.command([ROOT/'bin/nanoc_c', program, '-o', native])
                self.command([native])
                for label, producer in self.producers.items():
                    with self.subTest(producer=label):
                        module = work / f'{label}.nvm'
                        c = module.with_suffix('.c')
                        binary = module.with_suffix('.native')
                        self.command([producer, program, '--emit-nvm', '-o', module])
                        self.command([ROOT/'bin/nano_vm', '--verify-only', module])
                        self.command([ROOT/'bin/nano_vm', module])
                        self.command([ROOT/'bin/nvm2c', module, '-o', c])
                        self.command([*cc, '-std=c11', '-Wall', '-Wextra', '-Werror',
                                      '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                                      c, ROOT/'bin/nano_aot_runtime.o', '-lm', '-o', binary])
                        self.command([binary])

    def test_wrong_element_is_refused_and_prior_module_kept(self):
        with tempfile.TemporaryDirectory(prefix='nano-1204-wrong-') as tmp:
            work = Path(tmp)
            for element, wrong in [('int', 'string'), ('Item', 'Other')]:
                program = work / f'wrong-{element}.nano'
                declaration = 'struct Other { text: string }\n' if element == 'Item' else ''
                program.write_text(declaration + source(True, False, True, True, element).replace(
                    f'let values: array<{element}> = (at data.rows 0)',
                    f'let values: array<{wrong}> = (at data.rows 0)'))
                for label, producer in self.producers.items():
                    with self.subTest(element=element, producer=label):
                        module = work / f'wrong-{element}-{label}.nvm'
                        prior = b'prior module bytes\0\xff\n'
                        module.write_bytes(prior)
                        refused = self.command([producer, program, '--emit-nvm', '-o', module], expect=1)
                        self.assertRegex(refused.stdout + refused.stderr, r'(?i)type|mismatch|expected')
                        self.assertEqual(module.read_bytes(), prior)


if __name__ == '__main__':
    unittest.main()
