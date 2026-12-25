"""I translate a stack join of one declared record whose integer field comes
from a typed array read in one branch and from a helper's exact record in the
other (#1154).

`nano_virt` lowers a `cond` expression to a stack join. The array branch packs
the ARR_GET carrier (a tagged value with an int payload) into field 0; the
helper branch returns the same record with an exact INT field 0. Before #1154
nvm2c refused with `incompatible aggregate fields at a join` in either branch
order although the C seed and the VM run the program. I widen only that
tagged/exact-scalar record-field pair; the directed shape conversion keeps the
payload constraint, and record arrays, maps, and every other field difference
keep their refusal.
"""
import os
import re
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get('NANOLANG_NVM2C_TOOLS', ROOT / 'bin'))

ARRAY_BRANCH = 'Cell { value: (at values (note "read" i)), label: (+ "array-" (int_to_string i)) }'
HELPER_BRANCH = '(make_cell (note "seed" i))'

TEMPLATE = '''struct Cell { value: int, label: string }

fn note(tag: string, n: int) -> int {
    (println (+ tag (+ ":" (int_to_string n))))
    return n
}

shadow note { assert (== (note "shadow" 4) 4) }

fn make_cell(seed: int) -> Cell {
    return Cell { value: (* seed 2), label: (+ "helper-" (int_to_string seed)) }
}

shadow make_cell { assert (== (make_cell 3).value 6) }

fn pick(values: array<int>, i: int, use_array: bool) -> Cell {
    let c: Cell = (cond
        (FIRST_GUARD FIRST)
        (else SECOND))
    return c
}

shadow pick {
    let xs: array<int> = [10, 20, 30]
    assert (== (pick xs 1 true).value 20)
    assert (== (pick xs 4 false).value 8)
}

fn main() -> int {
    let xs: array<int> = [10, 20, 30]
    let a: Cell = (pick xs 2 true)
    let b: Cell = (pick xs 5 false)
    (println (+ a.value b.value))
    (println a.label)
    (println b.label)
    let c: Cell = (pick xs LAST_INDEX true)
    (println c.value)
    return 0
}

shadow main { assert (== (main) 0) }
'''


def witness(array_first, last_index=0):
    if array_first:
        guard, first, second = 'use_array', ARRAY_BRANCH, HELPER_BRANCH
    else:
        guard, first, second = '(not use_array)', HELPER_BRANCH, ARRAY_BRANCH
    return (TEMPLATE.replace('FIRST_GUARD', guard).replace('FIRST', first)
            .replace('SECOND', second).replace('LAST_INDEX', str(last_index)))


# Present reads: index 2 -> 30, helper seed 5 -> 10, then index 0 -> 10.
PRESENT = b'read:2\nseed:5\n40\narray-2\nhelper-5\nread:0\n10\n'
# Missing read: index 7 is outside the three elements. The raw ARR_GET
# carrier keeps the missing (void) tag through the join on both the VM and
# native routes; the C seed's source bounds panic is the separate #1303.
MISSING = b'read:2\nseed:5\n40\narray-2\nhelper-5\nread:7\nvoid\n'


class RecordFieldArrayJoin(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix='nvm2c-1154-'))

    def produce(self, name, text):
        source = self.work / f'{name}.nano'
        source.write_text(text)
        module = source.with_suffix('.nvm')
        result = run_captured([BIN / 'nano_virt', source, '--emit-nvm', '-o', module],
                              timeout=600, cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stderr)
        return module

    def native(self, module, sanitize):
        c_file = module.with_suffix('.c')
        result = run_captured([BIN / 'nvm2c', module, '-o', c_file], timeout=600)
        self.assertEqual(result.returncode, 0, result.stderr)
        exe = module.with_suffix('.asan' if sanitize else '.exe')
        cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc'))
        flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-g'] if sanitize else []
        build = run_captured([*cc, '-std=c11', '-O0', *flags, c_file, BIN / 'nano_aot_runtime.o',
                              '-lm', *native_link_flags(), '-o', exe], timeout=900, build=True)
        self.assertEqual(build.returncode, 0, build.stderr)
        return c_file.read_text(), exe

    def run_exe(self, exe):
        env = {**os.environ, 'ASAN_OPTIONS': 'halt_on_error=1:detect_leaks=0',
               'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
        return run_captured([exe], timeout=300, env=env)

    def test_both_branch_orders_match_vm_with_present_and_missing_reads(self):
        for array_first in (True, False):
            with self.subTest(array_first=array_first):
                module = self.produce(f'order{int(array_first)}', witness(array_first))
                vm = run_captured([BIN / 'nano_vm', module], timeout=300)
                self.assertEqual((vm.returncode, vm.stdout), (0, PRESENT), vm.stderr)
                generated, exe = self.native(module, sanitize=False)
                # The ARR_GET carrier is packed as a tagged field with its
                # runtime payload tag; the helper's exact field is joined
                # without rewriting its storage.
                self.assertEqual(generated.count('.k[0] = 8;'), 1)
                self.assertEqual(generated.count('.vk[0] = v['), 1)
                native = self.run_exe(exe)
                self.assertEqual((native.returncode, native.stdout), (0, PRESENT), native.stderr)
                _, asan = self.native(module, sanitize=True)
                checked = self.run_exe(asan)
                self.assertEqual((checked.returncode, checked.stdout), (0, PRESENT), checked.stderr)

                missing = self.produce(f'missing{int(array_first)}', witness(array_first, 7))
                vm = run_captured([BIN / 'nano_vm', missing], timeout=300)
                self.assertEqual((vm.returncode, vm.stdout), (0, MISSING), vm.stderr)
                _, asan = self.native(missing, sanitize=True)
                checked = self.run_exe(asan)
                self.assertEqual((checked.returncode, checked.stdout), (0, MISSING), checked.stderr)
                self.assertNotIn(b'AddressSanitizer', checked.stderr)
                self.assertNotIn(b'runtime error', checked.stderr)

    def test_malformed_and_proved_shape_joins_still_refuse(self):
        module = self.produce('base', witness(True))
        dump = subprocess.run([str(BIN / 'nanoisa'), 'dump', str(module)],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(dump.returncode, 0, dump.stderr)
        text = dump.stdout
        # The array branch: values, (note "read" i), ARR_GET.
        reads = re.findall(r'  LOAD_LOCAL 0\n  PUSH_STR \d+\n  LOAD_LOCAL 1\n  CALL 0\n  ARR_GET\n', text)
        self.assertEqual(len(reads), 1, text)
        read = reads[0]
        literal = '  PUSH_I64 10\n  PUSH_I64 20\n  PUSH_I64 30\n  ARR_LITERAL 1 3\n'
        self.assertEqual(text.count(literal), 1, text)
        cases = {
            # A string array read cannot fill the proved int payload.
            'string_payload': (text.replace(literal, '  PUSH_STR 0\n' * 3 + '  ARR_LITERAL 5 3\n'),
                               'cannot convert aggregate storage'),
            # An array aggregate is not a scalar field member.
            'array_field': (text.replace(read, '  LOAD_LOCAL 0\n'),
                            'incompatible aggregate fields at a join'),
            # An exact bool is not the exact int of the other producer.
            'bool_field': (text.replace(read, '  PUSH_BOOL 1\n'),
                           'incompatible aggregate fields at a join'),
        }
        for label, (assembly, refusal) in cases.items():
            with self.subTest(case=label):
                self.assertNotEqual(assembly, text)
                nasm = self.work / f'{label}.nasm'
                nasm.write_text(assembly)
                bad = nasm.with_suffix('.nvm')
                result = run_captured([BIN / 'nanoisa', 'asm', nasm, '-o', bad], timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
                vm = run_captured([BIN / 'nano_vm', bad], timeout=300)
                self.assertNotEqual(vm.returncode, 0)
                c_file = bad.with_suffix('.c')
                prior = b'prior generated C\0'
                for existing in (False, True):
                    with self.subTest(existing_output=existing):
                        if existing:
                            c_file.write_bytes(prior)
                        result = run_captured([BIN / 'nvm2c', bad, '-o', c_file], timeout=600)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(refusal, result.stderr.decode())
                        if existing:
                            self.assertEqual(c_file.read_bytes(), prior)
                        else:
                            self.assertFalse(c_file.exists())


if __name__ == '__main__':
    unittest.main()
