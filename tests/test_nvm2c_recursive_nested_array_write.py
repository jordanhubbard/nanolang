"""I resolve late array and scalar storage facts across calls and joins (#1262)."""
import os
from pathlib import Path
import shlex
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get('NANOLANG_NVM2C_TOOLS', ROOT / 'bin'))
NESTED_FACTORY = ROOT / 'tests/fixtures/nvm2c_nested_array_write/main.nano'

PUT = '''fn put(rows: array<array<int>>, i: int, row: array<int>) -> array<array<int>> {
    let mut out: array<array<int>> = rows
    (array_set out i row)
    return out
}
shadow put {
    let rows: array<array<int>> = [[1, 2], [3, 4]]
    let r: array<array<int>> = (put rows 1 [5, 7])
    assert (== (at (at r 1) 1) 7)
}
'''
GROW = '''fn grow(rows: array<array<int>>, n: int) -> array<array<int>> {
    if (== n 0) { return rows } else {
        return (grow (put rows 0 [n, n]) (- n 1))
    }
}
shadow grow { assert (== (at (at (grow [[0, 0]] 3) 0) 0) 1) }
'''
MAIN = '''fn main() -> int {
    let rows: array<array<int>> = %s
    let r: array<array<int>> = (put rows 1 [5, 7])
    return (at (at r 1) 1)
}
shadow main { assert (== (main) 7) }
'''
# The recursive caller leaves put's receiver unknown on an early fact pass.
RECURSIVE = PUT + GROW + MAIN % '(grow [[0, 0], [1, 1]] 2)'
# The same helper with only a direct caller always translated.
DIRECT = PUT + MAIN % '[[0, 0], [1, 1]]'
# I can lower this callerless writer through tagged array storage.
UNCALLED = '''fn put(rows: array<array<int>>, i: int, row: array<int>) -> void {
    let mut out: array<array<int>> = rows
    (array_set out i row)
}
shadow put { (put [[1, 2]] 0 [3, 4]) }
fn main() -> int { return 7 }
shadow main { assert (== (main) 7) }
'''
# I check a row write into scalar storage and a row with conflicting leaf kinds.
BAD_WRITE = '''.entry main
.function main 0 0 0 int 1
%s
PUSH_I64 0
%s
ARR_SET
POP
PUSH_I64 7
RET
.end
'''
BOXED_INTEGER_JOIN = '''fn select(values: HashMap<string,int>, direct: bool) -> int {
    return (cond
        (direct 7)
        (else (map_get values "key")))
}
shadow select {
    let values: HashMap<string,int> = (map_new)
    (map_put values "key" 9)
    assert (== (select values false) 9)
    assert (== (select values true) 7)
}
fn main() -> int {
    let values: HashMap<string,int> = (map_new)
    (map_put values "key" 9)
    if (== (select values false) 9) {
        return (select values true)
    }
    return 1
}
'''


class RecursiveNestedArrayWrite(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix='nvm2c-1262-'))

    def run_tool(self, args, timeout=300, build=False):
        return run_captured(args, timeout=timeout, build=build)

    def module(self, name, text):
        source = self.work / (name + '.nano')
        source.write_text(text)
        return self.compile_module(source, name, status=7)

    def compile_module(self, source, name, *, status, stdout=b''):
        module = self.work / (name + '.nvm')
        result = self.run_tool([BIN / 'nano_virt', source, '--emit-nvm', '-o', module])
        self.assertEqual(result.returncode, 0, result.stderr)
        vm = self.run_tool([BIN / 'nano_vm', module])
        self.assertEqual(vm.returncode, status, vm.stderr)
        self.assertEqual(vm.stdout, stdout)
        return module

    def translate_and_run(self, module, *, status, stdout=b''):
        c_file = module.with_suffix('.c')
        result = self.run_tool([BIN / 'nvm2c', module, '-o', c_file])
        self.assertEqual(result.returncode, 0, result.stderr)
        for opt in ('-O0', '-O2'):
            exe = self.work / (module.stem + opt + '.exe')
            cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc'))
            build = self.run_tool([*cc, '-std=c11', opt, '-fsanitize=address,undefined',
                                   '-fno-sanitize-recover=all', c_file, BIN / 'nano_aot_runtime.o',
                                   '-lm', *native_link_flags(), '-o', exe], build=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            native = self.run_tool([exe])
            self.assertEqual(native.returncode, status, native.stderr)
            self.assertEqual(native.stdout, stdout)

    def test_recursive_caller_translates_and_matches_vm(self):
        self.translate_and_run(self.module('recursive', RECURSIVE), status=7)

    def test_direct_caller_positive_control(self):
        self.translate_and_run(self.module('direct', DIRECT), status=7)

    def test_nonrecursive_nested_factory_translates_and_matches_vm(self):
        module = self.compile_module(NESTED_FACTORY, 'nested-factory', status=0, stdout=b'7\n')
        self.translate_and_run(module, status=0, stdout=b'7\n')

    def test_boxed_integer_join_translates_and_matches_vm(self):
        self.translate_and_run(self.module('boxed-integer', BOXED_INTEGER_JOIN), status=7)

    def test_callerless_write_translates_and_matches_vm(self):
        self.translate_and_run(self.module('uncalled', UNCALLED), status=7)

    def test_incompatible_reachable_writes_preserve_prior_output(self):
        cases = (
            ('scalar-receiver', 'PUSH_BOOL 1\nARR_LITERAL 4 1', 'PUSH_I64 7\nARR_LITERAL 1 1',
             b'ARR_SET element representation mismatch'),
            ('nested-receiver', 'PUSH_I64 1\nARR_LITERAL 1 1\nARR_LITERAL 7 1',
             'PUSH_BOOL 1\nARR_LITERAL 4 1', b'invalid aggregate shape constraints during ARR_SET'),
        )
        for name, receiver, row, diagnostic in cases:
            with self.subTest(name=name):
                source = self.work / (name + '.nasm')
                source.write_text(BAD_WRITE % (receiver, row))
                module = source.with_suffix('.nvm')
                assembled = self.run_tool([BIN / 'nanoisa', 'asm', source, '-o', module])
                self.assertEqual(assembled.returncode, 0, assembled.stderr)
                output = module.with_suffix('.c')
                prior = b'/* I retain prior C output. */\n'
                output.write_bytes(prior)
                result = self.run_tool([BIN / 'nvm2c', module, '-o', output])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)
                self.assertEqual(output.read_bytes(), prior)


if __name__ == '__main__':
    unittest.main()
