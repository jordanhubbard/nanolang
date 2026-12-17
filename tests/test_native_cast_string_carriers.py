"""I match the VM OP_CAST_STRING empty-text contract on every native carrier (#1193).

The VM keeps STRING, converts U8/INT/FLOAT/BOOL, and consumes every other tag
to produce empty text. I check raw NanoISA through the verifier, the VM and
fail-stop ASan/UBSan native products, and that the consumed operand's effects
still run exactly once and in order.
"""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

HEADER = '.types 2 0 0\n.string empty ""\n.string word "kept"\n.string seven "7"\n' \
         '.string yes "true"\n.string half "1.5"\n'

CARRIERS = {
    'int_array': 'PUSH_I64 7\nARR_LITERAL 1 1\n',
    'empty_int_array': 'ARR_NEW 1\n',
    'string_array': 'PUSH_STR word\nARR_LITERAL 5 1\n',
    'bool_array': 'PUSH_BOOL 1\nARR_LITERAL 4 1\n',
    'float_array': 'PUSH_F64 1.5\nARR_LITERAL 3 1\n',
    'nested_array': 'PUSH_I64 7\nARR_LITERAL 1 1\nARR_LITERAL 7 1\n',
    'empty_nested_array': 'ARR_NEW 1\nARR_LITERAL 7 1\n',
    'record': 'PUSH_I64 7\nAGG_PACK 0 0 0 1\n',
    'record_array': 'PUSH_I64 7\nAGG_PACK 0 0 0 1\nARR_LITERAL 8 1\n',
    'map': 'HM_NEW 5 1\nPUSH_STR word\nPUSH_I64 2\nHM_SET\n',
    'function': 'FUNCREF leaf\n',
    'closure': 'PUSH_I64 41\nCLOSURE_NEW cap 1\n',
    'function_array': 'FUNCREF leaf\nARR_LITERAL 15 1\n',
}

RETURNS = {'record': 'struct', 'map': 'hashmap', 'function': 'function', 'closure': 'closure'}

SCALARS = {
    'int': ('PUSH_I64 7\n', 'seven'),
    'bool': ('PUSH_BOOL 1\n', 'yes'),
    'float': ('PUSH_F64 1.5\n', 'half'),
    'string': ('PUSH_STR word\n', 'word'),
}

LEAF = ('.function leaf 1 1 0 int 1\nLOAD_LOCAL 0\nRET\n.end\n'
        '.function cap 0 0 1 int 1\nLOAD_UPVALUE 0 0\nRET\n.end\n')


def run(args):
    return subprocess.run(list(map(str, args)), cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env={**os.environ, 'ASAN_OPTIONS': 'halt_on_error=1',
                               'UBSAN_OPTIONS': 'halt_on_error=1'})


class CastStringCarriers(unittest.TestCase):
    def checked(self, args):
        r = run(args)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r

    def paired(self, text):
        with tempfile.TemporaryDirectory(prefix='nano-cast-string-') as d:
            p = Path(d)
            asm, mod, src, exe = p / 'in.nasm', p / 'in.nvm', p / 'out.c', p / 'out'
            asm.write_text(text)
            self.checked([ROOT / 'bin/nanoisa', 'asm', asm, '-o', mod])
            self.checked([ROOT / 'bin/nano_vm', '--verify-only', mod])
            vm = self.checked([ROOT / 'bin/nano_vm', mod])
            self.checked([ROOT / 'bin/nvm2c', mod, '-o', src])
            self.checked([os.environ.get('CC', 'cc'), '-std=c11', '-O1', '-Wall', '-Wextra', '-Werror',
                          '-fsanitize=address,undefined', '-fno-sanitize-recover=all', src, '-o', exe])
            native = self.checked([exe])
            self.assertEqual(vm.stdout, native.stdout)
            return vm.stdout

    def test_non_scalar_carriers_yield_empty_text(self):
        for name, push in CARRIERS.items():
            with self.subTest(carrier=name):
                text = HEADER + '.entry main\n.function main 0 0 0 int 1\n' + push
                text += 'CAST_STRING\nDUP\nSTR_LEN\nPUSH_I64 0\nI64_EQ\nASSERT\n'
                text += 'PUSH_STR empty\nEQ\nASSERT\nPUSH_I64 0\nRET\n.end\n' + LEAF
                self.paired(text)

    def test_scalar_neighbors_keep_their_conversion(self):
        for name, (push, expected) in SCALARS.items():
            with self.subTest(scalar=name):
                text = HEADER + '.entry main\n.function main 0 0 0 int 1\n' + push
                text += f'CAST_STRING\nPUSH_STR {expected}\nEQ\nASSERT\nPUSH_I64 0\nRET\n.end\n' + LEAF
                self.paired(text)

    def test_consumed_operand_effects_run_once_in_order(self):
        for name, push in CARRIERS.items():
            with self.subTest(carrier=name):
                text = HEADER + '.entry main\n.function main 0 0 0 int 1\n'
                text += 'PUSH_I64 0\nSTORE_GLOBAL 0\nCALL make\nCAST_STRING\nPUSH_STR empty\nEQ\nASSERT\n'
                text += 'PUSH_STR word\nPRINTLN\n'
                text += 'LOAD_GLOBAL 0\nPUSH_I64 1\nI64_EQ\nASSERT\nPUSH_I64 0\nRET\n.end\n'
                kind = RETURNS.get(name, 'array')
                text += f'.function make 0 0 0 {kind} 1\nPUSH_STR seven\nPRINTLN\n'
                text += 'LOAD_GLOBAL 0\nPUSH_I64 1\nI64_ADD\nSTORE_GLOBAL 0\n' + push + 'RET\n.end\n' + LEAF
                self.assertEqual(self.paired(text), '7\nkept\n')

    def test_malformed_cast_still_refuses(self):
        with tempfile.TemporaryDirectory(prefix='nano-cast-string-bad-') as d:
            p = Path(d)
            asm, mod = p / 'in.nasm', p / 'in.nvm'
            asm.write_text('.entry main\n.function main 0 0 0 int 1\nCAST_STRING\nPOP\nPUSH_I64 0\nRET\n.end\n')
            built = run([ROOT / 'bin/nanoisa', 'asm', asm, '-o', mod])
            if built.returncode == 0:
                self.assertNotEqual(run([ROOT / 'bin/nano_vm', '--verify-only', mod]).returncode, 0)
                self.assertNotEqual(run([ROOT / 'bin/nvm2c', mod, '-o', p / 'out.c']).returncode, 0)

    def test_original_collection_body_as_active_main(self):
        """The unchanged test_hashmap_set_advanced shadow body runs as main."""
        original = (ROOT / 'tests/test_hashmap_set_advanced.nano').read_text()
        body = original.split('shadow main {\n', 1)[1].rstrip().rstrip('}').rstrip()
        fixture = ROOT / 'tests/fixtures/cast_string/hashmap_set_advanced_active.nano'
        self.assertIn(body, fixture.read_text())
        self.assertIn('(to_string ks1) (to_string ks2)', body)
        with tempfile.TemporaryDirectory(prefix='nano-cast-string-src-') as d:
            p = Path(d)
            mod, src, exe = p / 'in.nvm', p / 'out.c', p / 'out'
            built = run([ROOT / 'bin/nano_virt', fixture, '--emit-nvm', '-o', mod])
            if built.returncode != 0:
                # The source family for std collections lands with #1127; until
                # then I report the producer's exact refusal, not a pass.
                self.skipTest('source producer refused before CAST_STRING (#1127): ' +
                              (built.stderr.strip().splitlines() or ['?'])[-1])
            vm = self.checked([ROOT / 'bin/nano_vm', mod])
            self.checked([ROOT / 'bin/nvm2c', mod, '-o', src])
            self.checked([os.environ.get('CC', 'cc'), '-std=c11', '-O1', '-Wall', '-Wextra', '-Werror',
                          '-fsanitize=address,undefined', '-fno-sanitize-recover=all', src, '-o', exe])
            self.assertEqual(vm.stdout, self.checked([exe]).stdout)


if __name__ == '__main__':
    unittest.main()
