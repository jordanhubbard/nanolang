"""I construct a checked null opaque carrier through canonical C AOT (#1194).

OPAQUE_NULL must keep its opaque tag (14) and NULL payload in native code:
it casts to empty text, type-checks as opaque (never as INT), compares equal
to itself and to the explicit integer zero, and crosses opaque returns and
foreign opaque parameters as NULL. An integer zero stays INT under TYPE_CHECK.
I refuse nonzero integers at opaque boundaries and preserve both tags at a
mixed opaque/integer join.
"""
from pathlib import Path
import os
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CC = shlex.split(os.environ.get('CC', 'cc'))
MAIN = '.entry main\n.function main 0 1 0 int 1\n'
TAIL = 'PUSH_I64 0\nRET\n.end\n'
LIBRARY = '#include <stdint.h>\nint64_t nl_json_is_null(void *p) { return p == 0; }\n'


class Nvm2cOpaqueNull(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='nano-opaque-null-')
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_cmd(self, args, ok=True):
        result = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=120)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def module(self, text):
        nasm, nvm = self.work / 'in.nasm', self.work / 'in.nvm'
        nasm.write_text(text)
        self.run_cmd([ROOT / 'bin/nanoisa', 'asm', nasm, '-o', nvm])
        self.run_cmd([ROOT / 'bin/nano_vm', '--verify-only', nvm])
        return nvm

    def native(self, nvm):
        source, binary = self.work / 'out.c', self.work / 'native'
        self.run_cmd([ROOT / 'bin/nvm2c', nvm, '-o', source])
        self.run_cmd([*CC, '-std=c11', '-g', '-Wall', '-Wextra', '-Werror',
                      '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                      source, '-o', binary, '-lm',
                      *(['-ldl'] if sys.platform.startswith('linux') else [])])
        return binary, source.read_text()

    def paired(self, text):
        nvm = self.module(text)
        vm = self.run_cmd([ROOT / 'bin/nano_vm', nvm])
        binary, generated = self.native(nvm)
        native = self.run_cmd([binary])
        self.assertEqual(native.stdout, vm.stdout)
        self.assertNotIn('runtime error:', native.stderr)
        return native.stdout, generated

    def extern(self):
        c = self.work / 'opaque_probe.c'
        lib = self.work / ('opaque_probe.dylib' if sys.platform == 'darwin' else 'opaque_probe.so')
        c.write_text(LIBRARY)
        self.run_cmd([*CC, '-std=c11', '-shared', '-fPIC', c, '-o', lib])
        return f'.import "{lib}" "nl_json_is_null" int opaque\n.import_kind 0 artifact\n'

    def test_minimal_cast_prints_empty_line(self):
        stdout, generated = self.paired(MAIN + 'OPAQUE_NULL\nCAST_STRING\nPRINTLN\n' + TAIL)
        self.assertEqual(stdout, '\n')
        self.assertIn('(nmap_value){14, 0, NULL}', generated)

    def test_tag_type_check_and_equality(self):
        body = ('OPAQUE_NULL\nTYPE_CHECK 14\nASSERT\n'
                'OPAQUE_NULL\nTYPE_CHECK 1\nNOT\nASSERT\n'
                'PUSH_I64 0\nTYPE_CHECK 1\nASSERT\n'
                'PUSH_I64 0\nTYPE_CHECK 14\nNOT\nASSERT\n'
                'OPAQUE_NULL\nPUSH_I64 0\nEQ\nASSERT\n'
                'OPAQUE_NULL\nOPAQUE_NULL\nEQ\nASSERT\n'
                'OPAQUE_NULL\nPUSH_I64 1\nEQ\nNOT\nASSERT\n'
                'OPAQUE_NULL\nSTORE_LOCAL 0\nLOAD_LOCAL 0\nTYPE_CHECK 14\nASSERT\n')
        self.paired(MAIN + body + TAIL)

    def test_negative_control_fails_natively(self):
        nvm = self.module(MAIN + 'OPAQUE_NULL\nTYPE_CHECK 1\nASSERT\n' + TAIL)
        self.assertNotEqual(self.run_cmd([ROOT / 'bin/nano_vm', nvm], ok=False).returncode, 0)
        binary, _ = self.native(nvm)
        self.assertNotEqual(self.run_cmd([binary], ok=False).returncode, 0)

    def test_opaque_return_preserves_tag(self):
        stdout, _ = self.paired('.entry main\n.function mk 0 0 0 opaque 1\nOPAQUE_NULL\nRET\n.end\n'
                                + MAIN + 'CALL mk\nDUP\nTYPE_CHECK 14\nASSERT\n'
                                'CAST_STRING\nPRINTLN\n' + TAIL)
        self.assertEqual(stdout, '\n')

    def test_foreign_argument_is_null_and_zero_compat_survives(self):
        body = ('OPAQUE_NULL\nCALL_EXTERN 0\nPUSH_I64 1\nEQ\nASSERT\n'
                'PUSH_I64 0\nDUP\nCALL_EXTERN 0\nPUSH_I64 1\nEQ\nASSERT\n'
                'DUP\nTYPE_CHECK 1\nASSERT\nTYPE_CHECK 14\nNOT\nASSERT\n')
        nvm = self.module(self.extern() + MAIN + body + TAIL)
        self.run_cmd([ROOT / 'bin/nano_vm', nvm])
        self.run_cmd([ROOT / 'bin/nano_vm', '--isolate-ffi', nvm])
        binary, generated = self.native(nvm)
        self.run_cmd([binary])
        self.assertIn('nvalue_require_opaque(a0)', generated)

    def test_nonzero_integer_substitution_is_refused(self):
        cases = (
            ('foreign argument', self.extern() + MAIN + 'PUSH_I64 1\nCALL_EXTERN 0\nPOP\n' + TAIL,
             'I require an opaque value or integer zero for foreign argument 1'),
            ('function return', '.entry main\n.function mk 0 0 0 opaque 1\nPUSH_I64 1\nRET\n.end\n'
             + MAIN + 'CALL mk\nPOP\n' + TAIL, 'Function 0 returned int, expected opaque'),
        )
        for boundary, text, vm_error in cases:
            with self.subTest(boundary=boundary):
                nvm = self.module(text)
                vm_modes = ((), ('--isolate-ffi',)) if boundary == 'foreign argument' else ((),)
                for flags in vm_modes:
                    with self.subTest(flags=flags):
                        vm = self.run_cmd([ROOT / 'bin/nano_vm', *flags, nvm], ok=False)
                        self.assertEqual(vm.returncode, 1, vm.stdout + vm.stderr)
                        self.assertIn(vm_error, vm.stderr)
                binary, _ = self.native(nvm)
                result = self.run_cmd([binary], ok=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('nvalue_require_opaque', result.stderr)

    def test_integer_join_preserves_both_tags(self):
        for condition, expected, other in ((1, 14, 1), (0, 1, 14)):
            with self.subTest(condition=condition):
                self.paired(MAIN + f'PUSH_BOOL {condition}\nJMP_FALSE other\nOPAQUE_NULL\nJMP join\n'
                            'other:\nPUSH_I64 0\njoin:\nDUP\n'
                            f'TYPE_CHECK {expected}\nASSERT\nTYPE_CHECK {other}\nNOT\nASSERT\n' + TAIL)

    def test_unsupported_opcode_preserves_prior_output(self):
        nvm = self.module(MAIN + 'PUSH_I64 7\nPUSH_I64 11\nROLL 1\nPRINTLN\nPRINTLN\n' + TAIL)
        vm = self.run_cmd([ROOT / 'bin/nano_vm', nvm])
        self.assertEqual(vm.stdout, '7\n11\n')
        output = self.work / 'prior.c'
        prior = b'I preserve prior output.\n'
        output.write_bytes(prior)
        result = self.run_cmd([ROOT / 'bin/nvm2c', nvm, '-o', output], ok=False)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('unsupported opcode ROLL (0xF5)', result.stderr)
        self.assertEqual(output.read_bytes(), prior)


if __name__ == '__main__':
    unittest.main()
