"""I spell NanoISA constant operands as C in pure NanoLang (#1142).

`src_nano/nvm2c/c_literals.nano` is the first C-emission component of my
NanoLang translator. It owns the C spelling of PUSH_STR, PUSH_I64, PUSH_F64,
PUSH_BOOL, PUSH_U8, ENUM_VAL, FUNCREF, PUSH_VOID and OPAQUE_NULL operands,
including the embedded-NUL refusal. Nothing here calls the C translator.

I build the component's driver through NanoISA and run it two ways: in NanoVM,
and as a standalone native program that `nvm2c` translates and the host C
compiler links. Both must print identical text. I then assemble modules whose
operands cover escapes, UTF-8, the signed extremes, NaN payloads, negative zero
and subnormals, let the reference `bin/nvm2c` translate them, and require the
pure spelling of every operand to equal the reference line byte for byte. The
reference refusal of an embedded NUL must match my refusal text, and the
reference must keep the exact formats my tagged-value spellings mirror.
"""
import os
from pathlib import Path
import re
import shlex
import struct
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get('NANOLANG_NVM2C_TOOLS', ROOT / 'bin'))
DRIVER = ROOT / 'tests/nvm2c_c_literal_driver.nano'
REFERENCE = ROOT / 'src/nanoisa/nvm2c.c'
NUL_REFUSAL = 'PUSH_STR: embedded NUL is not in the nvm2c subset'

# (string bytes, i64 operand, f64 bits, bool operand, u8 operand)
CASES = [
    (b'', 0, '0000000000000000', 0, 0),
    (b'hi', 1, '3fb999999999999a', 1, 255),
    (b'a"b\\c?d', -1, '8000000000000000', 7, 1),
    (b'\n\t\r', 9223372036854775807, '7ff0000000000000', 255, 128),
    ('é→€'.encode(), -9223372036854775808, 'fff8000000000001', 0, 63),
    (b'\x01\x1f\x7f\x80\xff7', -9223372036854775807, '0000000000000001', 2, 34),
    (b'??=trigraph 0123', 4294967296, 'c00921fb54442d18', 1, 92),
    (bytes(range(1, 256)), -4294967297, '7fefffffffffffff', 1, 127),
]

MODULE = '''.string "main"
.string "{text}"

.entry 0

.function main 0 0 0 int 1
  PUSH_STR 1
  PRINTLN
  PUSH_I64 {i64}
  PRINTLN
  PUSH_F64 bits:{f64}
  PRINTLN
  PUSH_BOOL {boolean}
  PRINTLN
  PUSH_U8 {u8}
  PRINTLN
  PUSH_I64 0
  RET
.end
'''
ASSIGNMENT = re.compile(r'^\s+([stfv])\[\d+\] = (.*);$')


def asm_text(data):
    return ''.join(f'\\x{b:02x}' for b in data)


def driver_args(data, i64, f64, boolean, u8):
    return [f'S:{data.hex()}', 'I:' + struct.pack('<q', i64).hex(),
            'F:' + bytes.fromhex(f64)[::-1].hex(), f'B:{boolean}', f'U:{u8}']


class PureCLiterals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='nvm2c-literals-')
        cls.work = Path(cls.temp.name)
        module = cls.work / 'driver.nvm'
        cls.check([BIN / 'nano_virt', DRIVER, '--emit-nvm', '-o', module], cwd=ROOT)
        c_file = cls.work / 'driver.c'
        cls.check([BIN / 'nvm2c', module, '-o', c_file])
        native = cls.work / 'driver'
        cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc'))
        cls.check([*cc, '-std=c11', '-O0', c_file, BIN / 'nano_aot_runtime.o', '-lm',
                   *native_link_flags(), '-o', native], build=True)
        cls.module = module
        cls.native = native

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @staticmethod
    def check(args, timeout=600, **kwargs):
        result = run_captured(args, timeout=timeout, **kwargs)
        out = result.stdout.decode() if isinstance(result.stdout, bytes) else result.stdout
        err = result.stderr.decode() if isinstance(result.stderr, bytes) else result.stderr
        if result.returncode != 0:
            raise AssertionError(f'{args} exited {result.returncode}\n{out}\n{err}')
        return out

    def pure(self, args):
        vm = self.check([BIN / 'nano_vm', self.module, '--', *args], timeout=300)
        native = self.check([self.native, *args], timeout=300)
        self.assertEqual(vm, native, 'NanoVM and native driver routes disagree')
        return vm.splitlines()

    def reference(self, name, data, i64, f64, boolean, u8):
        asm = self.work / f'{name}.nasm'
        asm.write_text(MODULE.format(text=asm_text(data), i64=i64, f64=f64,
                                     boolean=boolean, u8=u8))
        module = self.work / f'{name}.nvm'
        self.check([BIN / 'nanoisa', 'asm', asm, '-o', module])
        return run_captured([BIN / 'nvm2c', module, '-o', self.work / f'{name}.c'],
                            timeout=300), self.work / f'{name}.c'

    def test_operands_match_reference_translator(self):
        for index, case in enumerate(CASES):
            with self.subTest(case=index):
                result, c_file = self.reference(f'case{index}', *case)
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = [m.groups() for m in map(ASSIGNMENT.match,
                                                 c_file.read_text().splitlines()) if m]
                # Reference order: string, i64, f64, bool, u8, then the return 0.
                self.assertEqual([kind for kind, _ in lines], ['s', 't', 'f', 't', 'v', 't'])
                expected = [text for _, text in lines[:5]]
                self.assertEqual(self.pure(driver_args(*case)), expected)
                self.assertEqual(lines[5][1], '0LL')

    def test_embedded_nul_refusal_matches_reference(self):
        for index, data in enumerate([b'\x00', b'a\x00b', b'abc\x00']):
            with self.subTest(case=index):
                result, c_file = self.reference(f'nul{index}', data, 0, '0' * 16, 0, 0)
                stderr = result.stderr.decode() if isinstance(result.stderr, bytes) else result.stderr
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(NUL_REFUSAL, stderr)
                self.assertFalse(c_file.exists(), 'the reference published refused output')
                self.assertEqual(self.pure([f'S:{data.hex()}']), [f'REFUSE {NUL_REFUSAL}'])

    def test_short_numeric_operands_refused(self):
        self.assertEqual(self.pure(['I:01', 'F:']),
                         ['REFUSE PUSH_I64: operand is not 8 bytes',
                          'REFUSE PUSH_F64: operand is not 8 bytes'])

    def test_tagged_values_mirror_reference_formats(self):
        source = REFERENCE.read_text()
        for fmt in ['"(nmap_value){%u, %u, NULL}", TAG_FUNCTION', '"(nmap_value){9, %u, NULL}"',
                    '"(nmap_value){2, %u, NULL}"', '"(nmap_value){0, 0, NULL}"',
                    '"(nmap_value){14, 0, NULL}"', '"%dLL", ins.operands[0].u8 ? 1 : 0',
                    '"(-9223372036854775807LL - 1LL)"', '"%lldLL"',
                    '"nf64_from_bits(UINT64_C(0x%016llx))"']:
            self.assertIn(fmt, source)
        self.assertIn('TAG_FUNCTION = 0x0B', (ROOT / 'src/nanoisa/isa.h').read_text())
        self.assertEqual(self.pure(['E:65535', 'R:4294967295', 'V', 'N']),
                         ['(nmap_value){9, 65535, NULL}', '(nmap_value){11, 4294967295, NULL}',
                          '(nmap_value){0, 0, NULL}', '(nmap_value){14, 0, NULL}'])

    def test_component_does_not_use_the_c_translator(self):
        text = (ROOT / 'src_nano/nvm2c/c_literals.nano').read_text()
        self.assertNotIn('extern', text)
        self.assertNotIn('unsafe', text)
        self.assertNotIn('module "', text)


if __name__ == '__main__':
    unittest.main()
