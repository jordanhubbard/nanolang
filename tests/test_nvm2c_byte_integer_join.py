"""I translate accepted INT/U8 control-flow joins written to integer arrays (#1148).

`nano_virt` stores either a byte element or an integer word in one `int`
local, then appends or assigns that local into `array<int>`. Before #1148 my C
translator refused at ARR_PUSH with conflicting aggregate shape kinds
`int/numeric`: the joined carrier reused the INT|FLOAT leaf. It now owns an exact
INT|U8 leaf, the integer element stays exact, and emission widens only those
checked writes with `nvalue_require_byte_integer`.

Each fixture runs through the C producer (`nano_virt`) and, when built, the
NanoLang producer (`nanoisa_emit.nano` compiled by `nanoc_c`), in NanoVM and as
native C, and must print the same lines. A module with exact writes compiles
with strict unused-function diagnostics and omits the widened helper. An
INT|FLOAT join written to the same integer array keeps its refusal.
"""
import os
from pathlib import Path
import shlex
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get('NANOLANG_NVM2C_TOOLS', ROOT / 'bin'))
FIXTURES = ROOT / 'tests/fixtures/nvm2c_byte_integer_join'
EXPECTED = {
    'gather': '255\n',
    'decode': '255\n0\n256\n4\n70000\n255\n70000\n',
}
# Checked writes per C-producer module: gather's push, plus (in decode.nano,
# which also defines gather) decode's push and in-place set.
WIDENED = {'gather': 1, 'decode': 3}
INVALID_TYPE = '''fn pick(floats: array<float>, from_float: bool) -> array<int> {
    let mut value: int = 0
    if from_float { set value (at floats 0) }
    let mut values: array<int> = []
    set values (array_push values value)
    return values
}
shadow pick { assert (== (array_length (pick [1.5] false)) 1) }
fn main() -> int { return 0 }
'''


class ByteIntegerJoin(unittest.TestCase):
    emitter = None

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='nvm2c-1148-')
        cls.work = Path(cls.temp.name)
        compiler = BIN / 'nanoc_c'
        if os.environ.get('NANO_SKIP_NANOLANG_PRODUCER') == '1' or not compiler.exists():
            return
        emitter = cls.work / 'nanoisa-emit'
        # Dependency shadows of the self-hosted front end are qualified elsewhere.
        result = run_captured([compiler, '--root-shadows-only', ROOT / 'src_nano/nanoisa_emit.nano',
                               '-o', emitter], timeout=1800, cwd=ROOT)
        if result.returncode != 0:
            raise AssertionError(f'I cannot build the NanoLang producer:\n{result.stderr[-4000:]}')
        cls.emitter = emitter

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def ok(self, args, timeout=600, **kwargs):
        result = run_captured(args, timeout=timeout, **kwargs)
        self.assertEqual(result.returncode, 0, f'{args}\n{result.stdout!r}\n{result.stderr!r}')
        out = result.stdout
        return out.decode() if isinstance(out, bytes) else out

    def modules(self, name):
        source = FIXTURES / f'{name}.nano'
        c_module = self.work / f'{name}-c.nvm'
        self.ok([BIN / 'nano_virt', source, '--emit-nvm', '-o', c_module], cwd=ROOT)
        yield 'c', c_module
        if self.emitter is None:
            return
        asm = self.work / f'{name}-nano.nasm'
        nano_module = self.work / f'{name}-nano.nvm'
        self.ok([self.emitter, source, '-o', asm], cwd=ROOT)
        self.ok([BIN / 'nanoisa', 'asm', asm, '-o', nano_module])
        yield 'nano', nano_module

    def native(self, module):
        c_file = module.with_suffix('.c')
        self.ok([BIN / 'nvm2c', module, '-o', c_file])
        exe = module.with_suffix('.exe')
        cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc'))
        self.ok([*cc, '-std=c11', '-O0', '-Werror=unused-function',
                 c_file, BIN / 'nano_aot_runtime.o', '-lm',
                 *native_link_flags(), '-o', exe], build=True)
        return c_file.read_text(), self.ok([exe], timeout=300)

    def test_accepted_joins_match_vm_and_native(self):
        for name, expected in EXPECTED.items():
            for producer, module in self.modules(name):
                with self.subTest(fixture=name, producer=producer):
                    self.assertEqual(self.ok([BIN / 'nano_vm', module], timeout=300), expected)
                    generated, native = self.native(module)
                    self.assertEqual(native, expected)
                    widened = generated.count('nvalue_require_byte_integer(v[')
                    if producer == 'c':
                        self.assertEqual(widened, WIDENED[name])
                    self.assertNotIn('nvalue_require_byte_integer(f[', generated)

    def test_exact_writes_omit_widened_helper(self):
        for producer, module in self.modules('exact_writes'):
            with self.subTest(producer=producer):
                expected = '42\n17\n'
                self.assertEqual(self.ok([BIN / 'nano_vm', module]), expected)
                generated, native = self.native(module)
                self.assertEqual(native, expected)
                self.assertIn('nvalue_require_int(', generated)
                self.assertNotIn('nvalue_require_byte_integer', generated)

    def test_integer_float_join_keeps_refusal(self):
        module = next(self.modules('gather'))[1]
        dump = self.ok([BIN / 'nanoisa', 'dump', module])
        byte_read = '  LOAD_LOCAL 0\n  PUSH_I64 0\n  ARR_GET\n  STORE_LOCAL 2\n'
        self.assertEqual(dump.count(byte_read), 1)
        asm = self.work / 'float-join.nasm'
        asm.write_text(dump.replace(byte_read, '  PUSH_F64 1.5\n  STORE_LOCAL 2\n'))
        float_module = self.work / 'float-join.nvm'
        self.ok([BIN / 'nanoisa', 'asm', asm, '-o', float_module])
        self.ok([BIN / 'nano_vm', '--verify-only', float_module])
        output = self.work / 'float-join.c'
        prior_output = b'/* Prior native output. */\n'
        output.write_bytes(prior_output)
        result = run_captured([BIN / 'nvm2c', float_module, '-o', output], timeout=300)
        stderr = result.stderr.decode() if isinstance(result.stderr, bytes) else result.stderr
        self.assertEqual(result.returncode, 1, stderr)
        self.assertIn('conflicting aggregate shape kinds int/numeric', stderr)
        self.assertEqual(output.read_bytes(), prior_output)

    def test_invalid_float_source_refused(self):
        source = self.work / 'invalid.nano'
        source.write_text(INVALID_TYPE)
        result = run_captured([BIN / 'nano_virt', source, '--emit-nvm', '-o',
                               self.work / 'invalid.nvm'], timeout=300, cwd=ROOT)
        self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
