"""I translate a typechecker record-array literal whose elements disagree only
between a tagged field and an exact string field of the same nominal field (#1256).

The literal is the Symbol parameter metadata shape `[(type_int), (type_array_of
(type_bool))]`. `type_int` stores an exact empty `element_type_name`; the
`type_array_of` result carries that field as a tagged value. Before #1256 nvm2c
refused with `conflicting record-array literal field representations` even
though the VM executes the module. Unrelated field differences keep their
refusal (see test_record_array_literals in tests/nanoisa/test_nvm2c.c).
"""
import os
from pathlib import Path
import re
import shlex
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get('NANOLANG_NVM2C_TOOLS', ROOT / 'bin'))

WITNESS = '''from "src_nano/typecheck.nano" import NSType, TypeKind, type_int, type_bool, type_array_of, type_to_string
fn main() -> int {
    let params: array<NSType> = [(type_int), (type_array_of (type_bool))]
    let first: NSType = (at params 0)
    let second: NSType = (at params 1)
    assert (== first.kind TypeKind.TYPE_INT)
    assert (== second.kind TypeKind.TYPE_ARRAY)
    assert (== second.element_type_kind TypeKind.TYPE_BOOL)
    assert (== (type_to_string second) "array<bool>")
    assert (== first.element_type_name "")
    return (+ (array_length params) 5)
}
shadow main { assert (== (main) 7) }
'''

# The single joined conversion: exact string field 3 boxed to a tagged
# (kind 8) carrier with the string tag before the push, in literal order.
JOIN = re.compile(r'    r\[(\d+)\] = r\[\d+\];\n'
                  r'    if \(!r\[\1\]\.s\[3\]\) NVM2C_ABORT\(\);\n'
                  r'    r\[\1\]\.k\[3\] = 8; r\[\1\]\.vk\[3\] = 5;\n'
                  r'    ra\[(\d+)\] = nrarr_push\(ra\[\2\], r\[\1\]\);\n'
                  r'    ra\[\2\] = nrarr_push\(ra\[\2\], r\[\d+\]\);\n')


class RecordLiteralFieldJoin(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix='nvm2c-1256-'))

    def test_typechecker_literal_translates_and_matches_vm(self):
        source = self.work / 'witness.nano'
        source.write_text(WITNESS)
        module = source.with_suffix('.nvm')
        result = run_captured([BIN / 'nano_virt', source, '--emit-nvm', '-o', module],
                              timeout=600, cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stderr)
        vm = run_captured([BIN / 'nano_vm', module], timeout=300)
        self.assertEqual(vm.returncode, 7, vm.stderr)

        c_file = module.with_suffix('.c')
        result = run_captured([BIN / 'nvm2c', module, '-o', c_file], timeout=600)
        self.assertEqual(result.returncode, 0, result.stderr)
        generated = c_file.read_text()
        self.assertEqual(len(JOIN.findall(generated)), 1)
        self.assertEqual(generated.count('.k[3] = 8; r['), 1)

        exe = self.work / 'witness.exe'
        cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc'))
        build = run_captured([*cc, '-std=c11', '-O0', c_file, BIN / 'nano_aot_runtime.o',
                              '-lm', *native_link_flags(), '-o', exe], timeout=900, build=True)
        self.assertEqual(build.returncode, 0, build.stderr)
        native = run_captured([exe], timeout=300)
        self.assertEqual(native.returncode, 7, native.stderr)


if __name__ == '__main__':
    unittest.main()
