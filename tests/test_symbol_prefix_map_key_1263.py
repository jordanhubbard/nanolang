"""I keep my #1263 Symbol-prefix map-key counterexample on the main line.

The fixture is the exact retained 814560-byte module from issue #1263
(`tests/fixtures/late-map-key-storage/`, byte-identical to PR #1302's copy).
Issue #1626 repaired the two refusals that kept `nvm2c` from translating it:
the `vm_bytes_from_string` CALL_EXTERN now binds an exact builtin host ABI, and
an HM_* key constrains a checked payload view instead of equating its producer
with exact map storage. I translate, compile and execute the unchanged module
in ordinary and ASan/UBSan native profiles within the original 600-second
translation/native-build and 60-second entry bounds.
"""
import gzip
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/late-map-key-storage'
ENTRY_SECONDS = 60
TRANSLATION_SECONDS = 600
NATIVE_BUILD_SECONDS = 600
SANITIZE = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all',
            '-fno-omit-frame-pointer']


def load_module(test: unittest.TestCase, work: Path) -> Path:
    provenance = json.loads((FIXTURE / 'provenance.json').read_text())
    data = gzip.decompress((FIXTURE / 'symbol-prefix.nvm.gz').read_bytes())
    test.assertEqual(len(data), provenance['module_bytes'])
    test.assertEqual(hashlib.sha256(data).hexdigest(), provenance['module_sha256'])
    test.assertEqual(provenance['original_translation_seconds'], TRANSLATION_SECONDS)
    test.assertEqual(provenance['original_native_build_seconds'], NATIVE_BUILD_SECONDS)
    test.assertEqual(provenance['original_entry_seconds'], ENTRY_SECONDS)
    module = work / 'symbol-prefix.nvm'
    module.write_bytes(data)
    return module


def compiler():
    return shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', os.environ.get('CC', 'cc')))


class SymbolPrefixMapKey1263(unittest.TestCase):
    def run_bounded(self, argv, timeout):
        result = run_captured(argv, timeout=timeout, cwd=ROOT)
        self.assertEqual(result.returncode, 0,
                         result.stdout.decode(errors='replace') + result.stderr.decode(errors='replace'))
        return result

    def test_vm_entry_control(self):
        provenance = json.loads((FIXTURE / 'provenance.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            module = load_module(self, Path(tmp))
            result = subprocess.run([str(ROOT / 'bin/nano_vm'), str(module)],
                                    capture_output=True, timeout=ENTRY_SECONDS)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, provenance['expected_entry_stdout'].encode())
            self.assertEqual(result.stderr, b'')

    def test_current_nvm2c_translates_and_executes_retained_module(self):
        expected = json.loads((FIXTURE / 'provenance.json').read_text())['expected_entry_stdout'].encode()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            module = load_module(self, work)
            output = work / 'symbol-prefix.c'
            self.run_bounded([ROOT / 'bin/nvm2c', module, '-o', output], TRANSLATION_SECONDS)
            self.assertGreater(output.stat().st_size, 1000000)
            source_digest = hashlib.sha256(output.read_bytes()).hexdigest()
            for profile, flags in (('ordinary', []), ('sanitized', SANITIZE)):
                with self.subTest(profile=profile):
                    binary = work / ('symbol-prefix-' + profile)
                    self.run_bounded([*compiler(), '-std=c11', '-O1', '-g', '-Wall', '-Wextra',
                                      '-Werror', *flags, output, '-o', binary, '-lm',
                                      *native_link_flags()], NATIVE_BUILD_SECONDS)
                    result = self.run_bounded([binary], ENTRY_SECONDS)
                    self.assertEqual(result.stdout, expected)
                    self.assertEqual(result.stderr, b'')
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), source_digest)
            self.assertEqual(hashlib.sha256(module.read_bytes()).hexdigest(),
                             json.loads((FIXTURE / 'provenance.json').read_text())['module_sha256'])


class BytesFromStringHostAbi(unittest.TestCase):
    """I bind vm_bytes_from_string to the VM's exact ELEM_INT byte-array result."""

    PROGRAM = ('.import "" "vm_bytes_from_string" {signature}\n'
               '.string text "Hi\\xC3\\xA9\\xFF"\n.string empty ""\n.entry main\n'
               '.function main 0 1 0 int 1\nPUSH_STR text\nCALL_EXTERN 0\nSTORE_LOCAL 0\n'
               'LOAD_LOCAL 0\nARR_LEN\nPUSH_I64 5\nI64_EQ\nASSERT\n'
               'LOAD_LOCAL 0\nPUSH_I64 0\nARR_GET\nPUSH_I64 72\nI64_EQ\nASSERT\n'
               'LOAD_LOCAL 0\nPUSH_I64 2\nARR_GET\nPUSH_I64 195\nI64_EQ\nASSERT\n'
               'PUSH_STR empty\nCALL_EXTERN 0\nARR_LEN\nPUSH_I64 0\nI64_EQ\nASSERT\n'
               'LOAD_LOCAL 0\nPUSH_I64 4\nARR_GET\nPRINTLN\nPUSH_I64 0\nRET\n.end\n')

    def assemble(self, work, signature):
        source, module = work / 'bytes.nasm', work / 'bytes.nvm'
        source.write_text(self.PROGRAM.format(signature=signature))
        result = subprocess.run([str(ROOT / 'bin/nanoisa'), 'asm', str(source), '-o', str(module)],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return module

    def test_vm_and_native_byte_arrays_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            module = self.assemble(work, 'array string')
            vm = subprocess.run([str(ROOT / 'bin/nano_vm'), str(module)],
                                capture_output=True, timeout=ENTRY_SECONDS)
            self.assertEqual((vm.returncode, vm.stdout, vm.stderr), (0, b'255\n', b''))
            source, binary = work / 'bytes.c', work / 'bytes'
            translated = subprocess.run([str(ROOT / 'bin/nvm2c'), str(module), '-o', str(source)],
                                        capture_output=True, text=True, timeout=120)
            self.assertEqual(translated.returncode, 0, translated.stdout + translated.stderr)
            self.assertIn('nhost_bytes_from_string', source.read_text())
            built = run_captured([*compiler(), '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
                                  *SANITIZE, source, '-o', binary, '-lm', *native_link_flags()],
                                 timeout=NATIVE_BUILD_SECONDS)
            self.assertEqual(built.returncode, 0, built.stderr.decode(errors='replace'))
            native = run_captured([binary], timeout=ENTRY_SECONDS)
            self.assertEqual((native.returncode, native.stdout, native.stderr), (0, b'255\n', b''))

    def test_look_alike_signature_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            module = self.assemble(work, 'string string')
            result = subprocess.run([str(ROOT / 'bin/nvm2c'), str(module), '-o', str(work / 'bytes.c')],
                                    capture_output=True, text=True, timeout=120)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('requires an exact builtin host ABI', result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
