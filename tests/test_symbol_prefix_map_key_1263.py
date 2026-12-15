"""I keep my #1263 Symbol-prefix map-key counterexample on the main line.

The fixture is the exact retained 814560-byte module from issue #1263
(`tests/fixtures/late-map-key-storage/`, byte-identical to PR #1302's copy).
The current VM runs its default entry. Current `nvm2c` does not yet translate it:
it first refuses the `vm_bytes_from_string` CALL_EXTERN host ABI, and a private
diagnostic that skips that import (docs/evidence/symbol-prefix-map-key-1263-20261215)
then reaches a shape refusal from the HM_SET key in `tc_global_prefix_begin`.
The translation test is an expected failure. When the C owner lands the repair,
it reports an unexpected success and must become an ordinary test.
"""
import gzip
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/late-map-key-storage'
ENTRY_SECONDS = 60
TRANSLATION_SECONDS = 600


def load_module(test: unittest.TestCase, work: Path) -> Path:
    provenance = json.loads((FIXTURE / 'provenance.json').read_text())
    data = gzip.decompress((FIXTURE / 'symbol-prefix.nvm.gz').read_bytes())
    test.assertEqual(len(data), provenance['module_bytes'])
    test.assertEqual(hashlib.sha256(data).hexdigest(), provenance['module_sha256'])
    module = work / 'symbol-prefix.nvm'
    module.write_bytes(data)
    return module


class SymbolPrefixMapKey1263(unittest.TestCase):
    def test_vm_entry_control(self):
        provenance = json.loads((FIXTURE / 'provenance.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            module = load_module(self, Path(tmp))
            result = subprocess.run([str(ROOT / 'bin/nano_vm'), str(module)],
                                    capture_output=True, timeout=ENTRY_SECONDS)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, provenance['expected_entry_stdout'].encode())
            self.assertEqual(result.stderr, b'')

    @unittest.expectedFailure
    def test_current_nvm2c_translates_retained_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            module = load_module(self, work)
            output = work / 'symbol-prefix.c'
            result = subprocess.run([str(ROOT / 'bin/nvm2c'), str(module), '-o', str(output)],
                                    capture_output=True, text=True, timeout=TRANSLATION_SECONDS)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(output.is_file())


if __name__ == '__main__':
    unittest.main()
