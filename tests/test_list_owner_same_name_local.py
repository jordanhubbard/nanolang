"""A declared List<T> local keeps its own element owner (#1647).

An earlier same-named local of another record type in the same file used to
leak its struct name into the later List<T> symbol, so the list-owner check
refused a valid argument with E001 (this broke the nano_virt seed of
src_nano/typecheck.nano). I check the C NanoISA producer and legacy C native.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests' / 'fixtures' / 'list_owner_same_name_local.nano'


class ListOwnerSameNameLocal(unittest.TestCase):
    def run_cmd(self, args):
        result = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=300, cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('E001', result.stdout + result.stderr)
        return result

    def test_nanoisa_producer_and_vm(self):
        with tempfile.TemporaryDirectory() as work:
            module = Path(work) / 'program.nvm'
            self.run_cmd([ROOT / 'bin/nano_virt', FIXTURE, '--emit-nvm', '-o', module])
            self.assertEqual(self.run_cmd([ROOT / 'bin/nano_vm', module]).stdout, '5\n')

    def test_legacy_c_native(self):
        with tempfile.TemporaryDirectory() as work:
            binary = Path(work) / 'program'
            self.run_cmd([ROOT / 'bin/nanoc_c', FIXTURE, '-o', binary])
            self.assertEqual(self.run_cmd([binary]).stdout, '5\n')


if __name__ == '__main__':
    unittest.main()
