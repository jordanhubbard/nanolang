"""I store my own copy of a record on list_<Record>_insert/set, as push does (#1639).

The fixture rebinds and drops the caller's record after inserting or setting it.
Before the fix the interpreter stored the caller's StructValue*, so the shadow
read-back used freed storage and the shadow child crashed. I check that the
interpreter, the native C compiler and the NanoVirt VM print the same values.
"""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT/'tests/test_list_record_insert_set_copy.nano'
INTERPRETER = Path(os.environ.get('NANO_LIST_COPY_INTERPRETER', ROOT/'bin/nano'))
COMPILER = Path(os.environ.get('NANO_LIST_COPY_COMPILER', ROOT/'bin/nanoc_c'))
VIRT = ROOT/'bin/nano_virt'
VM = ROOT/'bin/nano_vm'
EXPECTED = '1:one/before\n7:seven/local\n7:seven/local\n1:one/before\n'


def run(args, **kwargs):
    return subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True,
                          text=True, timeout=120, **kwargs)


class ListRecordInsertSetCopy(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='nano-1639-')
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def checked(self, result, label):
        self.assertEqual(result.returncode, 0, f'{label}\n{result.stdout}{result.stderr}')
        return result.stdout

    def test_interpreter_shadows_and_run_keep_copies(self):
        # The interpreter runs every shadow test first and refuses the run on failure.
        self.assertEqual(self.checked(run([INTERPRETER, FIXTURE]), 'interpreter'), EXPECTED)

    def test_native_matches_interpreter(self):
        output = self.work/'program'
        self.checked(run([COMPILER, FIXTURE, '-o', output]), 'nanoc_c (interpreted shadows)')
        self.assertEqual(self.checked(run([output]), 'native run'), EXPECTED)

    @unittest.skipUnless(VIRT.exists() and VM.exists(), 'nano_virt/nano_vm not built')
    def test_vm_matches_interpreter(self):
        module = self.work/'program.nvm'
        self.checked(run([VIRT, FIXTURE, '--emit-nvm', '-o', module]), 'nano_virt')
        self.assertEqual(self.checked(run([VM, module]), 'nano_vm'), EXPECTED)


if __name__ == '__main__':
    unittest.main()
