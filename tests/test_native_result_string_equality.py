"""I compare unwrapped Result<string, E> payloads by content in native C (#1635).

`std/result.nano` binds its union under a module-owned spelling
(`__nano_union_<owner>_Result`). My typechecker only recognized the bare name
`Result`, so `result_unwrap` of an imported Result had no payload type and the
native emitter lowered `(== (result_unwrap r) "hello")` to C pointer `==`.
Clang refuses that with -Wstring-compare; GCC compiles it and compares
addresses. The fixture must build with every available C compiler, use
strcmp, and print exactly what the independent NanoVirt/VM route prints.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/native_result_string_equality/result_string_eq.nano'
EXPECTED = '1\n0\n1\n'


def c_compilers():
    names = [os.environ.get('CC', 'cc'), 'clang']
    seen, found = set(), []
    for name in names:
        path = shutil.which(name)
        if path and os.path.realpath(path) not in seen:
            seen.add(os.path.realpath(path))
            found.append(name)
    return found


class NativeResultStringEquality(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='nano-result-string-')
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def run_checked(self, args, timeout=300, env=None):
        result = subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True,
                                text=True, timeout=timeout, env=env)
        self.assertEqual(result.returncode, 0,
                         f'{args}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}')
        return result

    def test_vm_reference(self):
        module = self.work / 'result_string_eq.nvm'
        self.run_checked([ROOT / 'bin/nano_virt', FIXTURE, '-o', module])
        vm = self.run_checked([ROOT / 'bin/nano_vm', module], timeout=10)
        self.assertEqual(vm.stdout, EXPECTED)

    def test_native_uses_string_comparison_and_matches_vm(self):
        compilers = c_compilers()
        self.assertTrue(compilers, 'I need at least one C compiler')
        for cc in compilers:
            with self.subTest(cc=cc):
                stem = self.work / f'result_string_eq_{Path(cc).name}'
                env = dict(os.environ, NANO_CC=cc)
                self.run_checked([ROOT / 'bin/nanoc_c', FIXTURE, '-o', stem, '--keep-c'], env=env)
                native = self.run_checked([stem], timeout=10)
                self.assertEqual(native.stdout, EXPECTED)
                text = Path(str(stem) + '.c').read_text()
                self.assertIsNone(re.search(r'\)\s*[!=]=\s*\("(?:hello|help|bad)"\)', text),
                                  'I must not compare an unwrapped string payload by address')
                self.assertGreaterEqual(len(re.findall(r'strcmp\(', text)), 5)


if __name__ == '__main__':
    unittest.main()
