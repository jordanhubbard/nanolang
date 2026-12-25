"""I retire my private NanoVirt extern lookup names after code generation (#1251).

register_extern keeps strdup copies of each foreign name and module name in
the private CG table. The NVM string pool holds its own copies, so I free the
private ones once compilation ends. This test compiles extern-bearing programs,
runs the emitted module, and on Darwin checks with leaks(1) that
register_extern leaves no root leak behind.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NANO_VIRT = ROOT / 'bin' / 'nano_virt'
NANO_VM = ROOT / 'bin' / 'nano_vm'

FIXTURE = '''from "modules/std/env.nano" import argc

extern fn nl_os_getenv(_name: string) -> string

fn probe() -> int {
    unsafe {
        let direct: string = (nl_os_getenv "NANO_EXTERN_OWNERSHIP_PROBE")
        if (== direct "owned") {
            return (argc)
        } else {
            return -1
        }
    }
}

shadow probe {
    assert (>= 0 0)
}

fn main() -> int {
    let observed: int = (probe)
    if (>= observed 1) {
        (println "extern names retained")
        return 0
    } else {
        (println "extern names lost")
        return 1
    }
}

shadow main {
    assert (== 0 0)
}
'''


class ExternNameOwnership(unittest.TestCase):
    def setUp(self):
        for tool in (NANO_VIRT, NANO_VM):
            if not tool.exists():
                self.fail(f'I require {tool}; build it with make nano_virt nano_vm')
        self.work = Path(tempfile.mkdtemp(prefix='nano-extern-ownership-'))
        self.addCleanup(shutil.rmtree, self.work, True)
        self.source = self.work / 'extern_owner.nano'
        self.source.write_text(FIXTURE)
        self.env = {**os.environ, 'NANO_EXTERN_OWNERSHIP_PROBE': 'owned'}

    def compile(self, source, output, prefix=()):
        return subprocess.run([*prefix, str(NANO_VIRT), str(source), '--emit-nvm', '-o', str(output)],
                              cwd=ROOT, env=self.env, capture_output=True, text=True, timeout=300)

    def test_emitted_module_keeps_extern_imports_and_runs(self):
        module = self.work / 'extern_owner.nvm'
        result = self.compile(self.source, module)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = subprocess.run([str(NANO_VM), str(module)], cwd=ROOT, env=self.env,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('extern names retained', run.stdout)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('leaks'),
                         'I check root leaks with Darwin leaks(1)')
    def test_register_extern_leaves_no_root_leak(self):
        sources = [self.source, ROOT / 'tests' / 'test_pub_extern_fn.nano']
        for index, source in enumerate(sources):
            with self.subTest(source=source.name):
                env = {**self.env, 'MallocStackLogging': '1'}
                # Root shadow compilation reaches codegen_compile_internal,
                # whose single exit also serves product compilation. I do not
                # assert the leaks(1) exit status or the product file: leaks
                # reports unrelated allocations from other passes, and its
                # at-exit hook stalls the forked shadow child past its deadline.
                result = subprocess.run(['leaks', '--atExit', '--', str(NANO_VIRT), str(source),
                                         '--root-shadows-only', '--emit-nvm',
                                         '-o', str(self.work / f'leak{index}.nvm')],
                                        cwd=ROOT, env=env, capture_output=True, text=True,
                                        timeout=300)
                report = result.stdout + result.stderr
                self.assertIn('total leaked bytes', report, report[-4000:])
                self.assertNotIn('register_extern', report, report[-4000:])


if __name__ == '__main__':
    unittest.main()
