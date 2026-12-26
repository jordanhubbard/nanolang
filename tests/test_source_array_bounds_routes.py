"""I reproduce source `at` bounds behavior through my actual original routes (#1303).

docs/STDLIB.md requires source `at` to terminate on an out-of-bounds index.
docs/NANOISA.md separately gives raw ARR_GET a void result for a missing index.
I compile complete source fixtures for each supported element family with a
present, negative, upper and large signed index, and run them through:

- the C seed (`bin/nanoc_c`, generated C over dyn_array),
- the NanoISA frontend and VM (`bin/nano_virt --run`),
- the self-hosted seed producer (`bin/nano_vm bin/nanoc_seed.nvm`), when built,
- NanoISA C AOT (`bin/nano_virt --emit-nvm`, `bin/nvm2c`, host C compiler).

An out-of-bounds read must stop the program before its prior-output guard
(`len=`) prints. The VM route currently lowers source `at` to raw ARR_GET, so
its void escapes into a typed binding and the program exits 0; I keep that
demonstrated defect as an expected failure linked to #1303 rather than
changing raw ARR_GET to manufacture parity. When a checked lowering lands,
the expected failure becomes an unexpected success and must be removed.
"""
import concurrent.futures
import os
from pathlib import Path
import shlex
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'bin'
GUEST_TIMEOUT = 30

FAMILIES = {
    'int': ('[10, 20, 30]', '20'),
    'float': ('[1.5, 2.5, 3.5]', '2.5'),
    'string': ('["a", "b", "c"]', '"b"'),
    'bool': ('[true, false, true]', 'false'),
}
INDEXES = {
    'present': '1',
    'negative': '-1',
    'upper': '3',
    'large_signed': '4294967296',
    'min_signed': '-9223372036854775807',
}

FIXTURE = '''fn main() -> int {{
    let xs: array<{ty}> = {lit}
    let i: int = {idx}
    let mut out: array<{ty}> = []
    let v: {ty} = (at xs i)
    set out (array_push out v)
    (println (+ "len=" (int_to_string (array_length out))))
    if (== (at out 0) {expected}) {{
        (println "match")
    }} else {{
        (println "mismatch")
    }}
    return 0
}}

shadow main {{
    assert true
}}
'''


def _route_c_seed(work, src):
    exe = work / (src.stem + '.c_seed')
    build = run_captured([BIN / 'nanoc_c', src, '-o', exe], timeout=0, build=True, cwd=ROOT)
    if build.returncode != 0:
        return ('build', build)
    return ('run', run_captured([exe], timeout=GUEST_TIMEOUT, cwd=work))


def _route_vm(work, src):
    return ('run', run_captured([BIN / 'nano_virt', src, '--run'], timeout=GUEST_TIMEOUT, cwd=ROOT))


def _route_seed(work, src):
    exe = work / (src.stem + '.seed')
    build = run_captured([BIN / 'nano_vm', BIN / 'nanoc_seed.nvm', '--', src, '-o', exe],
                         timeout=0, build=True, cwd=ROOT)
    if build.returncode != 0 or not exe.exists():
        return ('build', build)
    return ('run', run_captured([exe], timeout=GUEST_TIMEOUT, cwd=work))


def _route_aot(work, src):
    nvm = work / (src.stem + '.nvm')
    c_out = work / (src.stem + '.aot.c')
    exe = work / (src.stem + '.aot')
    cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', os.environ.get('CC', 'cc')))
    for argv in ([BIN / 'nano_virt', src, '--emit-nvm', '-o', nvm],
                 [BIN / 'nvm2c', nvm, '-o', c_out],
                 [*cc, '-std=c11', '-O1', c_out, BIN / 'nano_aot_runtime.o',
                  *native_link_flags(), '-lm', '-lpthread', '-ldl', '-o', exe]):
        build = run_captured(argv, timeout=0, build=True, cwd=ROOT)
        if build.returncode != 0:
            return ('build', build)
    return ('run', run_captured([exe], timeout=GUEST_TIMEOUT, cwd=work))


ROUTES = {'c_seed': _route_c_seed, 'vm': _route_vm, 'seed': _route_seed, 'aot': _route_aot}


class SourceArrayBoundsRoutes(unittest.TestCase):
    results = {}

    @classmethod
    def setUpClass(cls):
        required = ['nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nano_aot_runtime.o']
        missing = [name for name in required if not (BIN / name).exists()]
        if missing:
            raise unittest.SkipTest(f'I require built tools: {missing}; run make first.')
        cls.has_seed = (BIN / 'nanoc_seed.nvm').exists()
        parent = Path(os.environ.get('NANO_SOURCE_BOUNDS_EVIDENCE', ROOT / '.test_output/source-array-bounds-routes'))
        parent.mkdir(parents=True, exist_ok=True)
        cls.work = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
        jobs = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, min(8, os.cpu_count() or 2))) as pool:
            for family, (lit, expected) in FAMILIES.items():
                for kind, idx in INDEXES.items():
                    src = cls.work / f'{family}_{kind}.nano'
                    src.write_text(FIXTURE.format(ty=family, lit=lit, idx=idx, expected=expected))
                    for route, fn in ROUTES.items():
                        if route == 'seed' and not cls.has_seed:
                            continue
                        jobs[(route, family, kind)] = pool.submit(fn, cls.work, src)
            cls.results = {key: job.result() for key, job in jobs.items()}

    def _get(self, route, family, kind):
        if route == 'seed' and not self.has_seed:
            self.skipTest('bin/nanoc_seed.nvm is not built')
        stage, result = self.results[(route, family, kind)]
        detail = f'{route}/{family}/{kind}: rc={result.returncode}\n{result.stdout!r}\n{result.stderr!r}'
        self.assertEqual(stage, 'run', 'I could not build the fixture: ' + detail)
        return result, detail

    def _assert_present(self, route):
        for family in FAMILIES:
            with self.subTest(family=family):
                result, detail = self._get(route, family, 'present')
                self.assertEqual(result.returncode, 0, detail)
                self.assertEqual(result.stdout.decode().splitlines()[-2:], ['len=1', 'match'], detail)

    def _assert_terminates(self, route):
        for family in FAMILIES:
            for kind in INDEXES:
                if kind == 'present':
                    continue
                with self.subTest(family=family, index=kind):
                    result, detail = self._get(route, family, kind)
                    self.assertNotIn(b'len=', result.stdout, 'missing read escaped: ' + detail)
                    self.assertNotEqual(result.returncode, 0, detail)

    def test_c_seed_present(self):
        self._assert_present('c_seed')

    def test_c_seed_out_of_bounds_terminates(self):
        self._assert_terminates('c_seed')

    def test_vm_present(self):
        self._assert_present('vm')

    @unittest.expectedFailure
    def test_vm_out_of_bounds_terminates(self):
        # Demonstrated #1303 defect: source `at` lowers to raw ARR_GET, whose
        # void result escapes into a typed binding and the program exits 0.
        self._assert_terminates('vm')

    def test_seed_present(self):
        self._assert_present('seed')

    def test_seed_out_of_bounds_terminates(self):
        self._assert_terminates('seed')

    def test_aot_present(self):
        self._assert_present('aot')

    def test_aot_out_of_bounds_terminates(self):
        self._assert_terminates('aot')


if __name__ == '__main__':
    unittest.main()
