"""I exercise the comprehensive runner with real compiler and artifact processes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
CHECKER = 'test_resource_effect_checker.nano'
DIAGNOSTIC = 'I cannot verify ownership: resource remains live at scope exit: owned'
CHECKER_RUNTIME = f"""
import pathlib
import sys

args = sys.argv[1:]
if len(args) != 1:
    sys.exit(2)
if pathlib.Path(args[0]).read_text() == 'valid':
    sys.exit(0)
print({DIAGNOSTIC!r})
sys.exit(1)
"""


class RunnerContracts(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix='nano runner ')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for directory in ('bin', 'scripts', 'tests/unit'):
            (self.root / directory).mkdir(parents=True)
        for name in ('tests/run_all_tests.sh', 'scripts/test_run_contract.py'):
            shutil.copy2(ROOT / name, self.root / name)

    def executable(self, path, program):
        path.write_text(f'#!{sys.executable}\n{program}')
        path.chmod(0o700)

    def checker(self):
        source = self.root / 'tests' / CHECKER
        source.touch()
        fixture_dir = source.parent / 'fixtures/resource-checker'
        fixture_dir.mkdir(parents=True)
        (fixture_dir / 'valid.nano').write_text('valid')
        (fixture_dir / 'unconsumed.nano').write_text('unconsumed')
        metadata = source.with_suffix('.cases.json')
        shutil.copy2(ROOT / 'tests/resource_effect_checker.cases.json', metadata)
        return metadata, fixture_dir

    def compiler(self, runtime, behavior='publish'):
        compiler = self.root / 'bin/nano_virt'
        self.executable(compiler, f"""
from pathlib import Path
import sys
import time

output = Path(sys.argv[sys.argv.index('-o') + 1])
mode = {behavior!r}
if mode == 'publish' or (mode == 'fail-first' and not sys.argv[1].endswith('_a.nano')):
    output.write_text({f'#!{sys.executable}\n{runtime}'!r})
    output.chmod(0o700)
elif mode == 'fail-first':
    time.sleep(.15)
    print('I refused the input.')
    sys.exit(7)
elif mode == 'hang':
    time.sleep(10)
elif mode == 'empty':
    output.touch()
""")
        self.executable(self.root / 'bin/nano_vm', """
import os
import sys
if sys.argv[2] != '--':
    sys.exit(91)
os.execv(sys.argv[1], [sys.argv[1], *sys.argv[3:]])
""")
        return compiler

    def run_suite(self, *, backend='c', scope='app', compile_timeout='2', run_timeout='2'):
        env = dict(os.environ, NANOLANG_COMPILER='./bin/nano_virt', NANOLANG_BACKEND=backend,
                   NANOLANG_TEST_COMPILE_TIMEOUT=compile_timeout, NANOLANG_TEST_RUN_TIMEOUT=run_timeout,
                   NANOLANG_TEST_OUTPUT_ROOT='.test_output')
        result = subprocess.run(
            ['bash', 'tests/run_all_tests.sh', f'--{scope}', '--format=junit', '--output=result.xml'],
            cwd=self.root, env=env, capture_output=True, text=True, timeout=10,
        )
        report = ET.parse(self.root / 'result.xml').getroot()
        suite, = report.findall('testsuite')
        cases = suite.findall('testcase')
        self.assertEqual(report.get('tests'), str(len(cases)))
        self.assertEqual(report.get('failures'), str(len(suite.findall('testcase/failure'))))
        self.assertEqual(report.get('skipped'), str(len(suite.findall('testcase/skipped'))))
        for key in ('tests', 'failures', 'skipped'):
            self.assertEqual(suite.get(key), report.get(key))
        self.assertEqual(result.returncode, int(report.get('failures') != '0'),
                         result.stdout + result.stderr)
        work = result.stdout.split('Runner output: ', 1)[1].splitlines()[0]
        return cases, self.root / work

    def test_cli_executes_all_cases_with_native_and_vm_argv(self):
        self.checker()
        self.compiler(CHECKER_RUNTIME)
        for backend in ('c', 'vm'):
            with self.subTest(backend=backend):
                (case,), work = self.run_suite(backend=backend)
                self.assertEqual(case.get('name'), CHECKER.removesuffix('.nano'))
                self.assertIsNone(case.find('failure'))
                log = (work / f'app_{CHECKER}.run.log').read_text()
                self.assertEqual(log.count('"accepted": true'), 4)
                self.assertEqual(log.count(DIAGNOSTIC), 1)

    def test_current_checker_path_keeps_the_original_report_identity(self):
        metadata, _ = self.checker()
        source = self.root / 'tests' / CHECKER
        source.rename(source.with_name('resource_effect_checker.nano'))
        metadata.rename(metadata.with_name('resource_effect_checker.cases.json'))
        self.compiler(CHECKER_RUNTIME)
        (case,), _ = self.run_suite()
        self.assertEqual(case.get('name'), CHECKER.removesuffix('.nano'))
        self.assertIsNone(case.find('failure'))

    def test_wrong_argv_status_and_diagnostic_fail_the_contract(self):
        metadata, _ = self.checker()
        original = metadata.read_text()
        for mode in ('argv', 'status', 'diagnostic'):
            with self.subTest(mode=mode):
                doc = json.loads(original)
                runtime = CHECKER_RUNTIME
                if mode == 'argv':
                    doc['cases'][1]['args'].append('extra')
                elif mode == 'status':
                    doc['cases'][2]['exit_code'] = 3
                else:
                    runtime = runtime.replace(DIAGNOSTIC, 'I encountered unrelated ownership output.')
                metadata.write_text(json.dumps(doc))
                self.compiler(runtime)
                (case,), work = self.run_suite()
                self.assertIsNotNone(case.find('failure'))
                self.assertEqual((work / f'app_{CHECKER}.run.log').read_text().count('"accepted": false'), 1)

    def test_missing_or_malformed_metadata_and_missing_fixture_start_no_child(self):
        metadata, fixtures = self.checker()
        original = metadata.read_text()
        self.compiler("from pathlib import Path\nPath('executed').touch()")
        for mode, expected in (('metadata', 'I require the run contract'),
                               ('malformed', 'I refuse this test run contract'),
                               ('fixture', 'unconsumed.nano')):
            with self.subTest(mode=mode):
                metadata.write_text(original)
                if mode == 'metadata':
                    metadata.unlink()
                elif mode == 'malformed':
                    metadata.write_text('{"schema": "nanolang-test-run@1", "cases": []}')
                else:
                    (fixtures / 'unconsumed.nano').unlink()
                (case,), work = self.run_suite()
                self.assertIsNotNone(case.find('failure'))
                self.assertIn(expected, (work / f'app_{CHECKER}.run.log').read_text())
                self.assertFalse((self.root / 'executed').exists())

    def test_first_compile_failure_has_timing_and_next_case_runs(self):
        (self.root / 'tests/nl_syntax_a.nano').touch()
        (self.root / 'tests/nl_syntax_b.nano').touch()
        self.compiler('', 'fail-first')
        cases, work = self.run_suite(scope='lang')
        self.assertEqual([row.get('name') for row in cases], ['nl_syntax_a', 'nl_syntax_b'])
        failed, passed = cases
        self.assertGreaterEqual(float(failed.attrib['time']), .15)
        self.assertIn('I refused the input.', failed.find('failure').get('message'))
        self.assertIsNone(passed.find('failure'))
        self.assertEqual((work / 'compile-status.tsv').read_text().splitlines(),
                         ['nl\tnl_syntax_a.nano\t7', 'nl\tnl_syntax_b.nano\t0'])

    def test_prior_products_stay_isolated_when_compiler_publishes_nothing(self):
        (self.root / 'tests/unit/probe.nano').touch()
        for suffix, backend in (('.out', 'c'), ('.out.nvm', 'vm')):
            with self.subTest(backend=backend):
                prior = self.root / '.test_output'
                prior.mkdir(exist_ok=True)
                program = prior / f'unit_probe.nano{suffix}'
                self.executable(program, "from pathlib import Path\nPath('stale').touch()")
                before = program.read_bytes()
                self.compiler('', 'no-output')
                (case,), _ = self.run_suite(backend=backend, scope='unit')
                self.assertIn('output not created', case.find('failure').get('message'))
                self.assertEqual(program.read_bytes(), before)
                self.assertFalse((self.root / 'stale').exists())

    def test_missing_and_empty_outputs_fail_in_a_fresh_suite(self):
        (self.root / 'tests/unit/probe.nano').touch()
        for behavior in ('no-output', 'empty'):
            with self.subTest(behavior=behavior):
                self.compiler('', behavior)
                (case,), work = self.run_suite(scope='unit')
                self.assertIn('output not created', case.find('failure').get('message'))
                self.assertFalse((work / 'unit_probe.nano.run.log').exists())

    def test_compile_and_contract_run_have_independent_deadlines(self):
        self.checker()
        self.compiler('', 'hang')
        (case,), work = self.run_suite(compile_timeout='.2')
        self.assertIn('0.2-second command deadline', case.find('failure').get('message'))
        self.assertIn('\t124\n', (work / 'compile-status.tsv').read_text())
        self.compiler("import time\ntime.sleep(10)")
        (case,), work = self.run_suite(run_timeout='.2')
        self.assertIn('runtime failure', case.find('failure').get('message'))
        log = (work / f'app_{CHECKER}.run.log').read_text()
        self.assertEqual(log.count('"timed_out": true'), 4)
        self.assertEqual(log.count('"accepted": false'), 4)

    def test_metadata_arguments_are_literal(self):
        metadata, _ = self.checker()
        payload = '$(touch SHELL_RAN); $HOME'
        metadata.write_text(json.dumps(dict(schema='nanolang-test-run@1', cases=[
            dict(name='literal', args=[payload], exit_code=0, output=''),
        ])))
        self.compiler(f'import sys\nassert sys.argv[1:] == [{payload!r}]')
        (case,), _ = self.run_suite()
        self.assertIsNone(case.find('failure'))
        self.assertFalse((self.root / 'SHELL_RAN').exists())


if __name__ == '__main__':
    unittest.main()
