"""I verify postfix ? in C-seed shadows, native executables and NanoVM."""

from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/result_try/propagation.nano'
EXPECTED = '2\nodd\nchoose\nprefix ok\nchoose\n37\nrejected\n'


class ResultTryParity(unittest.TestCase):
    def run_checked(self, *args):
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, f'{args}\n{result.stdout}\n{result.stderr}')
        return result

    def test_generic_results(self):
        with tempfile.TemporaryDirectory(prefix='nano-result-try-') as directory:
            native = Path(directory) / 'native'
            module = Path(directory) / 'program.nvm'
            self.run_checked('bin/nanoc_c', FIXTURE, '--keep-c', '-o', native)
            generated = native.with_suffix('.c').read_text()
            self.assertIn('Outcome_string_string_TAG_Err', generated)
            self.assertIn('_nl_try_r.data.Ok.__nl_kw_volatile', generated)
            self.assertEqual(self.run_checked(native).stdout, EXPECTED)
            self.run_checked('bin/nano_virt', FIXTURE, '--emit-nvm', '-o', module)
            self.assertEqual(self.run_checked('bin/nano_vm', module).stdout, EXPECTED)

    def test_incompatible_result_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix='nano-result-try-') as directory:
            source = Path(directory) / 'incompatible.nano'
            source.write_text(FIXTURE.read_text().replace(
                'fn quarter(n: int) -> Result<int, string>',
                'fn quarter(n: int) -> Result<bool, string>'))
            for compiler in ('bin/nanoc_c', 'bin/nano_virt'):
                with self.subTest(compiler=compiler):
                    result = subprocess.run(
                        [compiler, source, '-o', Path(directory) / 'output'],
                        cwd=ROOT, capture_output=True, text=True, timeout=120)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('the same concrete union as the operand', result.stderr)


if __name__ == '__main__':
    unittest.main()
