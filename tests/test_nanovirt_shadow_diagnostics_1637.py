"""I keep std/env's shadows clean and every shadow diagnostic fatal in NanoVirt (#1637).

`shadow args` binds a local `argv: array<string>` and the later `shadow argv`
calls the module function `argv`. Before #1183 bounded emission-time locals,
NanoVirt's emission recheck saw the earlier local, printed "I require a
function value for a bound call" and still exited 0 with published bytecode.

I require:
  * std/env (and a program importing it, with dependency shadows) to compile,
    run its shadows and publish with no diagnostic, keeping the `argv` local;
  * the same shape in a standalone program to compile, run under --run and
    run as bytecode on nano_vm;
  * a deliberately failing shadow type diagnostic to exit non-zero and keep
    the prior output untouched.
The emission fail-closed path itself is covered in tests/nanovirt/test_codegen.c
(test_emission_diagnostic_fails_closed).
"""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NANO_VIRT = ROOT / 'bin/nano_virt'
NANO_VM = ROOT / 'bin/nano_vm'
ENV_MODULE = ROOT / 'modules/std/env.nano'
PRIOR = b'prior output\x00'
DIAGNOSTICS = ('bound call', 'TYPE MISMATCH', 'error')

SAME_SHAPE = '''fn args() -> array<string> { return ["first", "second"] }
shadow args {
    let argv: array<string> = (args)
    assert (== (array_length argv) 2)
}
fn argv(index: int) -> string { return (at (args) index) }
shadow argv {
    let arg0: string = (argv 0)
    assert (== arg0 "first")
}
fn main() -> int {
    let argv_values: array<string> = (args)
    let second: string = (argv 1)
    assert (== (array_length argv_values) 2)
    (println second)
    return 0
}
shadow main { assert (== (main) 0) }
'''

FAILING_SHADOW = '''fn answer() -> int { return 42 }
shadow answer {
    let wrong: int = "not an int"
    assert (== (answer) wrong)
}
fn main() -> int { return (answer) }
shadow main { assert (== (main) 42) }
'''


class ShadowDiagnostics1637(unittest.TestCase):
    def compile(self, source_path, output, *options, cwd=ROOT):
        return subprocess.run([str(NANO_VIRT), str(source_path), *options, '-o', str(output)],
                              cwd=cwd, capture_output=True, text=True, timeout=120)

    def assert_clean(self, result):
        combined = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, combined)
        for marker in DIAGNOSTICS:
            self.assertNotIn(marker, combined)

    def test_std_env_keeps_its_argv_local(self):
        # The fix is scoping, not renaming the shadow local away from `argv`.
        text = ENV_MODULE.read_text()
        self.assertRegex(text, re.compile(r'shadow args \{\s*let argv: array<string> = \(args\)'))
        self.assertRegex(text, re.compile(r'shadow argv \{\s*let arg0: string = \(argv 0\)'))

    def test_std_env_compiles_and_runs_shadows(self):
        with tempfile.TemporaryDirectory(prefix='nano-1637-') as tmp:
            output = Path(tmp) / 'env.nvm'
            result = self.compile(ENV_MODULE, output, '--emit-nvm')
            self.assert_clean(result)
            self.assertTrue(output.exists())

    def test_program_importing_std_env_runs_dependency_shadows(self):
        with tempfile.TemporaryDirectory(prefix='nano-1637-') as tmp:
            source = Path(tmp) / 'importer.nano'
            source.write_text(
                f'from "{ENV_MODULE}" import argv, argc\n'
                'fn main() -> int { assert (> (argc) 0) assert (> (str_length (argv 0)) 0) return 0 }\n'
                'shadow main { assert (== (main) 0) }\n')
            output = Path(tmp) / 'importer.nvm'
            result = self.compile(source, output, '--emit-nvm', '--test-imports')
            self.assert_clean(result)
            run = subprocess.run([str(NANO_VM), str(output)], cwd=ROOT,
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_same_shape_compiles_and_runs(self):
        with tempfile.TemporaryDirectory(prefix='nano-1637-') as tmp:
            source = Path(tmp) / 'shape.nano'
            source.write_text(SAME_SHAPE)
            output = Path(tmp) / 'shape.nvm'
            result = self.compile(source, output, '--emit-nvm', '--run')
            self.assert_clean(result)
            self.assertIn('second', result.stdout)
            run = subprocess.run([str(NANO_VM), str(output)], cwd=ROOT,
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(run.stdout.strip(), 'second')

    def test_failing_shadow_diagnostic_exits_nonzero(self):
        with tempfile.TemporaryDirectory(prefix='nano-1637-') as tmp:
            source = Path(tmp) / 'failing.nano'
            source.write_text(FAILING_SHADOW)
            for options in (('--emit-nvm',), ()):
                with self.subTest(options=options):
                    output = Path(tmp) / ('failing.nvm' if options else 'failing')
                    output.write_bytes(PRIOR)
                    result = self.compile(source, output, *options)
                    combined = result.stdout + result.stderr
                    self.assertNotEqual(result.returncode, 0, combined)
                    self.assertIn('TYPE MISMATCH', combined)
                    self.assertEqual(output.read_bytes(), PRIOR)

    def test_void_if_tail_inside_match_arm_compiles_cleanly(self):
        example = ROOT / 'examples/language/nl_result_propagation.nano'
        with tempfile.TemporaryDirectory(prefix='nano-1637-') as tmp:
            output = Path(tmp) / 'nl_result_propagation.nvm'
            result = self.compile(example, output, '--emit-nvm')
            combined = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, combined)
            self.assertNotIn('TYPE MISMATCH', combined)
            self.assertNotIn('E001', combined)
            self.assertIn('PASS', combined)
            run = subprocess.run([str(NANO_VM), str(output)], cwd=ROOT,
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('PASS', run.stdout)


if __name__ == '__main__':
    unittest.main()
