"""I preserve both complete generic-union fixtures and their record array storage."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'bin'
FIXTURE_SHA = '9fb30d135c365817564a0556430892b15e1488d9a2e0122844c17c22e017c5d2'
PRIOR = b'I preserve my prior compiler output.\n'
PROVIDERS = ('nanoc_c', 'nano_virt')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EmptyRecordArrayContexts(unittest.TestCase):
    def work(self, provider):
        output = ROOT / '.test_output/empty-record-array-contexts'
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f'{self._testMethodName}-{provider.name}-', dir=output))
        return work

    def identify(self, work, source, provider):
        inputs = (source, provider, BIN / 'nano_vm', BIN / 'nanoisa',
                  BIN / 'nvm2c', BIN / 'nano_aot_runtime.o')
        hashes = {str(path.relative_to(ROOT)): digest(path) for path in inputs}
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True)
        (work / 'inputs.json').write_text(json.dumps(
            {'revision': revision.strip(), 'sha256': hashes}, indent=2) + '\n')
        for path in inputs:
            self.addCleanup(self.assert_input_unchanged, path, hashes[str(path.relative_to(ROOT))])

    def assert_input_unchanged(self, path, expected):
        self.assertEqual(digest(path), expected, str(path))

    def command(self, work, label, argv, *, build=False, accepted=True):
        argv = list(map(str, argv))
        result = run_captured(argv, cwd=ROOT, timeout=60, build=build)
        (work / f'{label}.stdout').write_bytes(result.stdout)
        (work / f'{label}.stderr').write_bytes(result.stderr)
        with (work / 'commands.jsonl').open('a') as log:
            log.write(json.dumps(dict(label=label, argv=argv, status=result.returncode)) + '\n')
        details = (result.stdout + result.stderr).decode(errors='replace')
        if accepted:
            self.assertEqual(result.returncode, 0, details)
        else:
            self.assertGreater(result.returncode, 0, details)
        return details

    def original_fixture(self, name):
        source = ROOT / 'tests/unit' / name
        self.assertEqual(digest(source), FIXTURE_SHA)
        provider = BIN / 'nano_virt'
        work = self.work(provider)
        self.identify(work, source, provider)
        cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc'))
        self.command(work, 'host-compiler', [*cc, '--version'])
        module, generated, native = (work / name for name in ('module.nvm', 'native.c', 'native'))
        self.command(work, 'source-build', [provider, source, '--emit-nvm', '-o', module], build=True)
        self.command(work, 'verify', [BIN / 'nano_vm', '--verify-only', module])
        self.command(work, 'vm', [BIN / 'nano_vm', module])
        assembly = self.command(work, 'dump', [BIN / 'nanoisa', 'dump', module])
        self.assertGreaterEqual(len(re.findall(r'\bARR_LITERAL 8 0\b', assembly)), 2, assembly)
        self.command(work, 'aot', [BIN / 'nvm2c', module, '-o', generated], build=True)
        linux_flags = ['-Wl,--export-dynamic', '-ldl'] if sys.platform.startswith('linux') else []
        self.command(work, 'native-build', [
            *cc, '-std=c11', '-O1', '-Wall', '-Wextra', '-Werror',
            '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
            generated, BIN / 'nano_aot_runtime.o', '-lm', *native_link_flags(), *linux_flags,
            '-o', native,
        ], build=True)
        self.command(work, 'native', [native])
        (work / 'products.sha256').write_text(''.join(
            f'{digest(path)}  {path.name}\n' for path in (module, generated, native)))

    def test_original_native_generic_contexts(self):
        self.original_fixture('test_native_generic_contexts.nano')

    def test_original_selfhost_generic_contexts(self):
        self.original_fixture('test_selfhost_generic_contexts.nano')

    def refused(self, element):
        for name in PROVIDERS:
            with self.subTest(provider=name):
                provider = BIN / name
                work = self.work(provider)
                source, output = work / 'main.nano', work / 'prior'
                source.write_text('''struct Plain { value: int }
struct Other { value: int }
union Box<T> { Some { values: array<T> } }

fn main() -> int {
    let bad: Box<Plain> = Box.Some { values: [''' + element + '''] }
    return 0
}

shadow main { assert (== (main) 0) }
''')
                self.identify(work, source, provider)
                output.write_bytes(PRIOR)
                argv = [provider, source, '-o', output]
                if name == 'nano_virt':
                    argv.append('--emit-nvm')
                details = self.command(work, 'refusal', argv, build=True, accepted=False)
                self.assertIn('I require every record array element to retain its declared nominal identity.',
                              details)
                self.assertEqual(output.read_bytes(), PRIOR)

    def test_wrong_nominal_record_preserves_output(self):
        self.refused('Other { value: 7 }')

    def test_scalar_element_preserves_output(self):
        self.refused('7')


if __name__ == '__main__':
    unittest.main()
