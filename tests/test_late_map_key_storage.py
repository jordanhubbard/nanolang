"""I retain my late map-key counterexample through VM and complete native entries."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import shlex
import shutil
import tempfile
import time
import unittest

from tests.native_process import native_compile_timeout, native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/late-map-key-storage'
MODULE_SHA256 = 'a094d39de11b0351b5cfe8e416abb41550e8f9e8d8520ab5c5b795c52e436ae8'
EXPECTED_STDOUT = b'SCOPE-COPY-OK\n'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LateMapKeyStorage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        evidence = Path(os.environ.get('NANO_LATE_MAP_KEY_EVIDENCE',
                                      ROOT / '.test_output/late-map-key'))
        evidence.mkdir(parents=True, exist_ok=True)
        cls.directory = Path(tempfile.mkdtemp(prefix='run-', dir=evidence))
        cls.state = {'phase': 'setup', 'commands': [], 'profiles': {},
                     'vm_entry_passed': False, 'component_accepted': False,
                     'full24_report_qualification': False, 'release_accepted': False}
        cls.compiler = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC',
                                                  os.environ.get('CC', 'cc')))
        compiler_path = Path(shutil.which(cls.compiler[0])).resolve(strict=True)
        cls.inputs = [ROOT / 'bin/nano_vm', ROOT / 'bin/nvm2c', compiler_path,
                      FIXTURE / 'symbol-prefix.nvm.gz', FIXTURE / 'provenance.json',
                      ROOT / 'src/nanoisa/nvm2c.c', ROOT / 'src/nanoisa/nvm2c_shape.c',
                      Path(__file__).resolve(), ROOT / 'tests/native_process.py']
        cls.before = {str(path): digest(path) for path in cls.inputs}
        metadata = json.loads((FIXTURE / 'provenance.json').read_text())
        payload = gzip.decompress((FIXTURE / 'symbol-prefix.nvm.gz').read_bytes())
        if (len(payload) != 814560 or hashlib.sha256(payload).hexdigest() != MODULE_SHA256
                or metadata['module_sha256'] != MODULE_SHA256
                or metadata['module_bytes'] != len(payload)
                or metadata['expected_entry_stdout'].encode() != EXPECTED_STDOUT
                or metadata['original_translation_seconds'] != 600
                or metadata['original_native_build_seconds'] != 600
                or metadata['original_entry_seconds'] != 60):
            raise ValueError('I require my exact retained map-key counterexample and limits.')
        cls.module = cls.directory / 'symbol-prefix.nvm'
        cls.module.write_bytes(payload)
        cls.state.update(phase='running', module_sha256=MODULE_SHA256,
                         inputs_before=cls.before, compiler=cls.compiler)
        cls.save()

    @classmethod
    def save(cls):
        (cls.directory / 'state.json').write_text(json.dumps(cls.state, indent=2) + '\n')

    def command(self, label, argv, *, timeout, build=False):
        started = time.monotonic()
        command = list(map(str, argv))
        # I honor a tighter caller budget without extending my frozen limit.
        budget = min(timeout, native_compile_timeout()) if build else timeout
        record = {'label': label, 'argv': command, 'timeout_seconds': budget,
                  'original_timeout_seconds': timeout,
                  'native_build': build}
        try:
            result = run_captured(command, timeout=budget, cwd=ROOT)
        except BaseException as error:
            record.update(exception=repr(error), seconds=time.monotonic() - started)
            self.state['commands'].append(record)
            self.save()
            raise
        (self.directory / (label + '.stdout')).write_bytes(result.stdout)
        (self.directory / (label + '.stderr')).write_bytes(result.stderr)
        record.update(exit_code=result.returncode, seconds=time.monotonic() - started)
        self.state['commands'].append(record)
        self.save()
        self.assertEqual(result.returncode, 0,
                         result.stdout.decode(errors='replace') +
                         result.stderr.decode(errors='replace'))
        return result

    def test_retained_module_executes_in_vm(self):
        self.command('verify', [ROOT / 'bin/nano_vm', '--verify-only', self.module], timeout=60)
        result = self.command('vm-entry', [ROOT / 'bin/nano_vm', self.module], timeout=60)
        self.assertEqual(result.stdout, EXPECTED_STDOUT)
        self.assertEqual(result.stderr, b'')
        self.state['vm_entry_passed'] = True
        self.save()

    def test_retained_module_translates_and_executes_in_native_profiles(self):
        source = self.directory / 'symbol-prefix.c'
        self.command('translate', [ROOT / 'bin/nvm2c', self.module, '-o', source], timeout=600)
        self.assertGreater(source.stat().st_size, 1000000)
        self.state['generated_c_sha256'] = digest(source)
        for profile, flags in [('ordinary', []), ('sanitized', [
                '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                '-fno-omit-frame-pointer'])]:
            with self.subTest(profile=profile):
                binary = self.directory / ('symbol-prefix-' + profile)
                self.command(profile + '-compile', [*self.compiler, '-std=c11', '-O1',
                             '-g', '-Wall', '-Wextra', '-Werror', *flags, source,
                             '-o', binary, '-lm', *native_link_flags()], timeout=600, build=True)
                result = self.command(profile + '-entry', [binary], timeout=60)
                self.assertEqual(result.stdout, EXPECTED_STDOUT)
                self.assertEqual(result.stderr, b'')
                self.assertEqual(digest(source), self.state['generated_c_sha256'])
                self.state['profiles'][profile] = {'entry_passed': True,
                                                   'image_sha256': digest(binary)}
                self.save()

    @classmethod
    def tearDownClass(cls):
        after = {str(path): digest(path) for path in cls.inputs}
        cls.state.update(phase='terminal', inputs_after=after,
                         input_guards_equal=after == cls.before)
        cls.state['component_accepted'] = (
            after == cls.before and cls.state['vm_entry_passed'] and
            all(cls.state['profiles'].get(name, {}).get('entry_passed', False)
                for name in ('ordinary', 'sanitized')))
        cls.save()
        if after != cls.before or digest(cls.module) != MODULE_SHA256:
            raise AssertionError('I require unchanged fixture, source and provider inputs.')


if __name__ == '__main__':
    unittest.main()
