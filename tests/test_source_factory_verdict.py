"""I refuse a saved factory pass when command, cleanup or guards fail."""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock


WORKFLOW = Path(__file__).resolve().parents[1] / '.github/workflows/source-array-bounds.yml'
BODY = textwrap.dedent(WORKFLOW.read_text().split("<<'PYFACTORY'\n", 1)[1].split('          PYFACTORY', 1)[0])


class CleanupFailure(RuntimeError):
    pass


class SourceFactoryVerdictTests(unittest.TestCase):
    def exercise(self, mode):
        raw_directory = tempfile.TemporaryDirectory
        with raw_directory(prefix='nano-factory-verdict-control-') as base:
            root = Path(base)
            for name in ['bin/nanoc_c', 'tests/test_native_shadow_emitter.py',
                         'tests/selfhost_shadow_emitter.nano', 'src_nano/typecheck.nano']:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text('I am an inert factory control input.\n')
            evidence = root / '.test_output/source-array-bounds-qualification'
            evidence.mkdir(parents=True)
            order = []

            class ControlledDirectory:
                def __init__(self, *args, **kwargs):
                    self.directory = raw_directory(*args, **kwargs)

                def __enter__(self):
                    return self.directory.__enter__()

                def __exit__(self, *args):
                    result = self.directory.__exit__(*args)
                    order.append('cleanup')
                    if mode == 'cleanup-failure':
                        raise CleanupFailure('I refuse the injected cleanup failure.')
                    return result

            def run_command(argv, timeout):
                self.assertEqual(timeout, 300)
                self.assertEqual(argv[:3], [root / 'bin/nanoc_c', root / 'tests/selfhost_shadow_emitter.nano', '-o'])
                self.assertEqual(len(argv), 4)
                order.append('command')
                if mode == 'timeout':
                    raise subprocess.TimeoutExpired(list(map(str, argv)), 300,
                                                    output=b'partial stdout', stderr=b'timeout stderr')
                if mode == 'command-failure':
                    return types.SimpleNamespace(returncode=17, stdout='command stdout', stderr='command failure')
                Path(argv[-1]).write_bytes(b'I am an inert emitter image.\n')
                if mode == 'guard-drift':
                    (root / 'src_nano/typecheck.nano').write_text('I changed during the command.\n')
                return types.SimpleNamespace(returncode=0, stdout='command stdout', stderr='')

            module = types.ModuleType('tests.test_native_shadow_emitter')
            module.ROOT = root
            module.NativeShadowEmitter = type('InertEmitter', (), {'run_command': staticmethod(run_command)})
            failure = None
            with mock.patch.dict(sys.modules, {'tests.test_native_shadow_emitter': module}), \
                    mock.patch('tempfile.TemporaryDirectory', ControlledDirectory), mock.patch.dict(os.environ):
                os.environ.pop('NANO_SHADOW_TIMEOUT_SECONDS', None)
                try:
                    exec(compile(BODY, str(WORKFLOW) + ':PYFACTORY', 'exec'), {})
                except BaseException as error:
                    failure = error
            state = json.loads((evidence / 'original-factory.json').read_text())
            streams = {n: (evidence / ('original-factory.' + n)).read_text() for n in ['stdout', 'stderr']}
            self.assertTrue(state['terminal'])
            self.assertTrue(state['component_only'])
            self.assertFalse(state['native_emitter_suite_accepted'])
            self.assertFalse(state['release_accepted'])
            self.assertEqual(state['timeout_seconds'], 300)
            self.assertEqual(state['ordinary_seconds'], 10)
            self.assertEqual(order, ['command', 'cleanup'])
            return state, failure, streams

    def test_success_requires_command_cleanup_and_guards(self):
        state, failure, _ = self.exercise('success')
        self.assertIsNone(failure)
        self.assertTrue(state['factory_command_passed'])
        self.assertTrue(state['guards_equal'])
        self.assertNotIn('exception', state)

    def test_cleanup_failure_refuses_saved_pass_and_propagates(self):
        state, failure, _ = self.exercise('cleanup-failure')
        self.assertIsInstance(failure, CleanupFailure)
        self.assertEqual(state['exit_code'], 0)
        self.assertTrue(state['guards_equal'])
        self.assertIn('image_sha256', state)
        self.assertIn('CleanupFailure', state['exception'])
        self.assertFalse(state['factory_command_passed'])

    def test_command_failure_refuses_saved_pass(self):
        state, failure, streams = self.exercise('command-failure')
        self.assertIsInstance(failure, AssertionError)
        self.assertEqual(state['exit_code'], 17)
        self.assertFalse(state['factory_command_passed'])
        self.assertEqual(streams['stderr'], 'command failure')

    def test_timeout_refuses_saved_pass_and_retains_partial_streams(self):
        state, failure, streams = self.exercise('timeout')
        self.assertIsInstance(failure, subprocess.TimeoutExpired)
        self.assertFalse(state['factory_command_passed'])
        self.assertEqual(streams, dict(stdout='partial stdout', stderr='timeout stderr'))

    def test_guard_drift_refuses_saved_pass(self):
        state, failure, _ = self.exercise('guard-drift')
        self.assertIsInstance(failure, AssertionError)
        self.assertFalse(state['guards_equal'])
        self.assertFalse(state['factory_command_passed'])


if __name__ == '__main__':
    unittest.main()
