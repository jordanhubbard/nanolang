"""I check diagnostic flags and failure propagation with an actual child."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ci_shadow_cleanup_phases as phases


class RetainedEmitterTraceTest(unittest.TestCase):
    def test_original_and_opt_in_child_contracts(self):
        tokens = ('GH_TOKEN', 'GITHUB_TOKEN', 'ACTIONS_RUNTIME_TOKEN', 'ACTIONS_ID_TOKEN_REQUEST_TOKEN')
        for traced, phase_trace in ((False, True), (True, True), (False, False)):
            with self.subTest(traced=traced, phase_trace=phase_trace), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); (root/'bin').mkdir(); out = root/'observation'; out.mkdir()
                seed = root/'bin/nanoc_c'
                seed.write_text('#!'+sys.executable+'\nimport json, os, sys\n'
                    'print(json.dumps(dict(argv=sys.argv, environment=dict(os.environ))))\n'
                    'if os.environ.get("NANO_SHADOW_PHASE_TRACE"): print(\'{"event":"cseed-shadow-phase","phase":"dispatch-start"}\', file=sys.stderr)\n'
                    'sys.exit(1)\n')
                seed.chmod(0o700)
                environment = dict(os.environ, **{n: 'disposable-test-token' for n in tokens}, NANO_SHADOW_TRACE='inherited')
                environment.pop('NANO_SHADOW_TIMEOUT_SECONDS', None)
                with patch.dict(os.environ, environment, clear=True), contextlib.redirect_stdout(io.StringIO()):
                    result = phases.observe(root, out, {}, census_required=False,
                                            per_shadow_trace=traced, absolute_fixture=traced, phase_trace=phase_trace)
                child = json.loads((out/'compiler.stdout').read_text())
                self.assertEqual(result['exit_code'], 1)
                self.assertEqual(result['leader_exit'], 1)
                self.assertTrue(result['terminal'])
                self.assertFalse(result['qualification'])
                self.assertEqual(result['command_timeout_seconds'], 300)
                self.assertEqual(result['shadow_seconds'], 10)
                self.assertEqual(result['per_shadow_trace'], traced)
                self.assertFalse(set(tokens) & child['environment'].keys())
                self.assertEqual(child['environment'].get('NANO_SHADOW_TRACE'), '1' if traced else None)
                self.assertEqual(child['environment'].get('NANO_SHADOW_PHASE_TRACE'), '1' if phase_trace else None)
                self.assertEqual(result['phase_trace'], phase_trace)
                fixture = 'tests/selfhost_shadow_emitter.nano'
                self.assertEqual(child['argv'][1], str(root/fixture) if traced else fixture)
                records = json.loads((out/'phases.json').read_text())
                self.assertEqual(len(records), 1 if phase_trace else 0)
                if phase_trace:
                    self.assertEqual(records[0]['phase'], 'dispatch-start')


if __name__ == '__main__':
    unittest.main()
