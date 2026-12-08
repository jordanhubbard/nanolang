"""I check only my CPU adapter's actual-child contract, not native sampling."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ci_retained_emitter_trace as retained


class RetainedCPUAdapterTest(unittest.TestCase):
    def fixture(self, root, code):
        (root/'bin').mkdir()
        seed = root/'bin/nanoc_c'
        seed.write_text('#!'+sys.executable+'\nimport json,os,sys\n'
            'print(json.dumps(dict(argv=sys.argv,environment=dict(os.environ),cwd=os.getcwd())))\n'
            'print(\'{"event":"cseed-shadow-phase","phase":"dispatch-start"}\',file=sys.stderr)\n'
            'sys.exit('+str(code)+')\n')
        seed.chmod(0o700)

    def test_actual_child_status_environment_and_raw_bytes(self):
        for code in (0, 1):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary); self.fixture(root,code)
                out=root/'evidence'; out.mkdir(); observer=root/'separate-observer'
                def observed(process, actual_root, actual_out, **bounds):
                    self.assertEqual((actual_root,actual_out),(root,out))
                    self.assertEqual(bounds,dict(timeout=300,body_only=True,sample_seconds=1))
                    stdout,stderr=process.communicate(timeout=3)
                    (out/'command.stdout.raw').write_bytes(stdout)
                    (out/'command.stderr.raw').write_bytes(stderr)
                environment=dict(os.environ,**{n:'disposable' for n in retained.TOKENS},NANO_SHADOW_TRACE='1')
                environment.pop('NANO_SHADOW_TIMEOUT_SECONDS',None)
                with patch.dict(os.environ,environment,clear=True), patch.object(retained.cpu,'prepare') as prepare, patch.object(retained.cpu,'communicate_observed',side_effect=observed):
                    result=retained.observe_cpu(root,observer,out,{'CC':'cc','NANO_BUILD_CACHE':'original-cache','GH_TOKEN':'exported-disposable'})
                prepare.assert_called_once_with(observer,out,sample_window_ms=9000)
                child=json.loads((out/'compiler.stdout').read_text())
                self.assertFalse(set(retained.TOKENS)&child['environment'].keys())
                self.assertNotIn('NANO_SHADOW_TRACE',child['environment'])
                self.assertNotIn('NANO_SHADOW_TIMEOUT_SECONDS',child['environment'])
                self.assertEqual(child['environment']['NANO_SHADOW_PHASE_TRACE'],'1')
                self.assertEqual(child['environment']['NANO_BUILD_CACHE'],'original-cache')
                self.assertEqual(child['argv'][1:], [str(root/'tests/selfhost_shadow_emitter.nano'),'-o',str(out/'emitter-diagnostic')])
                self.assertEqual(child['cwd'],str(root))
                self.assertEqual(result['exit_code'],code)
                self.assertEqual(result['leader_exit'],code)
                self.assertTrue(result['terminal'])
                self.assertFalse(result['qualification'])
                self.assertEqual(result['command_timeout_seconds'],300)
                self.assertEqual(result['shadow_seconds'],10)
                self.assertTrue(result['phase_trace'])
                self.assertFalse(result['per_shadow_trace'])
                self.assertEqual((out/'compiler.stderr').read_bytes(),(out/'command.stderr.raw').read_bytes())
                self.assertEqual(json.loads((out/'phases.json').read_text()),[dict(event='cseed-shadow-phase',phase='dispatch-start')])

    def test_observer_error_reaps_owned_process_and_preserves_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); self.fixture(root,0)
            (root/'bin/nanoc_c').write_text('#!'+sys.executable+'\nimport time\ntime.sleep(60)\n')
            out=root/'evidence'; out.mkdir(); owned=[]
            def refused(process,*args,**kwargs):
                owned.append(process)
                raise RuntimeError('I preserve my observer refusal.')
            with patch.object(retained.cpu,'prepare'), patch.object(retained.cpu,'communicate_observed',side_effect=refused):
                with self.assertRaisesRegex(RuntimeError,'observer refusal'):
                    retained.observe_cpu(root,root/'observer',out,{})
            self.assertEqual(len(owned),1)
            self.assertIsNotNone(owned[0].returncode)
            result=json.loads((out/'result.json').read_text())
            self.assertTrue(result['terminal'])
            self.assertNotEqual(result['exit_code'],0)
            self.assertTrue(owned[0].stdout.closed)
            self.assertTrue(owned[0].stderr.closed)


if __name__=='__main__':
    unittest.main()
