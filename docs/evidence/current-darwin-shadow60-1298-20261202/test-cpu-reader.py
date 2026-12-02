"""I exercise CPU-reader refusals with synthetic records; I run no native product."""
from pathlib import Path
import copy
import importlib.util
import json
import tempfile
import subprocess
import sys
import io
from unittest.mock import patch
import unittest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('cpu', ROOT/'scripts/ci_darwin_emitter_cpu.py')
cpu = importlib.util.module_from_spec(spec); spec.loader.exec_module(cpu)

class Controls(unittest.TestCase):
    def fixture(self, directory):
        phases = []
        for phase, seconds in [('dispatch-start',1),('report-start',21),('report-returned',21.01),('dispatch-returned',32)]:
            ns = int(seconds*1e9)
            phases.append(dict(event='cseed-shadow-phase',phase=phase,pid=222,clock_ok=True,monotonic_seconds=ns//10**9,monotonic_nanoseconds=ns%10**9))
        rows = [dict(event='sample',pid=222,parent=111,before_ns=int((1.1+i)*1e9),after_ns=int((1.1+i)*1e9)+1000,
                     start_absolute=999,birth_seconds=90,birth_microseconds=1,usage_result=0,bsd_result=136,
                     user_time=i*900000000,system_time=i*10000000) for i in range(30)]
        rows.insert(0,dict(event='clock',numer=125,denom=3))
        rows += [dict(event='process-event',ident=222,filter=-5,fflags=0x80000000,flags=0),dict(event='end',result=0)]
        observations = [dict(phase='dispatch-start',sampler_pid=301,before_launch_ns=1100000000),
                        dict(phase='report-returned',sampler_pid=302,before_launch_ns=21100000000)]
        workers = [dict(pid=301,terminal_seen_ns=10000000000),dict(pid=302,terminal_seen_ns=30000000000)]
        return dict(phases=phases,rows=rows,observations=observations,workers=workers,sample='Process: nanoc_c [222]\nCall graph:\n    800 Thread_1\n')

    def run_fixture(self, data):
        with tempfile.TemporaryDirectory() as temporary:
            q=Path(temporary)
            (q/'command.stderr').write_text(''.join(json.dumps(p,separators=(',',':'))+'\n' for p in data['phases']))
            (q/'cpu.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in data['rows']))
            (q/'cpu-sampling.json').write_text(json.dumps(data['observations']))
            (q/'cpu-workers.json').write_text(json.dumps(data['workers']))
            for phase in ['dispatch-start','report-returned']:
                (q/(phase+'.sample.txt')).write_text(data['sample'])
            cpu.validate(q,111,222)
            return json.loads((q/'cpu-readback.json').read_text())

    def test_positive(self):
        result=self.run_fixture(self.fixture(None))
        self.assertEqual(len(result['intervals']),2)
        self.assertFalse(result['qualification'])
        interval=result['intervals'][0]
        self.assertAlmostEqual(interval['observed_user_seconds'],interval['observed_user_ticks']*125/3/1e9)
        self.assertFalse(result['descendants_cpu_included'])

    def test_refusals(self):
        def change_pid(d): d['rows'][10]['pid']=333
        def change_birth(d): d['rows'][10]['birth_microseconds']=2
        def reverse_cpu(d): d['rows'][10]['user_time']=0
        def failed_clock(d): d['phases'][0]['clock_ok']=False
        def failed_read(d): d['rows'][10]['usage_result']=1
        def wrong_sample(d): d['sample']=d['sample'].replace('[222]','[333]')
        def crossed_window(d): d['workers'][0]['terminal_seen_ns']=22000000000
        def missing_timebase(d): d['rows'].pop(0)
        def wrong_exit(d): d['rows'][-2]['ident']=333
        def no_graph(d): d['sample']='Process: nanoc_c [222]\nNo samples\n'
        for edit in [change_pid,change_birth,reverse_cpu,failed_clock,failed_read,wrong_sample,crossed_window,no_graph,missing_timebase,wrong_exit]:
            with self.subTest(edit=edit.__name__):
                data=self.fixture(None);edit(data)
                with self.assertRaises(RuntimeError): self.run_fixture(data)

    def test_failed_read_after_exit(self):
        data=self.fixture(None)
        row=copy.deepcopy(data['rows'][1]);row.update(usage_result=1,bsd_result=0,start_absolute=0)
        data['rows'].insert(-1,row)
        self.assertEqual(self.run_fixture(data)['usable_samples'],30)

class PipeControls(unittest.TestCase):
    def run_driver(self, code, limit):
        with tempfile.TemporaryDirectory() as temporary:
            q=Path(temporary)
            process=subprocess.Popen([sys.executable,'-c',code], stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE,start_new_session=True)
            try:
                with self.assertRaises((RuntimeError,subprocess.TimeoutExpired)):
                    cpu.communicate_observed(process,ROOT,q,timeout=limit)
                self.assertIsNotNone(process.poll())
                return ((q/'command.stdout.raw').read_bytes(),(q/'command.stderr.raw').read_bytes(),
                        json.loads((q/'cpu-observation-status.json').read_text()))
            finally:
                process.stdout.close();process.stderr.close()

    def test_both_pipes_drained_without_phase(self):
        out,err,_=self.run_driver("import os;os.write(1,b'a'*200000);os.write(2,b'b'*200000)",3)
        self.assertEqual(out,b'a'*200000);self.assertEqual(err,b'b'*200000)

    def test_timeout_stops_owned_command(self):
        out,_,status=self.run_driver("import os,time;os.write(1,b'before');time.sleep(10)",.2)
        self.assertEqual(out,b'before');self.assertIn('TimeoutExpired',status['error'])

    def test_invalid_child_refused_before_attachment(self):
        row=dict(event='cseed-shadow-phase',phase='dispatch-start',pid=1,clock_ok=True)
        code="import os,time;os.write(2,"+repr((json.dumps(row,separators=(',',':'))+'\n').encode())+");time.sleep(10)"
        _,_,status=self.run_driver(code,3)
        self.assertIn('invalid shadow phase',status['error'])

class LaunchControls(unittest.TestCase):
    def test_arming_receipt_need_not_be_last(self):
        with tempfile.TemporaryDirectory() as temporary:
            q=Path(temporary)
            code="import json,time,sys;" + ";".join(
                "print(json.dumps(dict(event='cseed-shadow-phase',phase="+repr(phase)+",pid=222,clock_ok=True),separators=(',',':')),flush=True,file=sys.stderr);time.sleep(.05)"
                for phase in ['dispatch-start','report-returned'])
            process=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE,start_new_session=True)
            calls=[]
            class Worker:
                def __init__(self, argv, **kwargs):
                    self.pid=300+len(calls);self.stdin=io.BytesIO();calls.append(argv)
                    if argv[0].endswith('cpu-observer'):
                        rows=[dict(event='sample',usage_result=0,bsd_result=136,
                                   parent=process.pid,start_absolute=999),dict(event='armed'),dict(event='sample')]
                        # I include a later complete sample and a partial final row.
                        (q/'cpu.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows)+'{')
                def poll(self): return 0
                def wait(self,timeout=None): return 0
            try:
                with patch.object(cpu,'identity',return_value='verified mock identity'), \
                     patch.object(cpu.subprocess,'Popen',side_effect=Worker), \
                     patch.object(cpu,'validate',return_value=None):
                    out,err=cpu.communicate_observed(process,ROOT,q,timeout=3)
                self.assertEqual(out,'');self.assertIn('report-returned',err)
                self.assertEqual(len(calls),3)
                self.assertEqual([r['phase'] for r in json.loads((q/'cpu-sampling.json').read_text())],
                                 ['dispatch-start','report-returned'])
            finally:
                if process.poll() is None: process.kill();process.wait(timeout=2)
                process.stdout.close();process.stderr.close()

    def test_ps_identity_refusal(self):
        completed=subprocess.CompletedProcess([],0,stdout='999 /wrong/image\n')
        with patch.object(cpu.subprocess,'run',return_value=completed):
            with self.assertRaises(RuntimeError):cpu.identity(222,111,ROOT/'bin/nanoc_c')

if __name__=='__main__': unittest.main(verbosity=2)
