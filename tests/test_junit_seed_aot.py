"""I preserve corpus selection, publication and the original outer deadline."""
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts import junit_seed_aot_audit as audit
from scripts import junit_seed_aot_compiler as compiler

ROOT = Path(__file__).resolve().parents[1]
FAKE = r'''#!/usr/bin/env python3
import os,sys,pathlib,shutil,subprocess,time,signal
role=pathlib.Path(sys.argv[0]).name
fault=os.environ.get('AOT_CONTROL_FAULT','')
if signal.SIGALRM in signal.pthread_sigmask(signal.SIG_BLOCK,[]):sys.exit(31)
if role=='nano_virt':
 if fault=='producer':sys.exit(17)
 pathlib.Path(sys.argv[-1]).write_bytes(b'control module')
elif '--verify-only'in sys.argv:
 if fault=='verify':sys.exit(19)
 if not pathlib.Path(sys.argv[-1]).is_file():sys.exit(29)
else:
 if fault=='publisher':sys.exit(23)
 if fault=='missing':sys.exit(0)
 if fault=='timeout':
  child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
  pathlib.Path(os.environ['AOT_CONTROL_CHILD']).write_text(str(child.pid))
  time.sleep(30)
 target=pathlib.Path(sys.argv[-2])
 if fault=='script':target.write_text('#!/bin/sh\nexit 0\n')
 else:shutil.copyfile(os.environ['AOT_CONTROL_NATIVE'],target)
 target.chmod(0o700)
 if fault=='mutation':(pathlib.Path(sys.argv[-1])/'bin/nvm2c').write_text('changed tool')
'''


class AuditProtocol(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='seed-aot-control-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root/'tests').mkdir()
        (self.root/'bin').mkdir()
        (self.root/'.test_output').mkdir()
        self.source = self.root/'tests/source.nano'
        self.source.write_text('fn main()->int{return 0}\nshadow main {assert (== (main) 0)}\n')
        self.driver = self.root/'driver.nvm'
        self.driver.write_bytes(b'control driver')
        for name in ['nano_virt', 'nano_vm', 'nvm2c']:
            path = self.root/'bin'/name
            path.write_text(FAKE)
            path.chmod(0o700)
        (self.root/'bin/nano_aot_runtime.o').write_bytes(b'control runtime')
        self.output = self.root/'.test_output/space \' output'
        self.output.write_bytes(b'prior\x00output')
        self.observations = self.root/'observations'
        self.environment = {'AOT_CONTROL_NATIVE': shutil.which('true'),
                            'NANOLANG_AOT_PRODUCT_ROOT': str(self.root),
                            'NANOLANG_AOT_DRIVER': str(self.driver),
                            'NANOLANG_AOT_OBSERVATIONS': str(self.observations)}

    def invoke(self, fault=''):
        with patch.dict(os.environ, {**self.environment, 'AOT_CONTROL_FAULT': fault}):
            result = compiler.compile_source(self.root, self.source, self.output,
                                             self.driver, self.observations)
        rows = [json.loads(path.read_text()) for path in self.observations.glob('*/result.json')]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]['terminal'])
        return result, rows[0]

    def test_success_uses_three_phases_and_preserves_actual_native_bytes(self):
        status, row = self.invoke()
        self.assertEqual(status, 0)
        self.assertTrue(row['published'])
        self.assertEqual([r['phase'] for r in row['commands']], ['producer','verify','publisher'])
        self.assertEqual(row['before'], row['after'])
        self.assertEqual(compiler.digest(self.output), row['program_sha256'])
        case, = self.observations.iterdir()
        with tarfile.open(case/'products.tar.gz') as archive:
            self.assertEqual(archive.extractfile('program').read(), self.output.read_bytes())
            self.assertEqual(archive.extractfile('source.nano').read(), self.source.read_bytes())
        self.assertEqual(list((self.root/'.test_output').glob('.junit-seed-aot-*')), [])
        self.assertEqual(subprocess.run([self.output], timeout=5).returncode, 0)

    def test_failed_tools_preserve_prior_output_and_stop_pipeline(self):
        for fault, expected, phases in [('producer',17,1),('verify',19,2),('publisher',23,3)]:
            with self.subTest(fault=fault):
                self.observations = self.root/('observations-'+fault)
                status, row = self.invoke(fault)
                self.assertEqual(status, expected)
                self.assertFalse(row['published'])
                self.assertEqual(len(row['commands']), phases)
                self.assertEqual(self.output.read_bytes(), b'prior\x00output')
                self.assertTrue(Path(row['staging']).is_dir())

    def test_success_without_native_output_is_a_failure(self):
        status, row = self.invoke('missing')
        self.assertNotEqual(status, 0)
        self.assertFalse(row['published'])
        self.assertEqual(self.output.read_bytes(), b'prior\x00output')

    def test_packaged_script_is_not_native_aot(self):
        status, row = self.invoke('script')
        self.assertNotEqual(status, 0)
        self.assertIn('actual supported native image', row['exception'])
        self.assertEqual(self.output.read_bytes(), b'prior\x00output')

    def test_changed_product_tool_refuses_publication(self):
        status, row = self.invoke('mutation')
        self.assertNotEqual(status, 0)
        self.assertIn('changed source', row['exception'])
        self.assertEqual(self.output.read_bytes(), b'prior\x00output')

    def test_directory_and_source_destination_are_refused(self):
        directory = self.root/'.test_output/directory'
        directory.mkdir()
        for target in [directory, self.source]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                compiler.compile_source(self.root, self.source, target, self.driver, self.observations)
        self.assertTrue(self.source.read_text().startswith('fn main'))

    def test_inherited_alarm_is_not_reset_and_kills_owned_descendants(self):
        child = self.root/'child.pid'
        env = {**os.environ, **self.environment, 'AOT_CONTROL_FAULT':'timeout',
               'AOT_CONTROL_CHILD':str(child)}
        started = time.monotonic()
        result = subprocess.run([sys.executable, str(ROOT/'scripts/junit_seed_aot_compiler.py'),
                                  str(self.source), '-o', str(self.output)], env=env,
            capture_output=True, timeout=10,
            preexec_fn=lambda: signal.setitimer(signal.ITIMER_REAL, 2))
        self.assertEqual(result.returncode, 128+signal.SIGALRM, result.stderr)
        self.assertLess(time.monotonic()-started, 8)
        row, = [json.loads(p.read_text()) for p in self.observations.glob('*/result.json')]
        self.assertTrue(0 < row['inherited_timer_seconds'] < 2)
        self.assertEqual(row['interrupted_signal'], signal.SIGALRM)
        self.assertFalse(row['published'])
        self.assertEqual(self.output.read_bytes(), b'prior\x00output')
        state = subprocess.run(['ps','-o','stat=','-p',child.read_text()],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        self.assertTrue(not state or state.startswith('Z'), state)

    def test_native_headers_preserve_actual_format_and_architecture(self):
        path = self.root/'image'
        for machine, architecture in [(62,'x86_64'),(183,'arm64')]:
            data = bytearray(32);data[:6]=b'\x7fELF\x02\x01';struct.pack_into('<H',data,18,machine)
            path.write_bytes(data)
            self.assertEqual(compiler.native_format(path), {'format':'ELF64','architecture':architecture})
        for machine, architecture in [(0x01000007,'x86_64'),(0x0100000c,'arm64')]:
            data=bytearray(32);data[:4]=b'\xcf\xfa\xed\xfe';struct.pack_into('<I',data,4,machine)
            path.write_bytes(data)
            self.assertEqual(compiler.native_format(path), {'format':'Mach-O64','architecture':architecture})
        path.write_bytes(b'NANOISA bytecode')
        with self.assertRaises(ValueError):compiler.native_format(path)

    def test_complete_report_retains_all237_original_identities(self):
        cases, sidecars = audit.original_contracts(ROOT)
        self.assertEqual(len(cases), 237)
        self.assertEqual(len(sidecars), 1)
        rows = [{'class':c,'name':n} for c,n in sorted(audit.expected_keys(cases))]
        audit.require_complete({'cases':rows}, cases)
        for changed in [rows[:-1], rows[:-1]+[rows[0]]]:
            with self.subTest(changed=len(changed)), self.assertRaises(ValueError):
                audit.require_complete({'cases':changed}, cases)


class ActualPublisher(unittest.TestCase):
    def test_checked_c_producer_and_existing_native_publisher(self):
        (ROOT/'.test_output').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.junit-aot-source-',dir=ROOT/'tests') as source_dir:
            with tempfile.TemporaryDirectory(prefix='junit-aot-smoke-',dir=ROOT/'.test_output') as work_dir:
                source = Path(source_dir)/'source.nano'
                source.write_text('fn main()->int{ (println "C-produced native") return 0 }\n'
                                  'shadow main { assert (== (+ 19 23) 42) }\n')
                work=Path(work_dir);driver=work/'publisher.nvm';output=work/'program'
                compiler.prepare_driver(ROOT, driver, work/'prepare')
                status=compiler.compile_source(ROOT,source,output,driver,work/'observations')
                self.assertEqual(status,0)
                result=subprocess.run([output],env={**os.environ,'NANO_VM':'/absent'},
                                      capture_output=True,text=True,timeout=60)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertEqual(result.stdout,'C-produced native\n')
                row,=[json.loads(p.read_text())for p in(work/'observations').glob('*/result.json')]
                self.assertEqual(row['before'],row['after'])
                self.assertTrue(row['published'])

if __name__ == '__main__':
    unittest.main()
