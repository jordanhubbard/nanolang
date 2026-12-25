"""I refuse guarded/error preparation and retain only declared native host bytes."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import junit_seed_aot_audit as audit
from tests.native_process import run_captured


def chunk(kind, data):
    return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)


class PrerequisiteProtocol(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='aot-prerequisite-',dir=ROOT/'.test_output')
        self.addCleanup(self.temporary.cleanup);self.work=Path(self.temporary.name)
        self.home=self.work/'home';self.home.mkdir()
        for requirements in [b'[]',b'["matplotlib"]']:
            value=1469598103934665603
            for byte in requirements:value=((value^byte)*1099511628211)&((1<<64)-1)
            environment=self.home/'.nanolang/python/venvs'/f'{value:016x}'
            subprocess.run([sys.executable,'-m','venv','--without-pip',environment],check=True,capture_output=True,timeout=60)
        # I exercise the actual C provider with a controlled framed protocol.
        # This fixture installs no packages and does not claim actual matplotlib acceptance.
        image=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1,1,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(b'\0\0\0\0'))+chunk(b'IEND',b'')
        self.helper=self.work/'helper.py'
        self.helper.write_text('import base64,json,os,struct,sys\nPNG='+repr(base64.b64encode(image).decode())+'\n'+r'''
def read(count):
    data=b''
    while len(data)<count:
        part=sys.stdin.buffer.read(count-len(data))
        if not part:raise EOFError()
        data+=part
    return data
while True:
    try:count=struct.unpack('>I',read(4))[0];packet=json.loads(read(count))
    except EOFError:break
    op=packet['op'];mode=os.environ['AOT_PREP_CONTROL']
    result={'ok':True}
    if op=='sysinfo':result={'executable':sys.executable}
    if op=='deps':result={'packages':[]}
    if op=='mpl_render_png':result={'png':{'__pybridge_binary__':PNG if mode!='invalid-png'else base64.b64encode(b'not PNG').decode()}}
    response={'v':1,'id':packet['id'],'result':result}
    if op=='eval':
        assert packet['params']=={'expr':'1+1'}
        if mode!='privileged-eval':
            response={'v':1,'id':packet['id'],'error':{'code':-32602,'message':'Missing expr'if mode=='wrong-denial'else'Eval requires privileged mode'}}
    if op=='mpl_render_png'and mode=='backend-error':
        response={'v':1,'id':packet['id'],'error':{'code':-32602,'message':'controlled refusal'}}
    data=json.dumps(response).encode();sys.stdout.buffer.write(struct.pack('>I',len(data))+data);sys.stdout.buffer.flush()
    if op=='shutdown':break
''')

    def invoke(self, mode):
        output=self.work/'output'
        env={**os.environ,'HOME':str(self.home),'NANOLANG_PYBRIDGE_HELPER':str(self.helper),'AOT_PREP_CONTROL':mode}
        result=run_captured([sys.executable,ROOT/'scripts/junit_seed_aot_prerequisites.py','--output',output],cwd=ROOT,env=env,timeout=90)
        self.record=json.loads((output/'result.json').read_text())
        return result,output

    def test_complete_controlled_protocol_and_retained_inputs(self):
        result,output=self.invoke('valid');self.assertEqual(result.returncode,0,result.stderr)
        self.assertTrue(self.record['prepared']);self.assertFalse(self.record['qualification'])
        self.assertEqual(len(self.record['sessions']),2)
        for session in self.record['sessions']:
            self.assertTrue(session['prepared']);self.assertFalse(session['privileged'])
            self.assertEqual(hashlib.sha256((output/session['python']['retained']).read_bytes()).hexdigest(),session['python']['sha256'])
        self.assertEqual(self.record['sessions'][1]['png']['width'],1)
        self.assertEqual(self.record['before'],self.record['after'])
        archive=output/'python-environments.tar.gz'
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),self.record['environments_archive']['sha256'])
        with tarfile.open(archive)as stream:self.assertEqual(len([r for r in stream if r.name.endswith('/pyvenv.cfg')]),2)

    def test_nonempty_backend_error_is_not_success(self):
        result,_=self.invoke('backend-error');self.assertNotEqual(result.returncode,0)
        self.assertFalse(self.record['prepared']);self.assertIn('backend error',self.record['error'])
        self.assertFalse(self.record['sessions'][1].get('prepared',False))

    def test_png_payload_must_be_a_real_image(self):
        result,_=self.invoke('invalid-png');self.assertNotEqual(result.returncode,0)
        self.assertFalse(self.record['prepared']);self.assertIn('actual PNG',self.record['error'])

    def test_unrelated_error_cannot_claim_a_privilege_denial(self):
        result,_=self.invoke('wrong-denial');self.assertNotEqual(result.returncode,0)
        self.assertFalse(self.record['prepared']);self.assertIn('misreports privileged evaluation',self.record['error'])

    def test_privileged_evaluation_is_not_prepared(self):
        result,_=self.invoke('privileged-eval');self.assertNotEqual(result.returncode,0)
        self.assertFalse(self.record['prepared']);self.assertIn('privileged evaluation',self.record['error'])


class NativeRetention(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='aot-retention-',dir=ROOT/'.test_output')
        self.addCleanup(self.temporary.cleanup);self.work=Path(self.temporary.name)
        cc=shlex.split(os.environ.get('CC','cc'))
        source=self.work/'provider.c';source.write_text('int probe(void){return 7;}\n')
        self.provider=self.work/'provider with "quotes".so'
        subprocess.run([*cc,*(['-dynamiclib']if sys.platform=='darwin'else['-shared','-fPIC']),source,'-o',self.provider],check=True,capture_output=True,timeout=60)
        self.original=self.provider.read_bytes();self.digest=hashlib.sha256(self.original).hexdigest()
        source=self.work/'main.c';section='__DATA,__nanohost'if sys.platform=='darwin'else'.nanohost'
        declaration='NANOLANG_HOST_V1:'+self.digest+':'+str(self.provider)
        source.write_text('#include <stdio.h>\n__attribute__((used,section('+json.dumps(section)+'))) static const char host[]='+json.dumps(declaration)+';\nint main(void){puts("NANOLANG_HOST_V1:'+('0'*64)+':/absent/ordinary-string");return 0;}\n')
        self.native=self.work/'program';subprocess.run([*cc,source,'-o',self.native],check=True,capture_output=True,timeout=60)
        self.case=self.work/'products/case';self.case.mkdir(parents=True)
        archive=self.case/'products.tar.gz'
        with tarfile.open(archive,'w:gz')as stream:stream.add(self.native,arcname='program')
        self.row={'published':True,'source':'controlled-source.nano','archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'program_sha256':hashlib.sha256(self.native.read_bytes()).hexdigest()}
        (self.case/'result.json').write_text(json.dumps(self.row))

    def test_input_snapshot_preserves_bytes_and_refuses_drift(self):
        source=self.work/'guarded-tool';source.write_bytes(b'original input');source.chmod(0o755)
        before={str(source):hashlib.sha256(source.read_bytes()).hexdigest()}
        first=self.work/'first-inputs';first.mkdir();audit.retain_inputs(before,first)
        record=json.loads((first/'selected-inputs.json').read_text())[str(source)]
        retained=first/record['retained'];self.assertEqual(retained.read_bytes(),b'original input')
        self.assertEqual(retained.stat().st_mode&0o777,0o755)
        source.write_bytes(b'changed input');second=self.work/'second-inputs';second.mkdir()
        with self.assertRaisesRegex(ValueError,'changed guarded input'):audit.retain_inputs(before,second)
        self.assertFalse((second/'selected-inputs.json').exists())
        self.assertEqual(retained.read_bytes(),b'original input')

    def test_declared_section_not_an_ordinary_marker_string(self):
        result=audit.retain_hosts(self.work)
        self.assertEqual(result,{'native_programs':1,'artifact_paths':1})
        record=json.loads((self.work/'selected-hosts.json').read_text())
        self.assertEqual(set(record['artifacts']),{str(self.provider)})
        self.assertEqual((self.work/'selected-hosts'/self.digest).read_bytes(),self.original)
        self.provider.write_bytes(self.original+b'changed source image')
        before=(self.work/'selected-hosts.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'exact declared'):audit.retain_hosts(self.work)
        self.assertEqual((self.work/'selected-hosts.json').read_bytes(),before)
        self.assertEqual((self.work/'selected-hosts'/self.digest).read_bytes(),self.original)

    def test_changed_archive_or_native_program_refuses(self):
        for field in ['archive_sha256','program_sha256']:
            row={**self.row,field:'0'*64};(self.case/'result.json').write_text(json.dumps(row))
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'changed native'):audit.retain_hosts(self.work)
            self.assertFalse((self.work/'selected-hosts.json').exists())


if __name__=='__main__':unittest.main()
