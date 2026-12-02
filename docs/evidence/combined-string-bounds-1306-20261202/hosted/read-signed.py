#!/usr/bin/env python3
"""I verify my exact combined-source signed STRING component artifacts."""
import argparse,ast,hashlib,io,json,os,re,subprocess,zipfile
from pathlib import Path
REV='30996ea94e04c442c24dacbaf59fd5d668a5c790'
EXPECTED={'gcc':(15563584085,40359429,'f19e732348a56254fd6a09b4f9a1e673c83b9d23caec5d3ddb7f082ced59e716'), 'clang':(15563219831,38545184,'75ba37ebf2620cca86a71d639900671c54e1174dd495840921f16b5545f5910f')}
PREFIX='cstr-substring-qualification/'
ROOT='/home/runner/work/nanolang/nanolang/'
sha=lambda b:hashlib.sha256(b).hexdigest()
API_SHA256={'signed-run.json': '277c50b7d383c730621fbc29ebf512d38e0b234e0e456fa59aaadef350d58a0d', 'signed-jobs.json': 'b69a11618d0fe916bcb50e61272399b5da899f6f3164d25b112927b075c5b2bd', 'signed-artifacts.json': '9fa8382099899967ba6c77008c8591d25e4a17d23804d2b931d6e4c72a9c60da'}
def verify(directory,repo):
 for n,h in API_SHA256.items():assert sha((directory/n).read_bytes())==h,n
 run=json.loads((directory/'signed-run.json').read_text());jobs=json.loads((directory/'signed-jobs.json').read_text());metadata=json.loads((directory/'signed-artifacts.json').read_text())['artifacts']
 assert run['id']==46797054267 and run['head_sha']==REV and run['conclusion']=='success'
 assert jobs['total_count']==2 and len(jobs['jobs'])==2 and all(j['head_sha']==REV and j['conclusion']=='success' and all(s['conclusion']=='success' for s in j['steps']) for j in jobs['jobs'])
 git=lambda *a:subprocess.check_output(['git','-C',str(repo),*a],env=dict(os.environ,GIT_NO_REPLACE_OBJECTS='1'))
 fixture=next(ast.literal_eval(n.value) for n in ast.parse(git('show',REV+':tests/test_cstr_substring_bounds.py').decode()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCE' for t in n.targets))
 assert fixture.count('{"abcdef",')==15 and 'INT64_MAX' in fixture and 'failures==1' in fixture
 result=[]
 for label,(ident,size,digest) in EXPECTED.items():
  raw=(directory/('signed-'+label+'.zip')).read_bytes();assert len(raw)==size and sha(raw)==digest
  m=next(a for a in metadata if a['id']==ident);assert m['name']=='cstr-substring-'+label+'-'+REV and m['size_in_bytes']==size and m['digest']=='sha256:'+digest and m['workflow_run']['id']==run['id'] and m['workflow_run']['head_sha']==REV
  with zipfile.ZipFile(io.BytesIO(raw)) as z:
   assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
   members=[dict(name=i.filename,bytes=i.file_size,sha256=sha(z.read(i))) for i in z.infolist()]
   assert z.read(PREFIX+'revision.txt').decode().strip()==REV and z.read(PREFIX+'source-tree.txt')==git('ls-tree','-r',REV)
   initial=[n for n in z.namelist() if n.endswith('/inputs.json') and n.startswith('cstr-substring-bounds/')];assert len(initial)==1
   base=initial[0].removesuffix('inputs.json');inputs=json.loads(z.read(initial[0]));assert len(inputs)==7
   assert z.read(base+'bounds.c').decode()==fixture
   for name,want in inputs.items():
    assert name.startswith(ROOT);rel=name[len(ROOT):];assert sha(git('show',REV+':'+rel))==want
   guard=json.loads(z.read(base+'guards.json'));assert guard['unchanged'] and guard['after']==inputs and guard['release_accepted'] is False
   commands=json.loads(z.read(base+'commands.json'));assert len(commands)==6
   for i,row in enumerate(commands,1):
    assert row['limit_seconds']==60 and row['returncode']==0
    argv=row['argv'];assert argv
    if i in [1,2,4,5]:
     assert argv[0]==label and all(x in argv for x in ['-std=c11','-O1','-g','-Wall','-Wextra','-Werror','-Isrc'])
     assert ('-fsanitize=address,undefined' in argv)==(i>=4) and ('-fno-sanitize-recover=all' in argv)==(i>=4)
    if i in [1,4]:assert '-Dmalloc=nano_cstr_test_malloc' in argv and '-c' in argv and 'src/runtime/nl_string.c' in argv
    if i in [2,5]:assert 'src/utf8.c' in argv and str(Path(base)/'bounds.c') in ' '.join(argv)
    if i in [3,6]:assert z.read(base+str(i)+'.stdout')==b'CSTR-BOUNDS-OK\n'
    assert z.read(base+str(i)+'.stderr')==b''
   products=[base+'bounds-False',base+'bounds-True',PREFIX+'obj-normal/test_eval_string_buffer_failures',PREFIX+'obj-san/test_eval_string_buffer_failures']
   for n in products:
    image=z.read(n);assert image[:6]==b'\x7fELF\x02\x01' and int.from_bytes(image[18:20],'little')==62
    if n in [products[1],products[3]]:assert b'__asan_init' in image and b'__ubsan_handle' in image
   notice='I preserve borrowed caller buffers across two scratch allocation failures and both successful recovery calls.'
   for profile in ['normal','san']:
    log=z.read(PREFIX+'original-'+profile+'.log').decode();assert 'tests/test_eval_string_buffer_failures.c' in log and notice in log
    if profile=='san':assert all(x in log for x in ['-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer'])
   assert re.search(r'Ran 1 test in [^\n]+\n\nOK(?:\n|$)',z.read(PREFIX+'direct.log').decode())
   for n in ['initial','before-direct','before-original','before-original-san']:
    admission=json.loads(z.read(PREFIX+n+'.json'));assert all(d['free']>=20*1024**3 and d['free']/d['total']>=.10 for d in admission['disks']);assert admission['memory']['MemAvailable']/admission['memory']['MemTotal']>.10
   result.append(dict(compiler=label,artifact=ident,bytes=size,sha256=digest,members=len(members),source_guards=7,direct_commands=6,direct_cases=19,allocation_failure_recovery=True,original_buffer_controls=['normal','strictSAN'],products=products,release_accepted=False,member_index=members))
 return dict(source=REV,run=run['id'],profiles=result,release_accepted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--repo',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=verify(a.directory,a.repo);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({**r,'profiles':[{k:v for k,v in p.items() if k!='member_index'} for p in r['profiles']]},indent=2))
