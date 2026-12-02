#!/usr/bin/env python3
"""I verify one final-only cleanup diagnostic; I execute no archived product."""
from pathlib import Path
import argparse,hashlib,io,json,os,re,subprocess,zipfile
PRODUCT='b73ba5f8f796fd0131bdd6fd9b64ac2a26b5d288'
OBSERVER='fbe5c2e99a8c14266fa266afd301a08cb922dab5'
DIGEST='0a4cd53edc5740c31437a19c099ff73a239b96a9b625c97fa9c9a5ae76d94d8f'
ROOT='/home/runner/work/nanolang/nanolang/'
Q='.test_output/shadow-completion-diagnostic/'
sha=lambda b:hashlib.sha256(b).hexdigest()
API_SHA256={'artifact.json': '92266ec4571cdaf9c90e92d1dc8c0f6f2712aba8c1a3ef63f2ed7d7c40b91e3e', 'run.json': '877a6f0e9a67d2a55089671b3d6aebd28c216cc3086fa535adc9ac905dcd379d', 'jobs.json': 'bc2061279ac46303302b229e548a2fc4f645f8dfd280cb817f032b2257377f31'}
def verify(directory,repo,failed_gcc):
 for n,want in API_SHA256.items():assert sha((directory/n).read_bytes())==want,n
 raw=(directory/'diagnostic.zip').read_bytes();assert len(raw)==59077666 and sha(raw)==DIGEST
 meta=json.loads((directory/'artifact.json').read_text());run=json.loads((directory/'run.json').read_text());jobs=json.loads((directory/'jobs.json').read_text())
 assert meta['id']==15563401498 and meta['digest']=='sha256:'+DIGEST and meta['size_in_bytes']==len(raw)
 assert meta['workflow_run']['id']==46794407109 and meta['workflow_run']['head_sha']==OBSERVER
 assert run['id']==46794407109 and run['head_sha']==OBSERVER and run['conclusion']=='success'
 assert jobs['total_count']==1 and jobs['jobs'][0]['id']==143164789797 and jobs['jobs'][0]['conclusion']=='success'
 assert all(s['conclusion']=='success' for s in jobs['jobs'][0]['steps'])
 env=dict(os.environ,GIT_NO_REPLACE_OBJECTS='1')
 git=lambda *a:subprocess.check_output(['git','-C',str(repo),*a],env=env)
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
  assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
  members=[dict(name=i.filename,bytes=i.file_size,sha256=sha(z.read(i))) for i in z.infolist()]
  read=lambda n:json.loads(z.read(Q+n))
  before=read('identities-before.json');assert before==read('identities-after.json')
  invocation=read('invocation.json');result=read('result.json');phases=read('phase-readback.json');proof=read('clone-proof.json')
  assert invocation['product_revision']==PRODUCT and invocation['observer_revision']==OBSERVER and invocation['cwd']==ROOT[:-1]
  assert invocation['shadow_seconds']==60 and invocation['command_seconds']==300 and invocation['original_release_shadow_seconds']==10 and invocation['run_count']==1
  settings=invocation['environment'];tmp=settings['TMPDIR'];assert tmp.startswith('/tmp/nano-native-shadows-') and '/' not in tmp[len('/tmp/'):]
  assert invocation['command']==[ROOT+'bin/nanoc_c',ROOT+'tests/selfhost_shadow_emitter.nano','-o',tmp+'/nanoc_c']
  assert settings['CC']=='gcc' and settings['NANO_SHADOW_TIMEOUT_SECONDS']=='60' and settings['NANO_SHADOW_PHASE_TRACE']=='1'
  assert all(settings[n] is None for n in ['CFLAGS','LDFLAGS','NANO_BUILD_CACHE','NANO_SHADOW_TRACE','DEVELOPER_DIR','SDKROOT'])
  assert invocation['host'][0]=='Linux' and invocation['host'][4]=='x86_64'
  assert result['exit_code']==0 and result['command_timeout'] is False and result['elapsed_seconds']<300
  assert all(r['qualification'] is False for r in [invocation,result,phases,proof])
  assert result['original_release_gate_passed'] is phases['original_release_gate_passed'] is False
  original_seed=z.read(Q+'retained-original-nanoc_c');observed_seed=z.read('bin/nanoc_c')
  assert sha(original_seed)==z.read(Q+'retained-seed.sha256').decode().strip()=='c8b424713c3928eaf4d329faa8ebbc436084d9ee304471313c0acaf371dd8b31'
  assert sha(observed_seed)==z.read(Q+'observed-seed.sha256').decode().strip() and observed_seed!=original_seed
  old=failed_gcc.read_bytes();assert len(old)==84096563 and sha(old)=='e6d18f371224b2ffc4cbe636a0689a39a22b71b86ca4c7cf3b2c2e69cadfc776'
  with zipfile.ZipFile(io.BytesIO(old)) as prev:
   assert prev.testzip() is None and prev.read('bin/nanoc_c')==original_seed
   providers={n:d for d,n in (r.split() for r in prev.read('.test_output/source-array-bounds-qualification/providers.sha256').decode().splitlines())}
   factory=json.loads(prev.read('.test_output/source-array-bounds-qualification/original-factory.json'));assert factory==read('original-factory.json') and factory['ordinary_seconds']==10 and factory['timeout_seconds']==300 and factory['exit_code']==1 and not factory['factory_command_passed']
   assert 'I stopped shadow execution after 10 seconds.' in prev.read('.test_output/source-array-bounds-qualification/original-factory.stderr').decode()
   assert providers==read('retained-providers.json')
   assert all(sha(z.read(n))==d for n,d in providers.items() if n!='bin/nanoc_c')
  # I compare the original and derived source bytes without importing code.
  # No retained code or compiled product is executed here.
  names=['src/env.c','src/main.c','src/eval/value_journal.inc']
  expected={'src/env.c':'fcbc91e94a19968e5d77463b024d97b8bf9e9a47ac06ee6e4f4ce70a2fd108a5','src/main.c':'88b9f2eccb9dee0fb7a4d6e3b82d83a25c147eab5f858ffe80a700cecb0f2689','src/eval/value_journal.inc':'786820e63c17a733039f2ea2bf901a9ccbd3ff8c364a33002d44cf0786724007'}
  assert proof['product_revision']==PRODUCT and proof['derivative']==expected
  for n in names:
   src=git('show',PRODUCT+':'+n);a=z.read(Q+'observer-sources/'+Path(n).name+'.original');b=z.read(Q+'observer-sources/'+Path(n).name+'.observed')
   assert a==src and sha(a)==proof['original'][n] and sha(b)==expected[n]==before[ROOT+n]
  assert proof['proof']['journal_include_unchanged'] and proof['proof']['no_constructor_wrapper_or_census'] and proof['proof']['object_code_identity_claimed'] is False
  # Definition bodies are checked against archived clones below, without imports.
  # I delimit each fixed void definition with a small lexical brace scanner.
  def function(text,name):
   matches=list(re.finditer(r'(?m)^(?:static )?void '+re.escape(name)+r'\([^;{}]*\)\s*\{',text));assert len(matches)==1,name
   start=matches[0].start();i=matches[0].end()-1;depth=0;state='code'
   while i<len(text):
    c=text[i];pair=text[i:i+2]
    if state=='code':
     if pair in ['/*','//']:state='comment' if pair=='/*' else 'line';i+=2;continue
     if c in ['"',"'"]:state=c
     elif c=='{':depth+=1
     elif c=='}':
      depth-=1
      if not depth:return text[start:i+1]
    elif state=='comment':
     if pair=='*/':state='code';i+=2;continue
    elif state=='line':
     if c=='\n':state='code'
    elif c=='\\':i+=2;continue
    elif c==state:state='code'
    i+=1
   raise AssertionError(name)
  original_env=z.read(Q+'observer-sources/env.c.original').decode();observed_env=z.read(Q+'observer-sources/env.c.observed').decode();journal=z.read(Q+'observer-sources/value_journal.inc.original').decode()
  for ordinary,derived,source in [('env_clear_variables','env_cleanup_observe_final',original_env),('env_reclaim_static_arrays','observer_reclaim_static_arrays',original_env),('env_journal_clear','observer_journal_clear',journal)]:
   baseline=function(source,ordinary);assert function(journal if ordinary=='env_journal_clear' else observed_env,ordinary)==baseline
   clone='\n'.join(line for line in function(observed_env,derived).splitlines() if 'observer_cleanup_phase(' not in line and 'observer_cleanup_gc_stats();' not in line)
   for a,b in [('env_cleanup_observe_final','env_clear_variables'),('observer_reclaim_static_arrays','env_reclaim_static_arrays'),('observer_journal_clear','env_journal_clear')]:clone=clone.replace(a,b)
   if not baseline.startswith('static '):clone=clone.removeprefix('static ')
   assert clone==baseline and proof['proof']['ordinary_and_normalized_clone_source_sha256'][ordinary]==sha(baseline.encode())
  tree={p:md.split()[2] for md,p in (r.split('\t',1) for r in git('ls-tree','-rz',PRODUCT).decode().rstrip('\0').split('\0'))}
  allowed=('docs/evidence/capture-complete-hosted-20261122/','docs/evidence/gas246-identified-x86-20261121/','docs/evidence/gas246-regression-20261121/')
  selected={p[len(ROOT):]:d for p,d in before.items() if p.startswith(ROOT) and p[len(ROOT):] in tree}
  assert set(selected)=={n for n in tree if not n.startswith('docs/evidence/') or n.startswith(allowed)} and len(selected)==6240
  blobs=subprocess.check_output(['git','-C',str(repo),'cat-file','--batch'],env=env,input=''.join(tree[n]+'\n' for n in selected).encode());stream=io.BytesIO(blobs)
  for name,d in selected.items():
   header=stream.readline().split();assert header[0].decode()==tree[name] and header[1]==b'blob';body=stream.read(int(header[2]));assert stream.read(1)==b'\n'
   assert hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()==tree[name]
   assert sha(body)==(proof['original'][name] if name in names else d)
  assert not stream.read()
  wf=git('show',OBSERVER+':.github/workflows/map-prefix-cleanup-diagnostic.yml').decode();generated=wf.split("cat > .test_output/shadow-completion-diagnostic/run.py <<'PY'\n",1)[1].split('\n          PY\n',1)[0];generated='\n'.join(line[10:] for line in generated.splitlines())+'\n'
  assert z.read(Q+'run.py')==generated.encode() and before[ROOT+Q+'run.py']==sha(generated.encode())
  products=[n for n in z.namelist() if n.startswith(('bin/','lib/'))]
  assert len(products)==11
  for n in products:assert before[ROOT+n]==sha(z.read(n)),n
  tools={n:d for n,d in before.items() if not n.startswith(ROOT)};assert len(tools)==5
  assert set(before)=={ROOT+n for n in selected}|{ROOT+n for n in products}|{ROOT+Q+'run.py'}|set(tools)
  for label in ['before-capture','before-support','before-observe']:
   a=read('admission-'+label+'.json');assert a['memory']['MemAvailable']/a['memory']['MemTotal']>=.10 and all(d['free']>=20*1024**3 and d['free']/d['total']>=.10 for d in a['disks'])
  decoder=json.JSONDecoder();stderr=z.read(Q+'command.stderr').decode();events=[];offset=0
  while True:
   offset=stderr.find('{"event":"cseed-shadow-phase"',offset)
   if offset<0:break
   e,size=decoder.raw_decode(stderr[offset:]);events.append(e);offset+=size
  assert events==phases['phases'];sup=events[-1];child=events[:-1];labels=[e['phase'] for e in child]
  assert sup['phase']=='supervisor-status' and sup['pid']==result['parent_pid']==phases['parent_pid'] and sup['child_pid']==phases['child_pid']
  assert all(e['clock_ok'] for e in events) and all(e['pid']==sup['child_pid'] for e in child)
  assert sup['reaped'] and sup['completed'] and sup['parent_start_clock_ok'] and not sup['parent_timeout'] and not sup['clock_failure'] and sup['deadline_seconds']==60 and sup['exit_code']==sup['signal']==sup['wait_status']==0
  required=['dispatch-start','report-start','report-returned','cleanup-start','cleanup-index-done','cleanup-arrays-done','cleanup-bindings-done','cleanup-end','dispatch-returned','completion-written','flush-start','flush-end']
  assert all(labels.count(n)==1 for n in required);pos=[labels.index(n) for n in required];assert pos==sorted(pos)
  assert child[0]['value']==60 and child[labels.index('report-start')]['value']==phases['selected_tests']==1139
  assert all(child[labels.index(n)]['value']==1 for n in ['report-returned','dispatch-returned','completion-written'])
  gc=[json.loads(line) for line in stderr.splitlines() if line.startswith('{"event":"cseed-cleanup-gc"')];assert len(gc)==1 and gc==read('cleanup-gc.json') and gc[0]['pid']==sup['child_pid']
  assert all(type(gc[0][n]) is int and gc[0][n]>=0 for n in ['num_objects','current_usage'])
  assert stderr.index('"phase":"cleanup-journal-start"')<stderr.index('"event":"cseed-cleanup-gc"')<stderr.index('"phase":"cleanup-journal-retire-done"')
  ns=lambda e:e['monotonic_seconds']*10**9+e['monotonic_nanoseconds'];times=[ns(e) for e in events];assert times==sorted(times)
  intervals=[dict(start=a['phase'],end=b['phase'],seconds=(ns(b)-ns(a))/1e9) for a,b in zip(events,events[1:])];assert intervals==phases['observed_intervals_seconds']
  image=z.read(Q+'emitter');assert image[:6]==b'\x7fELF\x02\x01' and int.from_bytes(image[18:20],'little')==62 and sha(image)==result['output_sha256']
  return dict(run=run['id'],artifact=meta['id'],artifact_bytes=len(raw),artifact_sha256=DIGEST,members=len(members),source_guards=len(selected),all_guards=len(before),original_seed_sha256=sha(original_seed),observer_seed_sha256=sha(observed_seed),normalization_proof=proof['proof'],selected_tests=1139,observed_intervals_seconds=intervals,gc=gc,whole_command_seconds=result['elapsed_seconds'],qualification=False,original_release_gate_passed=False,host_tools_recorded_not_captured=tools,member_index=members)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--repo',type=Path,required=True);p.add_argument('--failed-gcc',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=verify(a.directory,a.repo,a.failed_gcc);a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['member_index','host_tools_recorded_not_captured']},indent=2))
