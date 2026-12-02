#!/usr/bin/env python3
"""I read my frozen diagnostic archive; I execute no retained product."""
from pathlib import Path
import argparse,hashlib,io,json,os,re,subprocess,zipfile
P='b73ba5f8f796fd0131bdd6fd9b64ac2a26b5d288'
O='b39f865c2c943fcf9b901c1b4eb97fdd17b09234'
D='25daf8d2808d60903f8d6c06ede66b4238e9a8e0b12ebbd88a4d1d480c7f5952'
ROOT='/home/runner/work/nanolang/nanolang/'
Q='.test_output/shadow-completion-diagnostic/'
API_SHA256={'artifact.json': 'ec20492e14bff2254a3e639a07267958c17a85923ec9ab95550a43d1a776a8a4', 'run.json': '48b55ed2f8845927509329e6a3c20c44249ddd7fdabe2ee8bdbb42d715310d4b', 'jobs.json': '35996abe187ff6fbdd8a735987635576f4fada6894e5b51fc2cff4a0ae8f4543'}
sha=lambda b:hashlib.sha256(b).hexdigest()
def verify(directory,repo,failed_gcc):
 for name,want in API_SHA256.items():assert sha((directory/name).read_bytes())==want,name
 raw=(directory/'diagnostic.zip').read_bytes();assert len(raw)==50050920 and sha(raw)==D
 meta=json.loads((directory/'artifact.json').read_text());run=json.loads((directory/'run.json').read_text());jobs=json.loads((directory/'jobs.json').read_text())
 assert meta['id']==15560984846 and meta['digest']=='sha256:'+D and meta['size_in_bytes']==len(raw)
 assert meta['workflow_run']['id']==46792323380 and meta['workflow_run']['head_sha']==O
 assert run['id']==46792323380 and run['head_sha']==O and run['conclusion']=='success'
 assert jobs['total_count']==1 and jobs['jobs'][0]['id']==143157592963 and jobs['jobs'][0]['conclusion']=='success'
 assert all(s['conclusion']=='success' for s in jobs['jobs'][0]['steps'])
 git_env=dict(os.environ,GIT_NO_REPLACE_OBJECTS='1')
 git=lambda *a:subprocess.check_output(['git','-C',str(repo),*a],env=git_env)
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  assert z.testzip() is None and len(z.infolist())==47 and len(set(z.namelist()))==47
  members=[dict(name=i.filename,bytes=i.file_size,sha256=sha(z.read(i))) for i in z.infolist()]
  read=lambda n:json.loads(z.read(Q+n))
  before=read('identities-before.json'); assert before==read('identities-after.json') and len(before)==6257
  inv=read('invocation.json');res=read('result.json');stored=read('phase-readback.json')
  assert inv['product_revision']==P and inv['observer_revision']==O and inv['cwd']==ROOT[:-1]
  assert inv['shadow_seconds']==60 and inv['command_seconds']==300 and inv['original_release_shadow_seconds']==10 and inv['run_count']==1 and inv['qualification'] is False
  env=inv['environment'];tmp=env['TMPDIR'];assert tmp.startswith('/tmp/nano-native-shadows-') and '/' not in tmp[len('/tmp/'):]
  assert inv['command']==[ROOT+'bin/nanoc_c',ROOT+'tests/selfhost_shadow_emitter.nano','-o',tmp+'/nanoc_c']
  assert env['CC']=='gcc' and env['NANO_SHADOW_TIMEOUT_SECONDS']=='60' and env['NANO_SHADOW_PHASE_TRACE']=='1'
  assert all(env[n] is None for n in ['CFLAGS','LDFLAGS','NANO_BUILD_CACHE','NANO_SHADOW_TRACE','DEVELOPER_DIR','SDKROOT'])
  assert inv['host'][0]=='Linux' and inv['host'][4]=='x86_64'
  for r in [res,stored]:assert r['qualification'] is False and r['original_release_gate_passed'] is False
  assert res['exit_code']==0 and res['command_timeout'] is False and 0<res['elapsed_seconds']<300
  original=read('original-factory.json'); assert original['exit_code']==1 and original['guards_equal'] and original['factory_command_passed'] is False
  seed=sha(z.read('bin/nanoc_c')); assert seed==z.read(Q+'retained-seed.sha256').decode().strip()==original['inputs_before'][ROOT+'bin/nanoc_c']==before[ROOT+'bin/nanoc_c']
  failed=read('source-artifact.json'); assert failed['id']==15561561632 and failed['digest']=='sha256:e6d18f371224b2ffc4cbe636a0689a39a22b71b86ca4c7cf3b2c2e69cadfc776'
  failed_raw=failed_gcc.read_bytes()
  assert len(failed_raw)==84096563 and sha(failed_raw)=='e6d18f371224b2ffc4cbe636a0689a39a22b71b86ca4c7cf3b2c2e69cadfc776'
  assert failed['workflow_run']['id']==46787870582 and failed['workflow_run']['head_sha']==P
  with zipfile.ZipFile(io.BytesIO(failed_raw)) as previous:
   assert previous.testzip() is None and len(previous.infolist())==2053
   assert sha(previous.read('bin/nanoc_c'))==seed
   fp='.test_output/source-array-bounds-qualification/'
   assert json.loads(previous.read(fp+'original-factory.json'))==original
   assert 'I stopped shadow execution after 10 seconds.' in previous.read(fp+'original-factory.stderr').decode()
   assert original['ordinary_seconds']==10 and original['timeout_seconds']==300
   assert previous.read(fp+'source-tree.txt')==git('ls-tree','-r',P)
   providers={n:d for d,n in (line.split() for line in previous.read(fp+'providers.sha256').decode().splitlines())}
   assert providers['bin/nanoc_c']==seed
  # I compare all retained source guards to the pinned Git blobs in one read.
  tree={p:md.split()[2] for md,p in (r.split('\t',1) for r in git('ls-tree','-rz',P).decode().rstrip('\0').split('\0'))}
  selected={p[len(ROOT):]:digest for p,digest in before.items() if p.startswith(ROOT) and p[len(ROOT):] in tree}
  allowed=('docs/evidence/capture-complete-hosted-20261122/','docs/evidence/gas246-identified-x86-20261121/','docs/evidence/gas246-regression-20261121/')
  expected={n for n in tree if not n.startswith('docs/evidence/') or n.startswith(allowed)}
  assert set(selected)==expected and len(selected)==6240
  blobs=subprocess.check_output(['git','-C',str(repo),'cat-file','--batch'],input=''.join(tree[n]+'\n' for n in selected).encode(),env=git_env)
  stream=io.BytesIO(blobs)
  for name,digest in selected.items():
   header=stream.readline().split(); assert header[0].decode()==tree[name] and header[1]==b'blob'
   body=stream.read(int(header[2]));assert stream.read(1)==b'\n' and sha(body)==digest,name
   assert hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()==tree[name]
  assert stream.read()==b''
  for n in ['src/env.c','src/eval/value_journal.inc','src/main.c','src_nano/typecheck.nano','tests/selfhost_shadow_emitter.nano']:assert n in selected
  workflow=git('show',O+':.github/workflows/map-prefix-shadow-diagnostic.yml').decode()
  generated=workflow.split("cat > .test_output/shadow-completion-diagnostic/run.py <<'PY'\n",1)[1].split('\n          PY\n',1)[0]
  generated='\n'.join(line[10:] for line in generated.splitlines())+'\n'
  assert z.read(Q+'run.py')==generated.encode() and before[ROOT+Q+'run.py']==sha(generated.encode())
  assert set(git('diff','--name-only',P,O).decode().splitlines())==set(['.github/workflows/map-prefix-shadow-diagnostic.yml','docs/ROADMAP.md']+[n for n in git('ls-tree','-r','--name-only',O,'docs/evidence/map-prefix-deadline-1298-20261201/').decode().splitlines()])
  guarded_images=[]
  for n in z.namelist():
   if n.startswith(('bin/','lib/')):
    assert before[ROOT+n]==sha(z.read(n)),n
    if n.startswith('bin/'):
     b=z.read(n);assert b[:6]==b'\x7fELF\x02\x01' and int.from_bytes(b[18:20],'little')==62
    guarded_images.append(n)
  image=z.read(Q+'emitter');assert image[:6]==b'\x7fELF\x02\x01' and int.from_bytes(image[18:20],'little')==62 and sha(image)==res['output_sha256']
  capture=json.loads(z.read('.test_output/capture-assembler-ci/result.json'))
  assert sha(z.read('.test_output/capture-assembler-ci/selected-as'))==capture['selected_assembler']['sha256']=='7e9edb4b7fc0c7ce97fbcdd4ecb63e3eb1c1663e2452cd32ce0249110b253bf5'
  assert capture['settings_unchanged'] and capture['compiler_before']==capture['compiler_after']
  assert capture['capture_source_sha256']==selected['src/module_builder.c']
  # I retain tool hashes, but these five host executables are not in this ZIP.
  toolguards={p:d for p,d in before.items() if not p.startswith(ROOT)}
  assert set(toolguards)=={'/usr/bin/x86_64-linux-gnu-gcc-15','/usr/bin/x86_64-linux-gnu-as','/usr/bin/x86_64-linux-gnu-ld.bfd','/usr/bin/make','/usr/bin/python3.14'}
  assert all(re.fullmatch('[0-9a-f]{64}',d) for d in toolguards.values())
  assert toolguards[capture['compiler_after']['path']]==capture['compiler_after']['sha256']
  assert set(before)=={ROOT+n for n in selected}|{ROOT+n for n in guarded_images}|{ROOT+Q+'run.py'}|set(toolguards)
  stdout=z.read(Q+'command.stdout'); stderr=z.read(Q+'command.stderr').decode(); decoder=json.JSONDecoder();events=[];offset=0
  assert 'I stopped shadow execution' not in stderr
  while True:
   offset=stderr.find('{"event":"cseed-shadow-phase"',offset)
   if offset<0:break
   row,size=decoder.raw_decode(stderr[offset:]);events.append(row);offset+=size
  labels=['dispatch-start','report-start','report-returned','dispatch-returned','completion-written','flush-start','flush-end','supervisor-status']
  assert [r['phase'] for r in events]==labels
  sup=events[-1];assert sup['pid']==res['parent_pid']==stored['parent_pid'] and sup['child_pid']==stored['child_pid']
  assert all(e['pid']==sup['child_pid'] for e in events[:-1]) and all(e['clock_ok'] for e in events)
  assert all(sup[k] for k in ['reaped','completed','parent_start_clock_ok'])
  assert not sup['parent_timeout'] and not sup['clock_failure'] and sup['deadline_seconds']==60 and sup['exit_code']==sup['signal']==sup['wait_status']==0 and sup['wait_result']==sup['child_pid']
  assert events[0]['value']==60 and events[1]['value']==stored['selected_tests']==1139 and all(events[i]['value']==1 for i in [2,3,4])
  ns=lambda r:r['monotonic_seconds']*10**9+r['monotonic_nanoseconds']
  start=sup['parent_start_seconds']*10**9+sup['parent_start_nanoseconds']; times=[(ns(r)-start)/1e9 for r in events]; assert times==sorted(times)
  assert dict(zip(labels,times))==stored['times_from_parent_start_seconds'] and stored['aggregate_success']
  intervals=[dict(start=a['phase'],end=b['phase'],seconds=(ns(b)-ns(a))/1e9) for a,b in zip(events,events[1:])]
  admission={n:read('admission-'+n+'.json') for n in ['before-capture','before-support']}
  for a in admission.values():
   assert a['cpus']>0 and a['memory']['MemAvailable']/a['memory']['MemTotal']>=.10
   assert all(d['free']>=20*1024**3 and d['free']/d['total']>=.10 for d in a['disks'])
  assert all(d['free']>=20*1024**3 and d['free']/d['total']>=.10 for d in read('storage.json'))
  assert re.search(r'Ran 8 tests in [^\n]+\n\nOK(?:\n|$)',z.read('.test_output/capture-assembler-checks/controls.log').decode())
  return dict(run=run['id'],artifact=meta['id'],artifact_bytes=len(raw),artifact_sha256=D,members=len(members),guarded_inputs=len(before),git_source_guards=len(selected),guarded_images=guarded_images,host_tool_guards=toolguards,host_tool_bytes_in_archive=False,seed_sha256=seed,selected_tests=1139,times_from_parent_start_seconds=dict(zip(labels,times)),observed_intervals_seconds=intervals,command_elapsed_seconds=res['elapsed_seconds'],completion_after_original_deadline=times[4]>10,cache_root=ROOT+'obj/module_cache',cache_before_files=len(read('cache-before.json')),cache_after_files=len(read('cache-after.json')),qualification=False,original_release_gate_passed=False,member_index=members)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);ap.add_argument('--failed-gcc',type=Path,required=True);ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 out=verify(a.directory,a.repo,a.failed_gcc);a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['member_index','host_tool_guards','guarded_images']},indent=2))
