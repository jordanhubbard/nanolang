from pathlib import Path
import zipfile,json,hashlib,subprocess,yaml
q=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/shadow60-darwin-hosted-1298-20261201');w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');product='5be26e7477bbca021c9d37b459a835bf267773c5';controller='4bdb11277970b744398ed5cfd7f49116c8996ae4';runid=46659348454;sha=lambda b:hashlib.sha256(b).hexdigest()
run=json.loads((q/'run.json').read_text());assert (run['id'],run['head_sha'],run['event'],run['status'],run['conclusion'])==(runid,controller,'push','completed','success')
a=json.loads((q/'artifacts.json').read_text())['artifacts'];assert len(a)==1;a=a[0];data=(q/'diagnostic.zip').read_bytes();assert len(data)==a['size_in_bytes'] and a['digest']=='sha256:'+sha(data);assert a['workflow_run']['id']==runid and a['workflow_run']['head_sha']==controller and not a['expired']
workflow=yaml.safe_load(subprocess.check_output(['git','show',controller+':.github/workflows/shadow-completion-diagnostic.yml'],cwd=w));step=next(s for s in workflow['jobs']['diagnostic']['steps'] if s.get('name','').startswith('Observe one'));expected_script=step['run'].split("<<'PY'\n",1)[1].split('\nPY',1)[0]+'\n'
tree={}
for entry in subprocess.check_output(['git','ls-tree','-rz',product],cwd=w).split(b'\0'):
 if entry:
  meta,name=entry.split(b'\t',1);mode,kind,oid=meta.split();tree[name.decode()]=(mode,oid)
expected_sources={n for n,(mode,oid) in tree.items() if mode in [b'100644',b'100755'] and not n.startswith('docs/evidence/')}
proc=subprocess.Popen(['git','cat-file','--batch'],cwd=w,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def blob(name):
 assert '\n' not in name;proc.stdin.write((product+':'+name+'\n').encode());proc.stdin.flush();header=proc.stdout.readline().split();assert len(header)==3 and header[1]==b'blob';raw=proc.stdout.read(int(header[2]));assert proc.stdout.read(1)==b'\n';return raw
try:
 with zipfile.ZipFile(q/'diagnostic.zip') as z:
  names=z.namelist();assert len(names)==len(set(names))==20 and z.testzip() is None
  prefix=next(n[:-len('phase-readback.json')] for n in names if n.endswith('/phase-readback.json'));read=lambda n:z.read(prefix+n);load=lambda n:json.loads(read(n))
  assert read('run.py')==expected_script.encode()
  invocation=load('invocation.json');status=load('result.json');reported=load('phase-readback.json');before=load('identities-before.json');assert before==load('identities-after.json')
  assert invocation['product_revision']==product and invocation['observer_revision']==controller and invocation['run_count']==1 and invocation['shadow_seconds']==60 and invocation['command_seconds']==300 and invocation['original_release_shadow_seconds']==10 and invocation['qualification'] is False
  command=invocation['command'];root=invocation['cwd'].rstrip('/')+'/';assert command[:3]==[root+'bin/nanoc_c',root+'tests/selfhost_shadow_emitter.nano','-o'];assert str(Path(command[3]).parent)==invocation['environment']['TMPDIR'];assert Path(command[3]).parent.name.startswith('nano-native-shadows-')
  assert invocation['environment']['NANO_SHADOW_TIMEOUT_SECONDS']=='60' and invocation['environment']['NANO_SHADOW_PHASE_TRACE']=='1' and invocation['environment']['NANO_SHADOW_TRACE'] is None
  actual_sources={n[len(root):] for n in before if n.startswith(root) and n[len(root):] in tree};assert actual_sources==expected_sources,(len(actual_sources),len(expected_sources),sorted(expected_sources-actual_sources)[:5])
  for n in sorted(actual_sources):assert before[root+n]==sha(blob(n)),n
  binary_names=['bin/nanoc_c','bin/nano_virt','bin/nano_vm','bin/nvm2c','bin/nanoisa','bin/nano_aot_runtime.o'];images={}
  for n in binary_names:
   b=z.read(n);assert before[root+n]==sha(b);assert b[:4]==bytes.fromhex('cffaedfe') and int.from_bytes(b[4:8],'little')==0x0100000c
   assert int.from_bytes(b[12:16],'little')==(1 if n.endswith('.o') else 2);images[n]={'bytes':len(b),'sha256':sha(b),'architecture':'Mach-O64 ARM64'}
  assert before[root+'.test_output/shadow-completion-diagnostic/run.py']==sha(read('run.py'))
  outside={n:h for n,h in before.items() if not (n.startswith(root) and (n[len(root):] in actual_sources or n[len(root):] in binary_names or n[len(root):]=='.test_output/shadow-completion-diagnostic/run.py'))};assert len(outside)==5
  disks=load('storage.json');assert len(disks)==3 and all(d['free']>=20*1024**3 and d['free']/d['total']>=.10 for d in disks)
  assert status['exit_code']==0 and status['command_timeout'] is False and status['qualification'] is False and status['original_release_gate_passed'] is False
  assert status['elapsed_seconds']<300;image=read('emitter');assert sha(image)==status['output_sha256'] and image[:4]==bytes.fromhex('cffaedfe') and int.from_bytes(image[4:8],'little')==0x0100000c and int.from_bytes(image[12:16],'little')==2
  stderr=read('command.stderr').decode();events=[];offset=0;decoder=json.JSONDecoder()
  while True:
   offset=stderr.find('{"event":"cseed-shadow-phase"',offset)
   if offset<0:break
   row,size=decoder.raw_decode(stderr[offset:]);events.append(row);offset+=size
  labels=['dispatch-start','report-start','report-returned','dispatch-returned','completion-written','flush-start','flush-end','supervisor-status'];assert [r['phase'] for r in events]==labels;s=events[-1]
  assert s['pid']==status['parent_pid'] and s['parent_start_clock_ok'] and all(r['clock_ok'] for r in events) and all(r['pid']==s['child_pid'] for r in events[:-1]);assert s['reaped'] and s['completed'] and not s['parent_timeout'] and not s['clock_failure'] and s['deadline_seconds']==60 and s['signal']==s['exit_code']==0
  assert events[0]['value']==60 and events[1]['value']==1139 and all(events[i]['value']==1 for i in [2,3,4])
  ns=lambda r:r['monotonic_seconds']*10**9+r['monotonic_nanoseconds'];start=s['parent_start_seconds']*10**9+s['parent_start_nanoseconds'];times={r['phase']:(ns(r)-start)/1e9 for r in events};assert list(times.values())==sorted(times.values()) and times==reported['times_from_parent_start_seconds'];assert reported['parent_pid']==s['pid'] and reported['child_pid']==s['child_pid'] and reported['selected_tests']==1139 and reported['aggregate_success'] and not reported['qualification'] and not reported['original_release_gate_passed']
  members={n:{'bytes':len(b:=z.read(n)),'sha256':sha(b)} for n in names};cache_before=load('cache-before.json');cache_after=load('cache-after.json')
  result={'product_revision':product,'controller_revision':controller,'run':runid,'archive_bytes':len(data),'archive_sha256':sha(data),'members':members,'canonical_git_inputs':len(actual_sources),'all_recorded_identities':len(before),'actual_images':images,'external_tool_hashes_reported_stable_without_retained_tool_bytes':outside,'selected_tests':1139,'aggregate_success':True,'times_from_parent_start_seconds':times,'post_report_to_dispatch_return_seconds':(ns(events[3])-ns(events[2]))/1e9,'whole_command_seconds':status['elapsed_seconds'],'cache_files_before':len(cache_before),'cache_files_after':len(cache_after),'output_sha256':status['output_sha256'],'qualification':False,'original_release_gate_passed':False,'paired_speedup':False,'hermetic_sdk_claim':False}
  (q/'verified.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['members','actual_images','external_tool_hashes_reported_stable_without_retained_tool_bytes']}))
finally:
 proc.stdin.close();proc.wait()
