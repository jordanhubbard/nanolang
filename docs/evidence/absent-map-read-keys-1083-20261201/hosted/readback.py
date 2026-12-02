"""I read my four frozen absent-key ZIPs without executing a retained product."""
from pathlib import Path
import argparse,gzip,hashlib,json,re,struct,subprocess,zipfile,collections
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--evidence',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
sha=lambda raw:hashlib.sha256(raw).hexdigest()
rev='d9ee0eff698bdb7795219c756e7c33ea07089216';run_id=46711462508
load=lambda n:json.loads((a.evidence/n).read_text())
run=load('absent-run.json');assert run['id']==run_id and run['head_sha']==rev and run['status']=='completed' and run['conclusion']=='success'
metadata=load('absent-artifacts.json')['artifacts'];expected={15525381279:('late-map-key','gcc'),15523885094:('scalar-map-aot','gcc'),15522848158:('scalar-map-aot','clang'),15521814311:('late-map-key','clang')}
assert set(x['id'] for x in metadata)==set(expected)
git=lambda name:subprocess.check_output(['git','-C',str(a.repo),'show',rev+':'+name])
tracked=set(subprocess.check_output(['git','-C',str(a.repo),'ls-tree','-rz','--name-only',rev]).decode().split('\0'))
tree=subprocess.check_output(['git','-C',str(a.repo),'ls-tree','-r',rev]);rows=[];a.output.mkdir(parents=True,exist_ok=True)
for artifact in metadata:
 ident=artifact['id'];kind,compiler=expected[ident];path=a.artifacts/(str(ident)+'.zip')
 assert artifact['name']==kind+'-'+compiler+'-'+rev and artifact['workflow_run']['id']==run_id and artifact['workflow_run']['head_sha']==rev and not artifact['expired']
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(2*1024*1024),b''):h.update(block)
 assert path.stat().st_size==artifact['size_in_bytes'] and 'sha256:'+h.hexdigest()==artifact['digest']
 with zipfile.ZipFile(path) as z:
  names=z.namelist();assert len(names)==len(set(names)) and all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names);assert z.testzip() is None
  members={}
  for m in z.infolist():
   if m.is_dir():continue
   hm=hashlib.sha256()
   with z.open(m) as stream:
    for block in iter(lambda:stream.read(2*1024*1024),b''):hm.update(block)
   members[m.filename]=dict(bytes=m.file_size,sha256=hm.hexdigest())
  (a.output/(str(ident)+'-members.json')).write_text(json.dumps(members,indent=2)+'\n')
  folder='.test_output/'+('late-map-key-qualification' if kind=='late-map-key' else 'scalar-map-aot')+'/'
  assert z.read(folder+'revision.txt').decode().strip()==rev and z.read(folder+'source-tree.txt')==tree
  providers={}
  for line in z.read(folder+'providers.sha256').decode().splitlines():
   digest,name=line.split();assert sha(z.read(name))==digest;raw=z.read(name);assert raw[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',raw,18)[0]==62;providers[name]=digest
  assert set(providers)=={'bin/nanoisa','bin/nano_vm','bin/nvm2c'}
  assert set(z.read(folder+'providers-after.log').decode().splitlines())=={name+': OK' for name in providers}
  row=dict(artifact=ident,name=artifact['name'],source=rev,bytes=path.stat().st_size,sha256=h.hexdigest(),members=len(members),providers=providers)
  root='/home/runner/work/nanolang/nanolang/'
  if kind=='late-map-key':
   states=[n for n in names if n.endswith('/state.json')];assert len(states)==1;s=json.loads(z.read(states[0]));base=states[0][:-len('state.json')]
   assert s['component_accepted'] and s['vm_entry_passed'] and s['input_guards_equal'] and s['inputs_before']==s['inputs_after'] and not s['full24_report_qualification'] and not s['release_accepted']
   assert len(s['commands'])==7 and [r['label'] for r in s['commands']]==['verify','vm-entry','translate','ordinary-compile','ordinary-entry','sanitized-compile','sanitized-entry']
   for c in s['commands']:
    assert c['exit_code']==0 and c['timeout_seconds']==c['original_timeout_seconds']==(600 if c['label'] in ['translate','ordinary-compile','sanitized-compile'] else 60)
   for label in ['vm-entry','ordinary-entry','sanitized-entry']:assert z.read(base+label+'.stdout')==b'SCOPE-COPY-OK\n' and z.read(base+label+'.stderr')==b''
   assert sha(z.read(base+'symbol-prefix.nvm'))==s['module_sha256']=='a094d39de11b0351b5cfe8e416abb41550e8f9e8d8520ab5c5b795c52e436ae8'
   assert sha(z.read(base+'symbol-prefix.c'))==s['generated_c_sha256']
   for profile in ['ordinary','sanitized']:
    binary=z.read(base+'symbol-prefix-'+profile);assert s['profiles'][profile]['entry_passed'] and sha(binary)==s['profiles'][profile]['image_sha256'];assert binary[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',binary,18)[0]==62
    if profile=='sanitized':assert b'__asan_init' in binary and b'__ubsan_handle' in binary
   assert s['compiler']==[compiler]
   assert compiler in z.read(folder+'compiler.txt').decode().splitlines()[0].lower()
   for name in ['bin/nano_vm','bin/nvm2c']:assert s['inputs_before'][root+name]==providers[name]
   absolute=root+base;module=absolute+'symbol-prefix.nvm';source=absolute+'symbol-prefix.c'
   flags=[compiler,'-std=c11','-O1','-g','-Wall','-Wextra','-Werror']
   specs={'verify':[root+'bin/nano_vm','--verify-only',module],
    'vm-entry':[root+'bin/nano_vm',module],
    'translate':[root+'bin/nvm2c',module,'-o',source],
    'ordinary-compile':[*flags,source,'-o',absolute+'symbol-prefix-ordinary','-lm'],
    'ordinary-entry':[absolute+'symbol-prefix-ordinary'],
    'sanitized-compile':[*flags,'-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer',source,'-o',absolute+'symbol-prefix-sanitized','-lm'],
    'sanitized-entry':[absolute+'symbol-prefix-sanitized']}
   for c in s['commands']:assert c['argv']==specs[c['label']]
   external=[]
   for name,expected_sha in s['inputs_before'].items():
    if name.startswith(root):
     relative=name[len(root):]
     if relative in tracked:assert sha(git(relative))==expected_sha
     else:assert relative in members
     if relative in members:assert members[relative]['sha256']==expected_sha
    else:external.append(name)
   row.update(seven_original_commands=True,external_tool_live_guards_only=external,full_five_routes_accepted=False)
  else:
   log=z.read(folder+'tests.log').decode();methods=re.findall(r'^(test_\S+ \([^\n]+?\))',log,re.M)
   assert len(methods)==44 and len(set(methods))==37 and re.search(r'^Ran 44 tests in [^\n]+\n\nOK(?:\n|$)',log,re.M)
   command_files=[n for n in names if n.endswith('/commands.json') and '/absent-map-keys/' in n];assert len(command_files)==1
   commands=json.loads(z.read(command_files[0]));assert len(commands)==224 and all(c['returncode']==c['expected'] and c['limit_seconds']==60 for c in commands)
   assert collections.Counter(c['expected'] for c in commands)=={0:174,70:44,-6:4,1:2}
   assert sha(json.dumps([c['expected'] for c in commands],separators=(',',':')).encode())=='12dc7352a72ead8782e30ee4b7e248b2455c4b227016030053456a3078adee27'
   assert compiler in z.read(folder+'compiler.txt').decode().splitlines()[0].lower()
   compile_commands=[c for c in commands if c['argv'][0] in ['gcc','clang']]
   assert compile_commands
   for c in compile_commands:
    argv=c['argv'];assert argv[:7]==[compiler,'-std=c11','-O1','-g','-Wall','-Wextra','-Werror']
    output=Path(argv[argv.index('-o')+1]);assert output.suffix in ['.normal','.san']
    if output.suffix=='.san':assert all(flag in argv for flag in ['-fsanitize=address,undefined','-fno-sanitize-recover=all'])
    else:assert '-fsanitize=address,undefined' not in argv
   for c in commands:
    exe=c['argv'][0];assert exe==compiler or exe in [root+n for n in providers] or exe.startswith(root+'.test_output/absent-map-keys/')

   base=command_files[0][:-len('commands.json')];before=json.loads(z.read(base+'inputs.json'));after=json.loads(z.read(base+'guards.json'));assert after['unchanged'] and not after['release_accepted'] and after['after']==before
   for name,value in providers.items():assert before[root+name]==value
   for name,expected_sha in before.items():
    assert name.startswith(root);relative=name[len(root):]
    if relative in tracked:assert sha(git(relative))==expected_sha
    else:assert relative in members
    if relative in members:assert members[relative]['sha256']==expected_sha
   counts=[n for n in names if n.endswith('/allocation-counts.json')];assert len(counts)==1;allocation=json.loads(z.read(counts[0]));assert allocation=={f'pair-{x}-{y}-{o}':16+3*(x==5)+3*(y==5) for x in [1,5] for y in [1,5] for o in ['O0','O2']}
   row.update(reported_executions=44,distinct_methods=37,original_repeats=7,absent_key_commands=224,allocation_count_pairs=8)
  workers=[n for n in names if n.endswith('.json') and 'worker' in Path(n).name]
  assert set(workers)=={folder+n for n in (['worker.json','late-worker.json'] if kind=='late-map-key' else ['worker.json'])}
  for name in workers:
   if name.endswith('.json'):
    worker=json.loads(z.read(name));assert worker['disks'];assert all(r['free']>=20*1024**3 and r['free']/r['total']>=.10 for r in worker['disks']);assert worker['memory']['MemAvailable']/worker['memory']['MemTotal']>.10
  row['verified']=True;rows.append(row)
(a.output/'readback.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
