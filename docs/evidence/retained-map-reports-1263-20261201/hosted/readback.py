"""I verify retained reports and adjacent evidence without executing images."""
from pathlib import Path
import argparse,ast,collections,gzip,hashlib,json,re,subprocess,zipfile
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--artifacts',type=Path,required=True);parser.add_argument('--evidence',type=Path,default=Path(__file__).resolve().parent);parser.add_argument('--output',type=Path);args=parser.parse_args();q=args.artifacts;repo=args.repo
def captured(name):
 p=args.evidence/name
 return p.read_bytes() if p.exists() else gzip.decompress(Path(str(p)+'.gz').read_bytes())
source='a1cd7b6631deb2bd32d3f30eedf5d782b03ff341';sha=lambda raw:hashlib.sha256(raw).hexdigest();blob=lambda p:subprocess.check_output(['git','show',source+':'+p],cwd=repo);tree=subprocess.check_output(['git','ls-tree','-r',source],cwd=repo);corpus_raw=blob('tests/typecheck_scope_copy_cases.json');assert corpus_raw==subprocess.check_output(['git','show','8fa1025477ca2b7db9266f1019b7192de20175d1:tests/typecheck_scope_copy_cases.json'],cwd=repo);corpus=json.loads(corpus_raw)['cases'];assert len(corpus)==24;module_sha='a094d39de11b0351b5cfe8e416abb41550e8f9e8d8520ab5c5b795c52e436ae8';root='/home/runner/work/nanolang/nanolang/'
mods=['test_scalar_map_aot','test_map_scalar_runtime','test_native_map_key_storage','test_native_map_lifetimes','test_native_map_byte_debt','test_native_collection_debt','test_native_optional_array_reads','test_native_absent_map_keys'];trees={m:ast.parse(blob('tests/'+m+'.py')) for m in mods};classes={}
for m,t in trees.items():
 for c in t.body:
  if isinstance(c,ast.ClassDef):classes[('tests.'+m,c.name)]=[(c.name,n.name) for n in c.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')]
expected=collections.Counter()
for m,t in trees.items():
 for (mod,cls),names in classes.items():
  if mod=='tests.'+m:
   for cl,n in names:expected[(mod,cl,n)]+=1
 for node in t.body:
  if isinstance(node,ast.ImportFrom):
   target=('tests.' if node.level else '')+(node.module or '')
   for alias in node.names:
    for cl,n in classes.get((target,alias.name),[]):expected[(target,cl,n)]+=1
assert sum(expected.values())==44 and len(expected)==37

def elf(data):
 assert data[:6]==b'\x7fELF\x02\x01' and int.from_bytes(data[18:20],'little')==62
 assert int.from_bytes(data[16:18],'little') in (1,2,3)

def admission(data):
 assert all(r['free']>=20*1024**3 and r['free']/r['total']>=.10 for r in data['disks']);m=data['memory'];assert m['MemAvailable']/m['MemTotal']>.10

run=json.loads(captured('run-identity.json'));assert run['id']==46760423629 and run['head_sha']==source and run['status']=='completed' and run['conclusion']=='success' and run['run_attempt']==1
artifacts=json.loads(captured('artifacts-terminal.json'))['artifacts'];assert {a['id'] for a in artifacts}=={15548266990,15547568126,15547012975,15546059688}
results=[]
for a in artifacts:
 archive=q/(str(a['id'])+'.zip');raw=archive.read_bytes();assert len(raw)==a['size_in_bytes'] and 'sha256:'+sha(raw)==a['digest'];assert a['workflow_run']['id']==run['id'] and a['workflow_run']['head_sha']==source
 with zipfile.ZipFile(archive) as z:
  expected_members=json.loads(captured(str(a['id'])+'-members.json'));assert {n:sha(z.read(n)) for n in z.namelist() if not n.endswith('/')}==expected_members

  names=set(z.namelist());late=a['name'].startswith('late-map-key-');prefix='.test_output/'+('late-map-key-qualification/' if late else 'scalar-map-aot/');compiler='clang' if '-clang-' in a['name'] else 'gcc';assert z.read(prefix+'revision.txt').decode().strip()==source and z.read(prefix+'source-tree.txt')==tree
  provider_count=0
  for line in z.read(prefix+'providers.sha256').decode().splitlines():
   h,n=line.split(None,1);data=z.read(n.strip());assert sha(data)==h;elf(data);provider_count+=1
  assert provider_count==3 and z.read(prefix+'providers-after.log').decode().count(': OK')==3
  workers=[n for n in names if n.startswith(prefix) and n.endswith('worker.json')]
  for n in workers:admission(json.loads(z.read(n)))
  assert len(workers)==(2 if late else 1)
  products=[]
  for n in names:
   if n.endswith('/'):continue
   with z.open(n) as f:head=f.read(20)
   if head.startswith(b'\x7fELF'):
    elf(head)
    if not n.startswith('bin/'):products.append(n)
  result={'artifact':a['id'],'compiler':compiler,'source_tree_exact':True,'providers_verified':provider_count,'retained_elf_products':len(products),'resource_snapshots':len(workers),'release_accepted':False}
  if late:
   state_path=next(n for n in names if n.endswith('/state.json'));base=state_path[:-len('state.json')];d=json.loads(z.read(state_path));assert d['phase']=='terminal' and d['input_guards_equal'] and d['module_guard_equal'] and d['vm_entry_passed'] and d['component_accepted'] and d['retained_module_24_reports_accepted'];assert not d['full24_report_qualification'] and not d['release_accepted'];assert d['inputs_before']==d['inputs_after'];assert d['module_sha256']==module_sha and sha(z.read(base+'symbol-prefix.nvm'))==module_sha
   guarded=0;external=[]
   for path,h in d['inputs_before'].items():
    if path.startswith(root):
     relative=path[len(root):];assert sha(z.read(relative) if relative in names else blob(relative))==h;guarded+=1
    else:external.append(path)
   assert len(external)==1 and len(d['inputs_before'])==11
   labels=['verify','vm-entry',*[f'vm-case-{i}' for i in range(24)],'translate']
   for profile in ('ordinary','sanitized'):labels.extend([profile+'-compile',profile+'-entry',*[f'{profile}-case-{i}' for i in range(24)]])
   assert [r['label'] for r in d['commands']]==labels and len(labels)==79
   rows={r['label']:r for r in d['commands']}
   for label,r in rows.items():
    assert r['exit_code']==0 and 'exception' not in r and not r.get('timed_out');budget=600 if label in ('translate','ordinary-compile','sanitized-compile') else 60;assert r['timeout_seconds']==r['original_timeout_seconds']==budget
    stdout=z.read(base+label+'.stdout');stderr=z.read(base+label+'.stderr')
    if label.endswith('-entry') or '-case-' in label:assert stderr==b''
    if label.endswith('-entry'):assert stdout==b'SCOPE-COPY-OK\n'
   assert sha(z.read(base+'symbol-prefix.c'))==d['generated_c_sha256'] and len(z.read(base+'symbol-prefix.c'))>1000000
   for profile in ('ordinary','sanitized'):
    p=d['profiles'][profile];assert p['entry_passed'];data=z.read(base+'symbol-prefix-'+profile);assert sha(data)==p['image_sha256'];elf(data);argv=rows[profile+'-compile']['argv'];assert all(f in argv for f in ('-std=c11','-O1','-g','-Wall','-Wextra','-Werror'));assert rows[profile+'-compile']['native_build']
    if profile=='sanitized':assert all(f in argv for f in ('-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer'));assert b'__asan_init' in data and b'__ubsan_handle_' in data
   for profile in ('vm','ordinary','sanitized'):
    reports=d['reports'][profile];assert [r['name'] for r in reports]==[c['name'] for c in corpus]
    for i,(r,c) in enumerate(zip(reports,corpus)):
     raw=bytes.fromhex(c['source_hex']);out=c['expected'].encode();assert z.read(base+f'case-{i}.input')==raw and z.read(base+f'{profile}-case-{i}.stdout')==out;assert r['input_sha256']==sha(raw) and r['expected_sha256']==r['actual_sha256']==sha(out)
   log=z.read(prefix+'late-map-key.log').decode();assert re.search(r'Ran 2 tests in [0-9.]+s\s+OK\s*$',log)
   result.update(commands=79,report_comparisons=72,guarded_archive_or_git_inputs=guarded,external_compiler_guard_reported_only=len(external),native_profiles=['ordinary','sanitized'],full_five_route_accepted=False)
  else:
   log=z.read(prefix+'tests.log').decode();assert len(re.findall(r'^Ran 44 tests in ',log,re.M))==1 and re.search(r'^OK$',log,re.M);seen=collections.Counter()
   for name,mod,cls,method in re.findall(r'^(test_\w+) \((tests\.[^.]+)\.([^.()]+)\.(test_\w+)\) \.\.\.',log,re.M):assert name==method;seen[(mod,cls,method)]+=1
   assert seen==expected,(len(seen),sum(seen.values()),len(expected));cp=next(n for n in names if n.endswith('/commands.json'));base=cp[:-len('commands.json')];commands=json.loads(z.read(cp));inputs=json.loads(z.read(base+'inputs.json'));guards=json.loads(z.read(base+'guards.json'));assert guards['unchanged'] and guards['after']==inputs and not guards['release_accepted'];assert len(commands)==224
   for path,h in inputs.items():
    assert path.startswith(root);relative=path[len(root):];assert sha(z.read(relative) if relative in names else blob(relative))==h
   for i,r in enumerate(commands):
    assert (r['returncode']!=0 if r['expected'] is None else r['returncode']==r['expected']);assert r['limit_seconds'] in (60,600);stderr=z.read(base+str(i)+'.stderr');z.read(base+str(i)+'.stdout');assert b'ERROR: AddressSanitizer' not in stderr and b'runtime error:' not in stderr
   allocation=json.loads(z.read(next(n for n in names if n.endswith('/allocation-counts.json'))));assert allocation=={f'pair-{k}-{v}-{opt}':16+3*(k==5)+3*(v==5) for k in (1,5) for v in (1,5) for opt in ('O0','O2')}
   result.update(reported_test_executions=44,distinct_test_methods=37,repeated_optional_array_methods=7,absent_key_commands=224,guarded_absent_inputs=len(inputs),allocation_count_pairs=len(allocation),scope='I verify the full original reported selection, including seven imported optional-array methods executed twice; this is not44distinct methods.')
  results.append(result)
if args.output:args.output.write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results))
