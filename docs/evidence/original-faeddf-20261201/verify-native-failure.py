"""I verify retained native failure components without accepting the native gate."""
from pathlib import Path
import argparse,hashlib,json,re,subprocess,zipfile,struct,ast
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--label',choices=['linux-bootstrap','linux-cache','darwin-bootstrap','darwin-cache'],required=True);p.add_argument('--artifact-id',type=int,required=True);p.add_argument('--kind',choices=['bootstrap','cache'],required=True);p.add_argument('--platform',choices=['linux','darwin'],required=True);args=p.parse_args();base=args.root;assert args.label==args.platform+'-'+args.kind;assert args.kind=='bootstrap'
RUN=46575133287
REV='faeddf3e1baa6804102c7fce94421ad8d021808c';FROZEN='6e09c07a9f1651294e4669282cdc17ee14126775';sha=lambda v:hashlib.sha256(v).hexdigest()
def stream_hash(stream):
 h=hashlib.sha256()
 for block in iter(lambda:stream.read(2*1024*1024),b''):h.update(block)
 return h.hexdigest()
with subprocess.Popen(['git','ls-tree','-r',REV],cwd=args.repo,stdout=subprocess.PIPE) as proc:
 tree_sha=stream_hash(proc.stdout);assert proc.wait()==0
for name in ['tests/test_native_shadows.py','tests/test_shadow_runner.py','tests/test_make_timeouts.py','tests/test_native_shadow_only_entry.py','tests/test_native_shadow_helpers.py','tests/test_native_shadow_emitter.py']:
 assert subprocess.check_output(['git','show',FROZEN+':'+name],cwd=args.repo)==subprocess.check_output(['git','show',REV+':'+name],cwd=args.repo),name
assert subprocess.check_output(['git','diff','--name-status','4b0d1daf6a387ce8bfb1dd855e648ec0cf4f2e29',REV,'--','tests'],cwd=args.repo).decode()=='A\ttests/test_journal_resource_storage.c\n'
def native_arch(binary,kind):
 if args.platform=='linux':
  assert binary[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',binary,18)[0]==62
  assert struct.unpack_from('<H',binary,16)[0] in ({1} if kind=='object' else {3} if kind=='library' else {2,3})
  return 'ELF64 x86-64'
 assert binary[:4]==bytes.fromhex('cffaedfe') and struct.unpack_from('<I',binary,4)[0]==0x0100000c
 assert struct.unpack_from('<I',binary,12)[0] in ({1} if kind=='object' else {6,8} if kind=='library' else {2})
 return 'Mach-O64 ARM64'
metadata=json.loads((base/'artifacts.json').read_text())['artifacts'];reports=[]
for label,artifact_id,kind in [(args.label,args.artifact_id,args.kind)]:
 artifact=next(a for a in metadata if a['id']==artifact_id);path=base/(label+'.zip');job=json.loads((base/(label+'.job.json')).read_text());assert job['head_sha']==REV and job['conclusion']=='failure'
 os_name='ubuntu-latest' if args.platform=='linux' else 'xcode-27'
 assert artifact['workflow_run']['id']==RUN and artifact['workflow_run']['head_sha']==REV and artifact['expired'] is False
 assert artifact['name']==f'c-repair-original-{os_name}-{kind}-{REV}'
 assert job['id']=={'linux-bootstrap':142395608928,'darwin-bootstrap':142395609216,'darwin-cache':142395609237,'linux-cache':142395609606}[args.label]
 assert job['run_id']==RUN and job['status']=='completed' and job['name']==f'C repair original gates ({os_name}, {kind})'
 assert next(step for step in job['steps'] if step['name']=='Verify source and selected tool guards')['conclusion']=='success'
 assert next(step for step in job['steps'] if step['name']=='Require a hosted worker before provisioning')['conclusion']=='success'
 assert next(step for step in job['steps'] if step['name']=='Execute the original bootstrap with its default limits')['conclusion']=='success'
 assert next(step for step in job['steps'] if step['name']=='Execute the original native compiler and emitter suites')['conclusion']=='failure'
 with path.open('rb') as f:digest=stream_hash(f)
 assert path.stat().st_size==artifact['size_in_bytes'] and 'sha256:'+digest==artifact['digest']
 with zipfile.ZipFile(path) as z:
  names=z.namelist();assert len(names)==len(set(names));assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names);assert z.testzip() is None
  markers=[n for n in names if n.endswith('/.test_output/c-repair-original-gates/revision.txt')];assert len(markers)==1;prefix=markers[0][:-len('.test_output/c-repair-original-gates/revision.txt')];guard=prefix+'.test_output/c-repair-original-gates/'
  read=lambda n:z.read(prefix+n);load=lambda n:json.loads(read(n));assert z.read(guard+'revision.txt').decode().strip()==REV
  with z.open(guard+'source-tree.txt') as stream:assert stream_hash(stream)==tree_sha
  for category in ['tools','images']:
   before=json.loads(z.read(guard+category+'-before.json'));after=json.loads(z.read(guard+category+'-after.json'));assert before==after
   for i,(name,expected) in enumerate(sorted(before.items())):
    member=prefix+'bin/'+name if category=='images' else guard+'selected-tools/'+str(i)+'-'+Path(name).name
    assert sha(z.read(member))==expected,(label,category,name)
  image_names=set(json.loads(z.read(guard+'images-before.json')))
  required={'nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o'}
  assert required <= image_names <= required | {'nano_as_capture.so'}
  architectures={}
  for name in sorted(image_names):
   binary=read('bin/'+name)
   architectures[name]=native_arch(binary,'object' if name.endswith('.o') else 'library' if name.endswith('.so') else 'executable')
  regression=z.read(guard+'string-binding-regression.log').decode()
  for marker in ['I passed 17 paired depth cases and output boundaries.','I passed 14 private-profile depth and fixture controls.','I passed 9 transient verifier allocation positions and recovery.']:
   assert marker in regression,(label,marker)
  split_labels=['empty','plain tail','newline boundaries','multi-byte delimiter','CRLF','UTF8 segments','empty-delimiter bytes','empty input and delimiter','nonoverlapping matches']
  for label_name in split_labels:
   assert 'I retained '+label_name+' across input and frame retirement.' in regression,label_name
  gc_rows=[json.loads(line) for line in regression.splitlines() if line.startswith('{"owners":')]
  assert len(gc_rows)==12 and [r['owners'] for r in gc_rows]==[16,64,256,1024,4096,16]*2
  assert all(r['within_budget'] and r['maximum_bucket']<r['bucket_budget']==r['owners']*8 for r in gc_rows)
  for count in [15,16,17,31]:assert regression.count(f'I preserved both essential allocation failures around a {count}-owner boundary.')==2
  assert regression.count('I retained registry membership, payloads, logical accounting, release and reinitialization within my working-set budget.')==2
  assert regression.count('I passed header/registry refusal, three constructor families, retries, finalizers and reinitialization.')==3
  assert all(text not in regression for text in ['ERROR: AddressSanitizer','ERROR: LeakSanitizer','runtime error:'])
  for name in ['tests/test_gc_allocation_failure.c','tests/test_gc_struct.c','src/runtime/gc.h']:
   assert subprocess.check_output(['git','show','c8bd5c821ac6361e6bbdef2d1750721bfaa2ba22:'+name],cwd=args.repo)==subprocess.check_output(['git','show',REV+':'+name],cwd=args.repo)
  report={'cohort':label,'revision':REV,'job_success':False,'observed_native_emitter_failure':True,'zip_bytes':path.stat().st_size,'zip_sha256':digest,'zip_members':len(names),'source_tree_sha256':tree_sha,'source_tool_image_guards_verified':True,'direct_split_lifetime_cases':len(split_labels),'whole_release':False,'gc_working_set_epochs':len(gc_rows),'gc_growth_boundary_reports':sum(regression.count(f'I preserved both essential allocation failures around a {boundary}-owner boundary.') for boundary in [15,16,17,31]),'original_gc_sources_unchanged':True}
  report['producer_script_sha256']=sha(Path(__file__).read_bytes());report['artifact_id']=artifact['id'];report['job_id']=job['id'];report['run_id']=RUN
  metadata_bytes=(base/'artifacts.json').read_bytes();metadata_digest=sha(metadata_bytes);snapshot=base/('metadata-artifacts-'+metadata_digest[:16]+'.json')
  if snapshot.exists():assert snapshot.read_bytes()==metadata_bytes
  else:snapshot.write_bytes(metadata_bytes)
  report['metadata_inputs']={'artifact_snapshot':snapshot.name,'artifact_snapshot_sha256':metadata_digest,'job_snapshot':label+'.job.json','job_snapshot_sha256':sha((base/(label+'.job.json')).read_bytes())}
  if kind=='bootstrap':
   emitter_ast=ast.parse(subprocess.check_output(['git','show',REV+':tests/test_native_shadow_emitter.py'],cwd=args.repo))
   emitter_class=next(c for c in emitter_ast.body if isinstance(c,ast.ClassDef) and c.name=='NativeShadowEmitter')
   declared_emitter_methods=sum(isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef)) and f.name.startswith('test_') for f in emitter_class.body);assert declared_emitter_methods==12
   q=load('bin/nanoc_bootstrap.json');assert q['phase']=='stage2' and q['raw_stage1_stage2_equal'];assert q['stage_timeout_seconds']==1800 and q['shadow_timeout_seconds']==30
   labels=['seed','seed-verify','stage1','stage1-verify','stage1-translate','stage1-native','stage1-hello-compile','stage1-hello-execute','stage2','stage2-verify','stage2-translate','stage2-native','stage2-hello-compile','stage2-hello-execute','seed-final-verify','stage1-final-verify','stage2-final-verify']
   assert [s['label'] for s in q['steps']]==labels and all(s['exit_code']==0 and s['elapsed_seconds']<1800 for s in q['steps'])
   def retained(absolute):
    rel=Path(absolute).relative_to(q['root']);assert '..' not in rel.parts;return prefix+str(rel)
   for step in q['steps']:assert sha(z.read(retained(step['log'])))==step['log_sha256'],step['label']
   for name,expected in q['artifacts'].items():assert sha(read('bin/'+name))==expected,name
   for name,expected in q['tools'].items():assert sha(read('bin/'+name))==expected,name
   for name,expected in q['hosts'].items():assert sha(z.read(retained(name)))==expected,name
   assert len(q['hosts'])==6 and read('bin/nanoc_stage1.nvm')==read('bin/nanoc_stage2.nvm');assert sha(read('bin/nanoc'))==q['artifacts']['nanoc_stage2']
   assert re.search(r'^✅ bin/nanoc succeeded with bin/nanoc_c removed$',z.read(guard+'bootstrap.log').decode(),re.M)
   assert subprocess.check_output(['git','show','4b0d1daf6a387ce8bfb1dd855e648ec0cf4f2e29:scripts/verify_no_nanoc_c.sh'],cwd=args.repo)==subprocess.check_output(['git','show',REV+':scripts/verify_no_nanoc_c.sh'],cwd=args.repo)
   report['native_architecture']=native_arch(read('bin/nanoc_stage2'),'executable')
   native_arch(read('bin/nanoc_stage1'),'executable')
   assert set(q['tools'])<=image_names
   report['actual_host_library_architectures']={name:native_arch(z.read(retained(name)),'library') for name in q['hosts']}
   source_names=list(q['sources']);assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\n' not in n for n in source_names)
   request=''.join(REV+':'+n+'\n' for n in source_names).encode();data=subprocess.check_output(['git','cat-file','--batch'],cwd=args.repo,input=request);offset=0;generated=[]
   for name in source_names:
    end=data.index(b'\n',offset);header=data[offset:end].split()
    if len(header)==2 and header[-1]==b'missing':generated.append(name);blob=read(name);offset=end+1
    else:
     assert len(header)==3;size=int(header[-1]);blob=data[end+1:end+1+size];offset=end+size+2
    assert sha(blob)==q['sources'][name],name
   assert offset==len(data) and generated==['modules/index.json']
   log=z.read(guard+'native-suites.log').decode()
   assert re.search(r'^Ran 36 tests in [^\n]+\n\nOK(?:\n|$)',log,re.M)
   assert re.search(r'^Ran 0 tests in [^\n]+\n\nFAILED \(errors=1\)',log,re.M)
   assert 'ERROR: setUpClass (__main__.NativeShadowEmitter)' in log
   assert 'I stopped shadow execution after 10 seconds.' in log and 'nanoc_c exited 1:' in log
   diagnostic=json.loads(z.read(guard+'emitter-setup-diagnostic.json'))
   assert diagnostic['exit_code']==1 and diagnostic['command_timeout'] is False and diagnostic['shadow_seconds']==10 and diagnostic['qualification'] is False
   events=[json.loads(line) for line in z.read(guard+'emitter-setup-diagnostic.stderr').decode().splitlines() if line.startswith('{')]
   starts=[r for r in events if r.get('event')=='shadow-start'];complete=[r for r in events if r.get('event')=='shadow-complete']
   assert len(starts)==len(complete)==1139 and all(r['failures']==0 for r in complete)
   identity=lambda r:(r['name'],r['source'],r['line'])
   assert list(map(identity,starts))==list(map(identity,complete))
   phases=[r for r in events if r.get('event')=='cseed-shadow-phase']
   assert [r['phase'] for r in phases]==['dispatch-start','report-start','report-returned','supervisor-status']
   assert all(r['clock_ok'] for r in phases) and phases[1]['value']==1139
   supervisor=phases[-1];assert supervisor['parent_timeout'] and supervisor['reaped'] and not supervisor['completed'] and supervisor['deadline_seconds']==10 and supervisor['signal'] in [9,14]
   assert all(r['pid']==supervisor['child_pid'] for r in phases[:-1])
   start_ns=supervisor['parent_start_seconds']*1000000000+supervisor['parent_start_nanoseconds']
   report_ns=phases[2]['monotonic_seconds']*1000000000+phases[2]['monotonic_nanoseconds']
   report['failure_only_diagnostic']={'shadow_complete_events':1139,'all_zero_failures':True,'ordered_start_complete_pairs':True,'parent_start_to_report_returned_seconds':(report_ns-start_ns)/1e9,'report_return_value':phases[2]['value'],'report_file_proven':False,'supervisor':supervisor,'invocation':diagnostic}
   method_counts=[int(x) for x in re.findall(r'^Ran (\d+) tests? in ',log,re.M)];assert method_counts==[36,0]
   report.update(bootstrap_steps=len(q['steps']),raw_module_equal=True,raw_module_sha256=q['artifacts']['nanoc_stage1.nvm'],installed_image_matches_stage2=True,no_c_seed_probe=True,host_libraries=6,all_recorded_source_bytes_verified=True,git_source_files=len(source_names)-1,retained_generated_sources=generated,native_methods=method_counts[0],emitter_methods=method_counts[1],declared_emitter_methods=declared_emitter_methods,full_original_native_gate_passed=False,original_bootstrap_component_passed=True)
  assert next(step for step in job['steps'] if step['name']=='Check compiler line boundaries and native length work')['conclusion']=='skipped'
  report['line_splitting_methods']=0
  report['actual_selected_architectures']=architectures
  report['original_tests_unchanged_except_added_storage_regression']=True
  members={}
  for member in z.infolist():
   if member.is_dir():continue
   with z.open(member) as stream:member_digest=stream_hash(stream)
   members[member.filename]={'bytes':member.file_size,'sha256':member_digest}
  manifest=base/(args.label+'-members.json');manifest.write_text(json.dumps(members,indent=2)+'\n')
  report['member_manifest_sha256']=sha(manifest.read_bytes())
  reports.append(report)
(base/('verified-'+args.label+'-failure.json')).write_text(json.dumps(reports,indent=2)+'\n')
for report in reports:print(json.dumps({k:v for k,v in report.items() if k not in ['source_tree_sha256','raw_module_sha256','retained_generated_sources']}))
