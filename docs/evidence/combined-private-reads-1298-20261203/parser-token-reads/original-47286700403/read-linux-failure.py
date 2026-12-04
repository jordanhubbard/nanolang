from pathlib import Path
import ast,hashlib,json,os,re,stat,struct,subprocess,types,zipfile
repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');root=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/parser-original-run-47286700403')
os.environ['GIT_NO_REPLACE_OBJECTS']='1'
product='0f6dd5c800aae08255eb2723ff558d79ebb0ed82';run=47286700403;job_id=144884986560;artifact=15821100609
job=json.loads(subprocess.check_output(['gh','api',f'repos/jordanhubbard/nanolang/actions/jobs/{job_id}']));(root/'linux-bootstrap.job.json').write_text(json.dumps(job,indent=2)+'\n')
metadata,=[m for m in json.loads((root/'artifacts.json').read_bytes())['artifacts'] if m['id']==artifact];(root/'linux-bootstrap.artifact.json').write_text(json.dumps(metadata,indent=2)+'\n')
archive=root/(str(artifact)+'.zip');sha=lambda b:hashlib.sha256(b).hexdigest()
assert archive.stat().st_size==metadata['size_in_bytes']==138124575
with archive.open('rb') as stream:assert 'sha256:'+hashlib.file_digest(stream,'sha256').hexdigest()==metadata['digest']=='sha256:b78ca6e8cfac6fde33e9879c5028ba4ff86bf0ec97ae5fb5d8b310d6f8abee14'
with zipfile.ZipFile(archive) as z:
 names=z.namelist();assert z.testzip() is None and len(names)==len(set(names))
 assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\' not in n for n in names)
 assert all(not i.is_dir() and stat.S_IFMT(i.external_attr>>16) in [0,stat.S_IFREG] for i in z.infolist())
 members={name:dict(size=len(b),sha256=sha(b)) for name in names for b in [z.read(name)]}
 marker,=[n for n in names if n.endswith('/bin/nanoc_bootstrap.json')];prefix=marker[:-len('bin/nanoc_bootstrap.json')];q=json.loads(z.read(marker));runner_root=Path(q['root']);directory=prefix+'.test_output/c-repair-original-gates/'
 keys=sorted(set(q['sources'])-{'modules/index.json'});assert len(keys)==1394
 batch=subprocess.check_output(['git','cat-file','--batch'],cwd=repo,input=''.join(product+':'+n+'\n' for n in keys).encode());offset=0;sources={}
 for name in keys:
  end=batch.index(b'\n',offset);header=batch[offset:end].split();assert len(header)==3 and header[1]==b'blob';length=int(header[2]);body=batch[end+1:end+1+length];assert hashlib.sha1(b'blob '+str(length).encode()+b'\0'+body).hexdigest().encode()==header[0];sources[name]=dict(size=length,sha256=sha(body),git_blob=header[0].decode());offset=end+length+2
 assert offset==len(batch)
 source=(repo/'scripts/ci_current_emitter_cpu.py').read_bytes();assert sha(source)=='16d9ce82fb716a60c736e33a7c239ee947d010289db6b3bf702a0fbd0240768a'
 guard_source=(repo/'scripts/ci_selfhosted_compound_audit.py').read_bytes();assert sha(guard_source)=='889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b'
 guard_nodes=[n for n in ast.parse(guard_source).body if isinstance(n,ast.FunctionDef) and n.name in ['sha','native_image','host_relative']];assert len(guard_nodes)==3
 guard_scope=dict(hashlib=hashlib,Path=Path,struct=struct);exec(compile(ast.Module(body=guard_nodes,type_ignores=[]),'pinned-provider-data-helpers','exec'),guard_scope)
 assert job['id']==job_id and job['run_id']==run and job['head_sha']==product and job['status']=='completed' and job['conclusion']=='failure'
 steps={s['name']:s['conclusion'] for s in job['steps']}
 assert steps['Execute the original bootstrap with its default limits']=='success' and steps['Verify source and selected tool guards']=='success' and steps['Execute the original native compiler and emitter suites']=='failure'
 assert metadata['name']=='c-repair-original-ubuntu-latest-bootstrap-'+product and metadata['workflow_run']['id']==run and metadata['workflow_run']['head_sha']==product and not metadata['expired']
 assert q['phase']=='stage2' and q['raw_stage1_stage2_equal'] and len(q['steps'])==17 and all(s['exit_code']==0 for s in q['steps'])
 assert q['stage_timeout_seconds']==1800 and q['shadow_timeout_seconds']==30
 assert z.read(prefix+'bin/nanoc_stage1.nvm')==z.read(prefix+'bin/nanoc_stage2.nvm')
 assert len(q['sources'])==1395
 for name,digest in q['sources'].items():
  if name in sources:assert sources[name]['sha256']==digest
  else:assert name=='modules/index.json' and sha(z.read(prefix+name))==digest
 images_before=json.loads(z.read(directory+'images-before.json'));assert images_before==json.loads(z.read(directory+'images-after.json'))
 assert set(images_before)=={'nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o','nano_as_capture.so'}
 images={name:z.read(prefix+'bin/'+name) for name in images_before}
 for name,body in images.items():assert sha(body)==images_before[name];guard_scope['native_image'](body,False)
 assert len(q['hosts'])==6
 assert {Path(n).name for n in q['hosts']}=={'lib'+n+'.so' for n in ['compiler_support','nanoisa','std','file_source_inputs','file_source_catalog','file_product']}
 hosts={}
 for name,digest in q['hosts'].items():
  relative=guard_scope['host_relative'](runner_root,q,name,False);body=z.read(prefix+str(relative));assert sha(body)==digest;guard_scope['native_image'](body,False);hosts[str(relative)]=body
 assert z.read(directory+'revision.txt').decode().strip()==product
 tree=z.read(directory+'source-tree.txt')
 assert tree==subprocess.check_output(['git','ls-tree','-r',product],cwd=repo)
 for step in q['steps']:
  relative=Path(step['log']).relative_to(runner_root);assert sha(z.read(prefix+str(relative)))==step['log_sha256']
 for name,digest in q['artifacts'].items():assert sha(z.read(prefix+'bin/'+name))==digest
 tools=json.loads(z.read(directory+'tools-before.json'));assert tools==json.loads(z.read(directory+'tools-after.json')) and 5<=len(tools)<=7
 retained={n:z.read(n) for n in names if n.startswith(directory+'selected-tools/')};assert len(retained)==len(tools)
 assert sorted((Path(path).name,digest) for path,digest in tools.items())==sorted((Path(n).name.split('-',1)[1],sha(raw)) for n,raw in retained.items())
 log=z.read(directory+'native-suites.log').decode();assert re.search(r'^Ran 36 tests in [^\n]+\n\nOK(?:\n|$)',log,re.M)
 assert 'ERROR: setUpClass (__main__.NativeShadowEmitter)' in log and 'I stopped shadow execution after 10 seconds.' in log and re.search(r'^Ran 0 tests in ([0-9.]+)s$',log,re.M)
 elapsed=float(re.search(r'^Ran 0 tests in ([0-9.]+)s$',log,re.M)[1]);assert 'FAILED (errors=1)' in log
 diagnostic=json.loads(z.read(directory+'emitter-setup-diagnostic.json'));assert diagnostic['exit_code']==1 and diagnostic['command_timeout'] is False and diagnostic['qualification'] is False and diagnostic['shadow_seconds']==10
 assert b'I stopped shadow execution after 10 seconds.' in z.read(directory+'emitter-setup-diagnostic.stderr')
 report=dict(product=product,run=run,job=job_id,artifact=artifact,zip_bytes=archive.stat().st_size,zip_sha256=metadata['digest'].removeprefix('sha256:'),members=len(names),all_member_hashes_and_crc_verified=True,equivalent_stage2_provider_subcomponent_checks_passed=True,git_source_comparisons=len(sources),source_tree_exact=True,generated_module_index_verified=True,all17_step_log_hashes_verified=True,bootstrap_artifacts_verified=len(q['artifacts']),retained_production_images_verified=len(images),retained_hosts_verified=len(hosts),selected_tool_copies_verified=len(tools),native_methods_passed=36,emitter_methods_ran=0,emitter_factory_exit=1,shadow_limit_seconds=10,containing_unittest_seconds=elapsed,containing_elapsed_is_not_child_duration=True,frozen_diagnostic=diagnostic,native_execution=False,full_original_cohort_accepted=False,paired_measurement_accepted=False,adopted=False,stage2_provider_subcomponent_only=True)
(root/'linux-bootstrap-members.json').write_text(json.dumps(members,indent=2)+'\n');(root/'linux-bootstrap-failure-readback.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
