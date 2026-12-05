"""I independently bind this schema's source, approvals and four pure replays as data."""
import ast,hashlib,json,os,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[4];checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I fail command schema readback: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def get(name):return json.loads((B/name).read_bytes())
check('evidence inodes',os.statvfs(B).f_favail>1000)
delta=get('command-schema-delta.json');raw=(B/'reader_inputs.py').read_bytes();archive=(B/delta['archive']).read_bytes();path=str((B/'reader_inputs.py').relative_to(R));original=subprocess.run(['git','show',delta['base_commit']+':'+path],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout
check('archive equals exact Git base',archive==original and sha(archive)==delta['before_sha256']);check('current reader hash',sha(raw)==delta['after_sha256']);inverse=raw.decode()
for i,row in enumerate(reversed(delta['replacements'])):
 check('unique inverse '+str(i),inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('full byte inverse',inverse.encode()==archive)
oldtree=ast.parse(archive);tree=ast.parse(raw);old={n.name:n for n in oldtree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};new={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
check('only intended old definitions changed',{name for name in old if ast.dump(old[name],include_attributes=False)!=ast.dump(new[name],include_attributes=False)}=={'Result','_verify'})
check('one new definition',set(new)-set(old)=={'_capture_reference'})
for name in old.keys()-{'Result','_verify'}:check('unchanged original definition '+name,ast.dump(old[name],include_attributes=False)==ast.dump(new[name],include_attributes=False))
oldconstants={n.targets[0].id:ast.dump(n,include_attributes=False) for n in oldtree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)};constants={n.targets[0].id:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
check('all original constants/PENDING/False lists unchanged',constants==oldconstants)
original_defaults={n.target.id:ast.dump(n.value,include_attributes=False) for n in old['Result'].body if isinstance(n,ast.AnnAssign) and n.value is not None};new_defaults={n.target.id:ast.dump(n.value,include_attributes=False) for n in new['Result'].body if isinstance(n,ast.AnnAssign) and n.value is not None};check('authority/default flags unchanged',original_defaults==new_defaults)
check('schema reuses original publication policy',any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_resolution_reference' for n in ast.walk(new['_capture_reference'])))
check('public verifier signature unchanged',ast.dump(old['verify'].args,include_attributes=False)==ast.dump(new['verify'].args,include_attributes=False))
# I check producer, original tests, all other reader/runtime/C blobs against the same Git base.
for name in ('native_controller.py','helper_capture_policy.py','reader_helper_capture.py','reader_helper_resolutions.py','reader_preparation.py','reader_roots.py','reader_admission.py','reader_source.py','reader_git_tree.py','helper_build_argv.py','helper_dependencies.py','helper_command_deadline.py','process_pump.py','controller_owner.py','check_reader_inputs.py','check_receipt_schema.py','reader-inputs-model.json','raw-helper-capture-contract.md','raw-helper-capture-design-followup.md','raw-helper-capture-schema.json'):
 original=subprocess.run(['git','show',delta['base_commit']+':'+str((B/name).relative_to(R))],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout;check('prior source/evidence unchanged '+name,(B/name).read_bytes()==original)
replay=get('command-schema-replay.json');check('four independent Python labels',[row['label'] for row in replay['runs']]==['315','312','315-opt','312-opt']);check('replay source snapshot stable',replay['sources_unchanged'] is True and replay['source_before_sha256']==replay['source_after_sha256'])
for name,digest in replay['source_after_sha256'].items():check('current replay source pin '+name,sha((B/name).read_bytes())==digest)
keys=('helpers:compiler-version','helpers:compiler-resources','helpers:query_identity-dependencies','helpers:query_identity-build','helpers:owned_fixture-dependencies','helpers:owned_fixture-build','held-helper:compiler-version','held-helper:compiler-resources','held-helper:owned_held_writer-dependencies','held-helper:owned_held_writer-build');cmdpaths=tuple(sorted('fixed-preparation/'+key.replace(':','/')+'/command.json' for key in keys));respaths=tuple(sorted('fixed-preparation/'+group+'/compiler-resource-resolution.json' for group in ('helpers','held-helper')));hashes=[]
for row in replay['runs']:
 label=row['label'];out=(B/row['stdout']).read_bytes();value=json.loads(out);hashes.append(sha(out));check('passing retained output '+label,row['exit_code']==0 and row['stdout_sha256']==sha(out) and value['count']==row['count']==len(value['checks']) and all(c['passed'] is True for c in value['checks']));check('empty stderr '+label,(B/row['stderr']).read_bytes()==b'');check('isolated correct mode '+label,all(s in row['argv'] for s in ('-I','-S','-B')) and ('-O' in row['argv'])==label.endswith('-opt'))
 check('successor data only and no promoted authority '+label,value['fixture_transformed_only_in_memory'] is True and value['reference_bytes_synthetic'] is True and value['fixture_files_verified']==132 and all(value[key] is False for key in ('receipt_body_semantics_checked','single_capture_kernel_or_ten_command_caller_integrated','temporary_FD_models_created','source_host_authenticated','full_controller_import_executed','native_execution','release_accepted')))
 result=value['result'];check('exact command/resource counts and sorted paths '+label,result['helper_command_documents']==10 and result['compiler_resource_resolution_documents']==2 and tuple(result['helper_command_paths'])==cmdpaths and tuple(result['compiler_resource_resolution_paths'])==respaths);check('original closure counts '+label,len(result['closed_input_paths'])==120 and result['roles']==117 and result['retained_files']==114 and result['observer_files']==84 and result['dependency_resolution_documents']==6)
 check('new bodies stay on semantic frontier '+label,len(result['remaining_preparation_paths'])==29 and set(cmdpaths+respaths)<=set(result['remaining_preparation_paths']) and not set(cmdpaths+respaths)&set(result['closed_input_paths']) and len(result['semantic_obligations'])==8)
 check('reported flag sole True '+label,all(v is (k=='reported_copy_relations_match') for k,v in result.items() if type(v) is bool));refs=result['references'];check('reference records versus unique paths '+label,len(refs)==153 and len({r['path'] for r in refs})==150)
 newrefs={r['role']:r for r in refs if r['path'] in cmdpaths+respaths};check('exact new roles '+label,set(newrefs)=={'helper_command:'+key for key in keys}|{'compiler_resource_resolution:'+group for group in ('helpers','held-helper')})
 for role,ref in newrefs.items():check('new ref positive size/hash '+label+'/'+role,0<ref['bytes']<=(16*1024**2 if role.startswith('helper_command:') else 65536) and len(ref['sha256'])==64)
expected_pins={'helper_capture_policy.py':'b7d7f6094f8a56c00b61b2d772fe5e45c050a47ab1b70fdc99859bed3669a6a0','raw-helper-capture-schema.json':'5bcae3bb78a4586141086c78d66a0ce1d020963b773c382b590aba9fc3437d88','reader-inputs-model.json':'372bc5c5927e80f1b5c65b5ba4e461e1688e7e4d2b5eeb5deaee3f42360e6705'}
for name,digest in expected_pins.items():check('independent literal contract pin '+name,sha((B/name).read_bytes())==digest)
for row in replay['runs']:
 value=get(row['stdout']);check('main output pinned fixture provenance '+row['label'],value['fixture_manifest_sha256']==expected_pins['reader-inputs-model.json'] and value['fixture_files_verified']==132)
pin_replay=get('command-schema-pins-replay.json');check('supplement four labels',[row['label'] for row in pin_replay['runs']]==['315','312','315-opt','312-opt']);check('supplement unchanged source epoch',pin_replay['sources_unchanged'] is True and pin_replay['source_before_sha256']==pin_replay['source_after_sha256'])
for name,digest in pin_replay['source_after_sha256'].items():check('current supplement pin '+name,sha((B/name).read_bytes())==digest)
pin_hashes=[]
for row in pin_replay['runs']:
 out=(B/row['stdout']).read_bytes();value=json.loads(out);pin_hashes.append(sha(out));check('supplement result hash and checks '+row['label'],row['exit_code']==0 and row['stdout_sha256']==sha(out) and value['count']==row['count']==12 and len(value['checks'])==12 and all(c['passed'] is True for c in value['checks']) and (B/row['stderr']).read_bytes()==b'')
 check('supplement required pins/count/policy '+row['label'],value['pinned_sha256']==expected_pins and value['helper_capture_policy_sha256']==expected_pins['helper_capture_policy.py'] and value['fixture_members']==132 and value['policy_matches_source_schema'] is True and value['trusted_pinned_constant_module_only'] is True and all(value[k] is False for k in ('artifact_code_executed','receipt_body_semantics_checked','actual_FD_qualification','native_execution','release_accepted')))
 check('supplement isolated mode '+row['label'],all(flag in row['argv'] for flag in ('-I','-S','-B')) and ('-O' in row['argv'])==row['label'].endswith('-opt'))
check('supplement identical outputs and aggregate',len(set(pin_hashes))==1 and pin_replay['total_checks']==48)
check('four outputs identical',len(set(hashes))==1);check('aggregate checks',replay['total_checks']==sum(row['count'] for row in replay['runs']))
for kind in ('current-postreport-command-schema-1298','current-postreport-command-schema-pins-1298'):
 invocation=get(kind+'-invocation.json');review=get(kind+'-review.json')['structured_output'];check('actual restricted approval '+kind,review['verdict']=='approve' and not any(f['severity']=='blocking' for f in review['findings']) and invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['restricted'] is True and invocation['tools']==['Read','Glob','Grep'] and invocation['mcp_servers']==[] and invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False)
 check('review source stability '+kind,invocation['sources_unchanged'] is True and invocation['source_before_sha256']==invocation['source_after_sha256'])
 for path,digest in invocation['source_after_sha256'].items():check('review source pin '+kind+'/'+path,sha((R/path).read_bytes())==digest)
 check('review prompt pin '+kind,sha((B/(kind+'-prompt.txt')).read_bytes())==invocation['prompt_sha256'])
check('Puck source unchanged',sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
print(json.dumps(dict(kind='helper_command_reference_schema_independent_data_readback',count=len(checks),checks=checks,source_sha256=sha(raw),receipt_body_semantics_checked=False,ten_command_reader_integrated=False,actual_FD_qualification=False,native_execution=False,release_accepted=False),sort_keys=True))
