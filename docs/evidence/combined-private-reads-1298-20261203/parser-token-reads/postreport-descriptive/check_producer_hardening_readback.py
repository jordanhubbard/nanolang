"""I independently bind producer-hardening source, controls, reviews and replay data."""
import ast,hashlib,json,os,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[4];checks=[]
def check(name,ok):
    if not ok:raise RuntimeError('I fail producer hardening readback: '+name)
    checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def get(name):return json.loads((B/name).read_bytes())
check('evidence inodes',os.statvfs(B).f_favail>1000)
delta=get('producer-hardening-delta.json');raw=(B/'native_controller.py').read_bytes();archive=(B/delta['archive']).read_bytes();original=subprocess.run(['git','show',delta['base_commit']+':'+str((B/'native_controller.py').relative_to(R))],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout
check('archive exact preceding Git bytes',archive==original and sha(archive)==delta['before_sha256']);check('current source and shared policy pins',sha(raw)==delta['after_sha256'] and sha((B/'helper_capture_policy.py').read_bytes())==delta['policy_sha256']);inverse=raw.decode()
for number,row in enumerate(reversed(delta['replacements'])):
    check('unique inverse '+str(number),inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('whole byte inverse',inverse.encode()==archive)
oldtree=ast.parse(archive);tree=ast.parse(raw);old={n.name:n for n in oldtree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};new={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};changed={'command_environment_sha','command_failure_custody','helper_commands_public','_build_helpers_for','prepare'}
check('five intended existing definitions changed',{name for name in old if ast.dump(old[name],include_attributes=False)!=ast.dump(new[name],include_attributes=False)}==changed)
for name in old.keys()-changed:check('original definition unchanged '+name,ast.dump(old[name],include_attributes=False)==ast.dump(new[name],include_attributes=False))
check('only five new helpers',set(new)-set(old)=={'command_environment_digest','bounded_command_failure_text','safe_command_failure_custody','completed_capture_reference','completed_command_entries'})
def constants(tree):return {n.targets[0].id:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
check('all module constants and runtime inventory unchanged',constants(oldtree)==constants(tree))
# The source-level receipt dicts remain the same schema; digest production changes only its provenance checks.
def receipt_values(node):
    return [ast.dump(n.value,include_attributes=False) for n in ast.walk(node) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='dict' and any(k.arg=='kind' and isinstance(k.value,ast.Constant) and k.value.value in ('preparatory_command_capture','compiler_resource_resolution') for k in n.value.keywords)]
check('no public receipt constructor changes',receipt_values(old['_build_helpers_for'])==receipt_values(new['_build_helpers_for']))
for name in ('reader_inputs.py','reader_helper_commands.py','reader_helper_capture.py','reader_helper_resolutions.py','reader_dependency_resolution.py','reader_preparation.py','reader_roots.py','reader_admission.py','reader_source.py','reader_git_tree.py','reader_provider.py','helper_capture_policy.py','helper_build_argv.py','helper_dependencies.py','helper_command_deadline.py','process_pump.py','controller_owner.py','observer_file.py','publication.py','check_command_producer.py','check_command_composition.py','command-producer-capture-model.py.txt','raw-helper-capture-contract.md','raw-helper-capture-design-followup.md'):
    before=subprocess.run(['git','show',delta['base_commit']+':'+str((B/name).relative_to(R))],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout;check('unchanged other source/control '+name,(B/name).read_bytes()==before)
replay=get('producer-hardening-replay.json');check('four isolated modes',[row['label'] for row in replay['runs']]==['315','312','315-opt','312-opt']);check('replay unchanged source',replay['sources_unchanged'] is True and replay['source_before_sha256']==replay['source_after_sha256'])
for name,digest in replay['source_after_sha256'].items():check('current replay source pin '+name,sha((B/name).read_bytes())==digest)
hashes=[]
for row in replay['runs']:
    label=row['label'];out=(B/row['stdout']).read_bytes();value=json.loads(out);hashes.append(sha(out));check('retained passing controls '+label,row['exit_code']==0 and row['stdout_sha256']==sha(out) and value['count']==row['count']==len(value['checks']) and all(c['passed'] is True for c in value['checks']) and (B/row['stderr']).read_bytes()==b'')
    check('correct isolated optimization '+label,all(flag in row['argv'] for flag in ('-I','-S','-B')) and ('-O' in row['argv'])==label.endswith('-opt'))
    check('actual AST source and no authority '+label,value['source_sha256']==sha(raw) and value['actual_producer_ASTs_with_modeled_IO'] is True and all(value[k] is False for k in ('full_controller_import_executed','actual_owner_or_Popen_constructed','actual_descriptors_created','temporary_FD_models_created','native_execution','release_accepted')))
    public=value['public_helper_commands'];check('same public command/resource block '+label,set(public)=={'environment_sha256','commands','resources'} and len(public['commands'])==10 and set(public['resources'])=={'helpers','held-helper'})
    for key,ref in public['commands'].items():check('command refs still source-only '+label+'/'+key,ref['published'] is True and ref['temporary_removed'] is True and ref['error'] is None and type(ref['nlink']) is int and ref['nlink']==1 and ref['path']=='/repo/preparation/'+key.replace(':','/')+'/command.json' and 0<ref['bytes']<=16*1024**2)
check('all four outputs identical',len(set(hashes))==1);check('aggregate checks',replay['total_checks']==sum(row['count'] for row in replay['runs']))
kind='current-postreport-producer-hardening-1298';invocation=get(kind+'-invocation.json');review=get(kind+'-review.json')['structured_output'];check('actual restricted approval',review['verdict']=='approve' and not any(row['severity']=='blocking' for row in review['findings']) and invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['restricted'] is True and invocation['tools']==['Read','Glob','Grep'] and invocation['mcp_servers']==[] and invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False)
check('review source unchanged',invocation['sources_unchanged'] is True and invocation['source_before_sha256']==invocation['source_after_sha256'])
for path,digest in invocation['source_after_sha256'].items():check('current review pin '+path,sha((R/path).read_bytes())==digest)
check('review prompt pin',sha((B/(kind+'-prompt.txt')).read_bytes())==invocation['prompt_sha256'])
check('Puck unchanged',sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
print(json.dumps(dict(kind='completed_producer_hardening_independent_data_readback',count=len(checks),checks=checks,source_sha256=sha(raw),actual_FD_qualification=False,whole_main_approved=False,native_execution=False,release_accepted=False),sort_keys=True))
