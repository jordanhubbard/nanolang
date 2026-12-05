"""I bind helper caller source, recorded pure runs and reviews without executing artifacts."""
import ast,hashlib,json,os,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[4];BASE='547f66211e0e34927c69917cc8411db275304ec5';checks=[]
def check(name,ok):
    if not ok:raise RuntimeError('I fail helper caller readback: '+name)
    checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def get(name):return json.loads((B/name).read_bytes())
check('evidence inodes',os.statvfs(B).f_favail>1000)
raw=(B/'reader_helper_commands.py').read_bytes();tree=ast.parse(raw);definitions={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};signature=definitions['verify'].args
check('ten exact required API arguments',[n.arg for n in signature.args]==['prepared_raw','documents','index_entries','restoration_policy_raw','restore_intent_raw','original_resource_raw','helper_resolution_inputs','command_inputs','resource_resolution_inputs','image_inputs'] and not signature.defaults and not signature.kwonlyargs and signature.vararg is None and signature.kwarg is None)
probe=subprocess.run(['git','cat-file','-e',BASE+':'+str((B/'reader_helper_commands.py').relative_to(R))],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE);check('new module absent preceding source epoch',probe.returncode!=0)
for name in ('reader_inputs.py','reader_helper_resolutions.py','reader_helper_capture.py','reader_dependency_resolution.py','reader_preparation.py','reader_roots.py','reader_admission.py','reader_source.py','reader_git_tree.py','helper_build_argv.py','helper_dependencies.py','helper_capture_policy.py','helper_command_deadline.py','macho_image.py','identity.py','native_controller.py','process_pump.py','controller_owner.py','command-producer-capture-model.py.txt','check_command_schema.py','check_resolution_caller.py','reader-preparation-model.json','reader-preparation-provenance.json','raw-helper-capture-contract.md','raw-helper-capture-design-followup.md','raw-helper-capture-schema.json'):
    original=subprocess.run(['git','show',BASE+':'+str((B/name).relative_to(R))],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout;check('unchanged earlier source/data '+name,(B/name).read_bytes()==original)
ext=get('helper-caller-control-extension.json');check('extension current implementation',ext['implementation_sha256']==sha(raw))
for name,archive in ext['archives'].items():
    before=(B/archive).read_bytes();after=(B/name).read_bytes();check('retained initial control epoch '+name,sha(before)==ext['before_sha256'][name] and sha(after)==ext['after_sha256'][name])
    if name=='check_helper_caller.py':
        old=ast.parse(before).body;new=ast.parse(after).body;position=0
        for row in old[:-1]:
            wanted=ast.dump(row,include_attributes=False)
            while position<len(new) and ast.dump(new[position],include_attributes=False)!=wanted:position+=1
            check('original control statement retained '+str(row.lineno),position<len(new));position+=1
fixture_pins={'reader-preparation-model.json':'7f57ca0cd80519fba1785e9e4f58e36a9ed91d0c947634041a58bc02c8594530','reader-preparation-provenance.json':'14afb1f65678c6a8d0c419149247895ee103c8f2cab1a86da746c3c7c04044f6'}
for name,digest in fixture_pins.items():check('independent original variant pin '+name,sha((B/name).read_bytes())==digest)
schema=get('raw-helper-capture-schema.json')
for name,digest in schema['source_sha256'].items():
    historical=subprocess.run(['git','show',schema['base_commit']+':'+str((B/name).relative_to(R))],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout;check('schema historical source pin '+name,sha(historical)==digest)
all_counts=[]
for summary,main in (('helper-caller-replay.json',True),('helper-caller-advisories-replay.json',False),('helper-caller-audit-replay.json',None)):
    replay=get(summary);check('four isolated labels '+summary,[row['label'] for row in replay['runs']]==['315','312','315-opt','312-opt']);check('source freeze '+summary,replay['sources_unchanged'] is True and replay['source_before_sha256']==replay['source_after_sha256']);hashes=[]
    for name,digest in replay['source_after_sha256'].items():check('current replay pin '+summary+'/'+name,sha((B/name).read_bytes())==digest)
    for row in replay['runs']:
        label=summary+'/'+row['label'];out=(B/row['stdout']).read_bytes();value=json.loads(out);hashes.append(sha(out));check('passing retained output '+label,row['exit_code']==0 and row['stdout_sha256']==sha(out) and row['count']==value['count']==len(value['checks']) and all(c['passed'] is True for c in value['checks']) and (B/row['stderr']).read_bytes()==b'')
        check('isolated normal/optimized mode '+label,all(flag in row['argv'] for flag in ('-I','-S','-B')) and ('-O' in row['argv'])==row['label'].endswith('-opt'));check('implementation pin '+label,value['source_sha256']==sha(raw))
        check('no promoted execution authority '+label,all(value[key] is False for key in ('artifact_code_executed','native_execution','release_accepted')))
        if main is not None:check('composition still separate '+label,value['preparation_composition_integrated'] is False)
        if main:
            check('both original variants and synthetic scope '+label,value['both_retained_producer_variants'] is True and value['fixture_transformed_only_in_memory'] is True and value['actual_pure_children_called'] is True and value['actual_serializer_ASTs_with_fake_IO'] is True and value['command_receipts_source_modeled'] is True and value['synthetic_MachO_bytes_only'] is True and value['actual_owner_or_Popen_constructed'] is False and value['temporary_FD_models_created'] is False and value['fixture_manifest_sha256']==fixture_pins and value['fixture_members_each']==142)
            for number,result in enumerate(value['results']):
                suffix=label+'/'+str(number);check('command stream resource image counts '+suffix,[result[k] for k in ('commands','streams','resource_documents','image_documents')]==[10,20,2,3]);check('45 direct paths and bound references '+suffix,len(result['references'])==len(result['validated_paths'])==len(set(result['validated_paths']))==45 and result['validated_paths']==sorted(ref['path'] for ref in result['references']))
                check('fixed component pair '+suffix,[name for name,_ in result['components']]==['inputs','helper_resolutions']);check('parent authority flags '+suffix,all(value is (key=='reported_relations_match') for key,value in result.items() if type(value) is bool) and len(result['semantic_obligations'])==4)
                for name,component in result['components']:
                    check('component shared identity '+suffix+'/'+name,component['prepared_sha256']==result['prepared_sha256'] and all(v is (k==('reported_copy_relations_match' if name=='inputs' else 'reported_relations_match')) for k,v in component.items() if type(v) is bool))
                    if name=='helper_resolutions':check('component inventory and six bodies '+suffix,component['inventory_sha256']==result['inventory_sha256'] and component['documents']==6)
                check('ten repeated PIDs remain admissible '+suffix,len(result['captures'])==10 and {capture['pid'] for capture in result['captures']}=={101})
                for index,capture in enumerate(result['captures']):check('capture authority '+suffix+'/'+str(index),all(v is (k=='reported_capture_relations_match') for k,v in capture.items() if type(v) is bool))
                for image in result['images']:
                    metadata=json.loads(bytes.fromhex(image['metadata_raw']));check('immutable parsed metadata remains descriptive '+suffix+'/'+image['helper'],image['bytes']==128 and metadata['kind']=='arm64_macho_image_metadata' and metadata['sha256']==image['sha256'] and metadata['full_executable_verification'] is False and metadata['descriptive_raw_report_valid'] is False)
                for resource in result['resource_resolutions']:check('reported raw UTF8 resource spellings '+suffix+'/'+resource['group'],'/./' in resource['raw_decoded'] and '/..' in resource['raw_decoded'] and resource['raw_bytes']==len(resource['raw_decoded'].encode())+1)
            resources=value['results'][1]['resource_resolutions'];check('independent held resource positive '+label,resources[0]['canonical_resource']!=resources[1]['canonical_resource'])
        elif main is False:check('direct supplemental inventory and fixture scope '+label,value['direct_inventory_corruptions'] is True and value['actual_pure_children_called'] is True and value['source_model_capture_only'] is True and value['actual_FD_qualification'] is False and value['fixture_manifest_sha256']==fixture_pins['reader-preparation-model.json'] and value['fixture_members']==142)
        else:check('actual identity/gate attribution audit '+label,value['actual_pure_children_called'] is True and value['owner_noncollision_positive'] is True and value['restored_uniqueness_already_enforced'] is True and value['actual_FD_qualification'] is False)
    check('four outputs identical '+summary,len(set(hashes))==1);check('check count sum '+summary,replay['total_checks']==sum(row['count'] for row in replay['runs']));all_counts.append(replay['total_checks'])
for kind in ('current-postreport-helper-caller-1298','current-postreport-helper-caller-conformance-1298'):
    invocation=get(kind+'-invocation.json');review=get(kind+'-review.json')['structured_output'];check('actual restricted approval '+kind,review['verdict']=='approve' and not any(row['severity']=='blocking' for row in review['findings']) and invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['restricted'] is True and invocation['tools']==['Read','Glob','Grep'] and invocation['mcp_servers']==[] and invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False)
    check('review frozen source '+kind,invocation['sources_unchanged'] is True and invocation['source_before_sha256']==invocation['source_after_sha256'])
    for path,digest in invocation['source_after_sha256'].items():check('review current pin '+kind+'/'+path,sha((R/path).read_bytes())==digest)
    check('review prompt binding '+kind,sha((B/(kind+'-prompt.txt')).read_bytes())==invocation['prompt_sha256'])
check('Puck source unchanged',sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
print(json.dumps(dict(kind='helper_full_caller_independent_data_readback',count=len(checks),checks=checks,implementation_sha256=sha(raw),replay_checks=all_counts,preparation_composition_integrated=False,actual_FD_qualification=False,native_execution=False,release_accepted=False),sort_keys=True))
