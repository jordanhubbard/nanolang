"""I independently bind current composition source, pure replay and actual review data."""
import ast,hashlib,json,os,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[4];checks=[]
def check(name,ok):
    if not ok:raise RuntimeError('I fail current composition readback: '+name)
    checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def get(name):return json.loads((B/name).read_bytes())
check('evidence inodes',os.statvfs(B).f_favail>1000)
delta=get('command-composition-delta.json');raw=(B/'reader_preparation.py').read_bytes();archive=(B/delta['archive']).read_bytes();original=subprocess.run(['git','show',delta['base_commit']+':'+str((B/'reader_preparation.py').relative_to(R))],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout
check('exact preceding Git source archive',archive==original and sha(archive)==delta['before_sha256']);check('current source pin',sha(raw)==delta['after_sha256']);inverse=raw.decode()
for number,row in enumerate(reversed(delta['replacements'])):
    check('unique reverse delta '+str(number),inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('complete byte inverse',inverse.encode()==archive)
oldtree=ast.parse(archive);tree=ast.parse(raw);old={n.name:n for n in oldtree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};new={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
check('only intended original definitions changed',{name for name in old if ast.dump(old[name],include_attributes=False)!=ast.dump(new[name],include_attributes=False)}=={'Result','_verify','verify'})
check('two new private helpers',set(new)-set(old)=={'_refuse','_helper_bindings'})
for name in old.keys()-{'Result','_verify','verify'}:check('unchanged original definition '+name,ast.dump(old[name],include_attributes=False)==ast.dump(new[name],include_attributes=False))
def constants(tree):return {n.targets[0].id:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
check('all original constants and PENDING unchanged',constants(oldtree)==constants(tree))
def defaults(node):return {n.target.id:ast.dump(n.value,include_attributes=False) for n in node.body if isinstance(n,ast.AnnAssign) and n.value is not None}
check('all original bool/default flags unchanged',defaults(old['Result'])==defaults(new['Result']))
check('ten required public inputs',len(new['verify'].args.args)==10 and not new['verify'].args.defaults and not new['verify'].args.kwonlyargs)
counter=get('command-composition-privacy-countermodel.json');check('source-bound original privacy failure',counter['source_sha256']==sha(archive) and counter['outer_context_retained'] is True and counter['public_text_fixed'] is True and counter['ordinary_refusal_observed'] is True and counter['native_execution'] is False)
for name in ('reader_helper_commands.py','reader_helper_resolutions.py','reader_inputs.py','reader_helper_capture.py','reader_dependency_resolution.py','reader_provider.py','reader_source.py','reader_git_tree.py','reader_admission.py','reader_roots.py','native_controller.py','process_pump.py','controller_owner.py','helper_caller_model.py','command-producer-capture-model.py.txt','helper_capture_policy.py','helper_build_argv.py','helper_dependencies.py','helper_command_deadline.py','macho_image.py','identity.py','check_helper_caller.py','check_resolution_caller.py','check_reader_preparation.py','reader-preparation-model.json','reader-preparation-provenance.json','raw-helper-capture-contract.md','raw-helper-capture-design-followup.md','raw-helper-capture-schema.json'):
    before=subprocess.run(['git','show',delta['base_commit']+':'+str((B/name).relative_to(R))],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout;check('unchanged prior source/data '+name,(B/name).read_bytes()==before)
replay=get('command-composition-replay.json');check('four isolated modes',[row['label'] for row in replay['runs']]==['315','312','315-opt','312-opt']);check('unchanged replay source snapshot',replay['sources_unchanged'] is True and replay['source_before_sha256']==replay['source_after_sha256'])
for name,digest in replay['source_after_sha256'].items():check('current replay pin '+name,sha((B/name).read_bytes())==digest)
fixture_pins={'reader-preparation-model.json':'7f57ca0cd80519fba1785e9e4f58e36a9ed91d0c947634041a58bc02c8594530','reader-preparation-provenance.json':'14afb1f65678c6a8d0c419149247895ee103c8f2cab1a86da746c3c7c04044f6'}
for name,digest in fixture_pins.items():check('literal original fixture pin '+name,sha((B/name).read_bytes())==digest)
hashes=[]
for row in replay['runs']:
    label=row['label'];out=(B/row['stdout']).read_bytes();value=json.loads(out);hashes.append(sha(out));check('actual passing output '+label,row['exit_code']==0 and row['stdout_sha256']==sha(out) and value['count']==row['count']==len(value['checks']) and all(c['passed'] is True for c in value['checks']) and (B/row['stderr']).read_bytes()==b'')
    check('isolated correct optimization '+label,all(flag in row['argv'] for flag in ('-I','-S','-B')) and ('-O' in row['argv'])==label.endswith('-opt'))
    check('source and original fixture pins '+label,value['source_sha256']==sha(raw) and value['fixture_manifest_sha256']==fixture_pins)
    check('actual pure data-only scope '+label,all(value[key] is True for key in ('both_original_producer_variants','actual_pure_composition_gates_called','fixture_transformed_only_in_memory','actual_serializer_ASTs_with_fake_IO','synthetic_MachO_metadata_bytes_only')) and all(value[key] is False for key in ('artifact_code_executed','actual_FD_qualification','full_controller_import_executed','native_execution','release_accepted')))
    for number,result in enumerate(value['results']):
        suffix=label+'/'+str(number);check('seven ordered components '+suffix,[name for name,_ in result['components']]==['inputs','helper_resolutions','helper_commands','restoration','resources','provider','source'])
        check('preserved source/tree/provider/failure '+suffix,[result[key] for key in ('original_source_records','original_tree_rows','original_provider_run','original_provider_job','original_provider_artifact','original_provider_conclusion')]==[5465,678632,47308684183,144958147517,15830416017,'failure'])
        check('preserved restore and resource facts '+suffix,[result[key] for key in ('original_restored_files','original_restored_bytes','resource_documents','resource_refreshes')]==[13,52644168,9,7])
        check('producer variant and absent source content '+suffix,result['producer_python_version']==('3.15.2' if number==0 else '3.12.3') and len(result['untransported_source_paths'])==1394 and result['source_content_transport_checked'] is False)
        check('parent bool authority unchanged '+suffix,all(v is (k=='partial_composition') for k,v in result.items() if type(v) is bool) and len(result['semantic_obligations'])==8)
        check('new helper descriptive counts '+suffix,[result[key] for key in ('helper_resolution_documents','helper_command_documents','helper_stream_documents','helper_resource_documents','helper_image_documents')]==[6,10,20,2,3])
        check('reference records versus inventory '+suffix,len(result['references'])==(231 if number==0 else 232) and result['inventory_paths']==len(result['referenced_paths'])==len(set(ref['path'] for ref in result['references']))==190 and result['unreferenced_paths']==[] and result['full_artifact_reference_closure_checked'] is False)
        components=dict(result['components']);child=components['helper_commands'];check('helper shared digests and45paths '+suffix,child['prepared_sha256']==components['inputs']['prepared_sha256']==components['helper_resolutions']['prepared_sha256'] and child['inventory_sha256']==result['inventory_sha256']==components['helper_resolutions']['inventory_sha256'] and len(child['references'])==len(child['validated_paths'])==45)
        for name,nested in child['components']:check('identical nested helper result '+suffix+'/'+name,nested==components[name])
        check('full helper authority stays reported '+suffix,all(v is (k=='reported_relations_match') for k,v in child.items() if type(v) is bool))
check('four outputs byte-identical',len(set(hashes))==1);check('aggregate replay count',replay['total_checks']==sum(row['count'] for row in replay['runs']))
supplement=get('command-composition-advisories-replay.json');check('supplement four isolated modes',[row['label'] for row in supplement['runs']]==['315','312','315-opt','312-opt']);check('supplement source freeze',supplement['sources_unchanged'] is True and supplement['source_before_sha256']==supplement['source_after_sha256']);supplement_hashes=[]
for name,digest in supplement['source_after_sha256'].items():check('current supplement pin '+name,sha((B/name).read_bytes())==digest)
for row in supplement['runs']:
    out=(B/row['stdout']).read_bytes();value=json.loads(out);supplement_hashes.append(sha(out));label=row['label'];check('supplement passing retained output '+label,row['exit_code']==0 and row['stdout_sha256']==sha(out) and row['count']==value['count']==len(value['checks']) and all(c['passed'] is True for c in value['checks']) and (B/row['stderr']).read_bytes()==b'')
    check('supplement exact optimization '+label,all(flag in row['argv'] for flag in ('-I','-S','-B')) and ('-O' in row['argv'])==label.endswith('-opt'))
    check('supplement source and observed scope '+label,value['source_sha256']==sha(raw) and value['both_original_producer_variants'] is True and value['actual_pure_baselines_called'] is True and value['private_tuple_list_canonical_equivalence_observed'] is True and all(value[key] is False for key in ('public_cached_result_or_skip_argument','artifact_code_executed','actual_FD_qualification','native_execution','release_accepted')))
check('supplement byte-identical outputs and count',len(set(supplement_hashes))==1 and supplement['total_checks']==sum(row['count'] for row in supplement['runs']))
for kind in ('current-postreport-command-composition-1298','current-postreport-command-composition-advisories-1298'):
    invocation=get(kind+'-invocation.json');review=get(kind+'-review.json')['structured_output'];check('actual restricted approval '+kind,review['verdict']=='approve' and not any(row['severity']=='blocking' for row in review['findings']) and invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['restricted'] is True and invocation['tools']==['Read','Glob','Grep'] and invocation['mcp_servers']==[] and invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False)
    check('review source unchanged '+kind,invocation['sources_unchanged'] is True and invocation['source_before_sha256']==invocation['source_after_sha256'])
    for path,digest in invocation['source_after_sha256'].items():check('current review pin '+kind+'/'+path,sha((R/path).read_bytes())==digest)
    check('review prompt pin '+kind,sha((B/(kind+'-prompt.txt')).read_bytes())==invocation['prompt_sha256'])
check('Puck unchanged',sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
print(json.dumps(dict(kind='current_helper_preparation_composition_independent_data_readback',count=len(checks),checks=checks,source_sha256=sha(raw),actual_FD_qualification=False,full_reader_or_main_approved=False,native_execution=False,release_accepted=False),sort_keys=True))
