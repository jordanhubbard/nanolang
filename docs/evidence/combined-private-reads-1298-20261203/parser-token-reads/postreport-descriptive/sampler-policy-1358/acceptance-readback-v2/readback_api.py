"""I audit serialized adopted API semantics and startup receipts; I execute no target."""
import copy,hashlib,json,math

ROUTES=('live','wrong-parent','nonfatal','alarm','forced','held-writer')
BASE='/__nanolang_trusted_clock_reader_1349__/readers'
AUTHORITY=('source_host_authenticated','clock_authenticated','native_execution','independent_full_reader_checked','whole_main_approved','release_accepted')
MODE_FIELDS=('version','executable','optimized','flags')

def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode()
def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def integer(value,minimum=0):return type(value) is int and value>=minimum
def schema(value,keys,check,label):check(type(value) is dict and set(value)==set(keys),label+' exact schema')
def clone(value):return json.loads(canonical(value))

def typed(role,value,route,contract,plans,check,fixed=False):
 shape=contract['result_schemas'][role];schema(value,shape['fields'],check,role+' semantic result')
 for name,type_ in shape['fields'].items():
  member=value[name]
  if type_=='bool':
   expected=route in ('live','alarm') if role=='raw' and name=='reported_original_finish_request_bound' else shape['bool_defaults'][name];check(member is expected,'I retain every exact '+role+' authority flag '+name)
  elif type_=='int':check(type(member) is int and member>=0,'I retain exact semantic integer types without bools.')
  elif type_=='str':check(type(member) is str,'I retain exact semantic string types.')
  elif type_=='tuple':check(type(member) is list,'I retain the serialized tuple projection.')
  elif type_=='str | None':check(member is None or type(member) is str,'I retain the exact optional semantic string.')
 if 'control' in value:check(value['control']==route,'I retain the exact semantic route.')
 if role in ('document','raw'):
  typed('root',value['root'],route,contract,plans,check,fixed);typed('capture',value['capture'],route,contract,plans,check,fixed)
  if fixed:check(value['controller_pid']==100 and value['root']['reported_effective_uid']==1001,'I retain fixed synthetic source credentials and controller PID.')
 if role=='capture':
  check(type(value['protocols']) is list and bool(value['protocols']),'I retain real parsed protocol children.')
  for label,child in value['protocols']:check(type(label) is str and label,'I retain an explicit protocol label.');typed('protocol',child,route,contract,plans,check,fixed)
 if role=='raw':
  plan=plans[route];check(value['unvalidated_data_keys']==plan['raw_child_expected_unvalidated_data_keys'] and value['record_only_fields']==plan['raw_child_expected_record_only_fields'],'I preserve the exact standalone raw frontier.');obligations=['native_owner_cached_policy_clock_credential_caller_and_outer_authentication','sampler_report_image_product_other_document_and_complete_reference_closure','trusted_tree_zip_outer_main_native_platform_security_release']+(['reported_original_finish_request_requires_source_host_clock_authentication'] if route in ('live','alarm') else [])+(['four_route_publication_readback_not_checked'] if route in ROUTES[:4] else []);check(value['obligations']==obligations,'I retain every exact standalone raw pending obligation.')
 if role=='document':
  plan=plans[route];typed('publication',value['publication'],route,contract,plans,check,fixed);typed('raw',value['lifecycle'],route,contract,plans,check,fixed)
  check(value['sampler_policy'] is None and value['sampler_policy_present'] is False and value['reported_sampler_policy_consistent'] is False,'I retain the exact legacy no-capsule policy boundary.')
  check(value['envelope_data_keys']==plan['data_keys'] and value['raw_child_unvalidated_data_keys']==plan['raw_child_expected_unvalidated_data_keys'] and value['raw_child_record_only_fields']==plan['raw_child_expected_record_only_fields'] and value['additionally_relation_bound_keys']==plan['document_additionally_relation_checked_keys'] and value['obligations']==plan['document_obligations'],'I retain all six exact document envelopes/frontiers/pending obligations.')
  check(canonical(value['discharged_child_obligations'])==canonical([[name,items] for name,items in plan['reported_relations_discharged_child_obligations'].items()]),'I retain separately recorded reported-relation child discharges, without erasing raw obligations.')
  check(canonical(value['root'])==canonical(value['lifecycle']['root']) and canonical(value['capture'])==canonical(value['lifecycle']['capture']) and value['document_reference']==value['lifecycle']['document_reference'] and value['owner_reference']==value['lifecycle']['owner_reference'] and value['controller_pid']==value['lifecycle']['controller_pid'] and value['reported_effective_uid']==value['root']['reported_effective_uid']==value['publication']['expected_effective_uid'] and value['capture']['storage_projection_sha256']==value['publication']['storage_sha256'] and value['capture']['source_publication_identity']==value['publication']['source_identity'][:2],'I independently recompute typed-child composition identity and UID relations.')

def epoch(old,new,api,route,plans,contract,adoption,manifest_raw,check):
 """I allow only declared root references and explicit document additions."""
 a=clone(old);b=clone(new);eligible={'entry-ready.json','run-envelope.json','verified-bundle/manifest.json','verified-bundle/inventory.json'}|{'verified-bundle/files/'+n for n in adoption['producer']}
 def roots(x,y):
  name='sampler_policy.py';path='verified-bundle/files/'+name;row=adoption['producer'][name]
  added=dict(role='bundle:'+name,path=path,bytes=row['bytes'],sha256=row['sha256'])
  check(not any(r['path']==path for r in x['references']) and [r for r in y['references'] if r['path']==path]==[added],'I admit exactly my independently pinned new policy reference.')
  x['references'].append(added);x['references'].sort(key=lambda r:r['role'])
  check(x['declared_bundle_files']==96 and y['declared_bundle_files']==97,'I bind the exact single producer addition.')
  x['declared_bundle_files']=97
  for key in ('inventory_paths','closed_namespace_paths'):
   check(type(x[key]) is int and y[key]==x[key]+1,'I bind exactly one additional namespace/inventory path.');x[key]+=1
  check(x['provided_manifest_sha256']!=y['provided_manifest_sha256'] and y['provided_manifest_sha256']==sha(manifest_raw),'I bind historical rebinding to the actual new manifest.');x['provided_manifest_sha256']=y['provided_manifest_sha256'];check([r['path'] for r in x['references']]==[r['path'] for r in y['references']],'I preserve root-reference ordering/multiplicity.')
  for before,after in zip(x['references'],y['references']):
   if before['path'] not in eligible:check(canonical(before)==canonical(after),'I preserve every non-epoch reference exactly.');continue
   check(type(after['bytes']) is int and after['bytes']>0 and type(after['sha256']) is str and len(after['sha256'])==64,'I retain exact typed current epoch reference metadata.')
   if after['path'].startswith('verified-bundle/files/'):
    row=adoption['producer'][after['path'].split('/')[-1]];check(after['bytes']==row['bytes'] and after['sha256']==row['sha256'],'I bind each changed producer reference to my selected file.')
   if after['path']=='verified-bundle/manifest.json':check(after['bytes']==len(manifest_raw) and after['sha256']==sha(manifest_raw),'I bind the new manifest reference bytes.')
   before['bytes']=after['bytes'];before['sha256']=after['sha256']
 roots(a['root'],b['root'])
 if api=='document':
  roots(a['lifecycle']['root'],b['lifecycle']['root'])
  for key in contract['document_additions']:check(key not in a,'I retain each new document field as an explicit addition.');a[key]=b[key]
  a['obligations']=plans[route]['document_obligations']
 check(canonical(a)==canonical(b),'I independently preserve every other historical semantic field.')

def audit(evidence,plans,contract,source_raw,source_projection,prior,adoption,manifest_raw,loader_plan,worker,version,check):
 schema(evidence,contract['evidence_fields'],check,'adopted API report');check(evidence['kind']=='current_sampler_policy_adoption' and evidence['raw_routes_checked']==6 and evidence['reported_control_documents_checked']==list(ROUTES) and evidence['reported_documents_composed']==6 and evidence['other_four_whole_documents_checked'] is False and evidence['full_control_document_semantics_checked'] is False and evidence['source_model_only'] is True and all(evidence[k] is False for k in AUTHORITY),'I preserve exact reported-envelope and full-reader authority boundaries.')
 policy=evidence['sampler_policy_composition'];schema(policy,('actual_caller_priority_executed','candidate_native_controller_executed','checks','complete','count','independent_full_reader_checked','native_execution'),check,'old reported policy composition');check(policy['complete'] is True and policy['count']==len(policy['checks'])==48 and all(policy[k] is False for k in ('actual_caller_priority_executed','candidate_native_controller_executed','independent_full_reader_checked','native_execution')) and canonical(policy['checks'])==canonical(contract['monitored_policy_checks']),'I bind the old forty-eight controls to the exact newly monitored control array, without claiming old trace coverage.')
 check(canonical(evidence['synthetic_constants'])==canonical(contract['synthetic_constants']),'I require my fixed data-only fixture constants.')
 expected=[[r['alias'],r['file'],adoption['readers'][r['file']]['sha256']] for r in loader_plan['expected_execution_order']];check(len(expected)==26 and len({r[1] for r in expected})==20 and evidence['reader_files']==20 and evidence['graph_instances']==26 and evidence['graph_records']==expected,'I require my exact26instance/20file adopted reader graph.')
 direct=evidence['direct_reader_graphs'];check(type(direct) is list and bool(direct),'I require actual independent direct-reader executions.')
 for graph in direct:check(canonical(graph)==canonical([dict(alias=a,file=f,sha256=h) for a,f,h in expected]),'I retain the exact direct graph for every independent request.')
 trace=evidence['api_execution_trace'];allowed={BASE+'/'+n for n in adoption['readers']};check(type(trace) is list and bool(trace) and all(type(p) is str and p in allowed for p in trace) and type(evidence['api_reader_executions']) is int and len(trace)==evidence['api_reader_executions'],'I retain the complete finite API source execution trace.')
 stat_files={BASE+'/'+n for n in ('held_writer.py','detached_identity.py','sample_status.py','forced_sampler.py')};stats=[[p,'ENOENT'] for p in trace if p in stat_files] if version.startswith('3.12.') else [];check(evidence['stat_records']==stats and set(evidence['observed_probe_paths'])<={BASE,BASE.rsplit('/',1)[0],*stat_files} and BASE.rsplit('/',1)[0] in evidence['observed_probe_paths'],'I recompute the exact version-specific finite API stat profile.')
 baseline=evidence['baseline_capture'];old_base=prior['baseline_capture'];check(baseline['complete'] is True and baseline['count']==len(baseline['checks'])==1201 and len(baseline['preserved_raw_checks'])==1269 and len(baseline['preserved_source_data_checks'])==4358,'I preserve all original captured1201+1269+4358assertions.');check(baseline['executable']==worker['executable'] and baseline['version']==version and baseline['optimized'] is worker['optimized'] and baseline['flags']['optimize']==int(worker['optimized']),'I bind captured baseline attribution before excluding named mode fields.');normal_base={k:v for k,v in baseline.items() if k not in MODE_FIELDS};check(canonical(normal_base)==canonical({k:v for k,v in old_base.items() if k not in MODE_FIELDS}),'I retain every historical captured field except named interpreter attribution.')
 positives=evidence['current_public_positives'];check([(r['control'],r['api']) for r in positives]==[(route,api) for route in ROUTES for api in ('raw','document')],'I require twelve actually retained adopted six-route positives.')
 for row in positives:
  schema(row,('api','control','request_sha256','semantic','semantic_sha256','direct_semantic_sha256'),check,'adopted semantic positive');check(row['semantic_sha256']==row['direct_semantic_sha256']==sha(encode(row['semantic'])),'I bind independently direct and actual adopted semantic bytes.');typed(row['api'],row['semantic'],row['control'],contract,plans,check,True);check(row['semantic']['root']['provided_manifest_sha256']==sha(manifest_raw),'I bind every actual fixed semantic positive to the selected current manifest.')
 requests=evidence['public_requests'];old_requests=prior['public_requests'];relations=evidence['historical_epoch_relations'];check(len(requests)==len(old_requests)==48 and len(relations)==16 and evidence['captured_calls']==prior['captured_calls'],'I preserve every historical public request/capture and declared positive rebinding.');relation_index={(r['api'],r['old_request_sha256']):r for r in relations};check(len(relation_index)==16,'I require one unique rebinding per original positive.')
 for old,row in zip(old_requests,requests):
  schema(row,('api','control','request_sha256','outcome','semantic','semantic_sha256'),check,'historical current request');check((row['api'],row['control'],row['outcome'])==(old['api'],old['control'],old['outcome']),'I preserve historical request order and typed outcomes.')
  if row['outcome']=='domain':check(row['semantic'] is None and row['semantic_sha256'] is None,'I preserve a typed original negative without a fabricated result.');continue
  check(row['outcome']=='success' and row['semantic_sha256']==sha(encode(row['semantic'])),'I retain complete current positive semantic bytes.');relation=relation_index[row['api'],old['request_sha256']];schema(relation,('api','control','old_request_sha256','new_request_sha256','old_semantic_sha256','new_semantic_sha256','only_declared_epoch_and_document_changes'),check,'historical rebinding relation');check(relation['control']==row['control'] and relation['new_request_sha256']==row['request_sha256'] and relation['old_semantic_sha256']==old['semantic_sha256'] and relation['new_semantic_sha256']==row['semantic_sha256'] and relation['only_declared_epoch_and_document_changes'] is True,'I bind original/current request and semantic digests.');typed(row['api'],row['semantic'],row['control'],contract,plans,check);epoch(old['semantic'],row['semantic'],row['api'],row['control'],plans,contract,adoption,manifest_raw,check)
 check(evidence['ownership_controls']==prior['ownership_controls'],'I retain the exact27original API ownership controls.')
 domains=[dict(control=r,case='changed control document bytes',direct_and_adopted_domain_refusal=True) for r in ROUTES]+[dict(control=r,case='new composed reported document route',whole_document_qualified=False,reported_envelope_composed=True) for r in ROUTES[:4]];check(canonical(evidence['document_domain_controls'])==canonical(domains),'I retain six adopted domain negatives and four newly composed reported positives.')
 composition=evidence['document_composition_controls'];schema(composition,('controls','sensitivities','real_delegations','fixture_values_are_fixed','full_control_semantics_checked','native_execution','independent_full_reader_checked','whole_main_approved','release_accepted'),check,'document composition controls');check(composition['fixture_values_are_fixed'] is True and all(composition[k] is False for k in ('full_control_semantics_checked','native_execution','independent_full_reader_checked','whole_main_approved','release_accepted')),'I preserve composed-envelope control boundaries.')
 check(canonical(composition['real_delegations'])==canonical([dict(control=r,real_child_calls=6,same_index_object=True,source_uid=1001,controller_pid=100) for r in ROUTES]),'I retain every real delegated child and exact shared-index assertion.')
 check(len(composition['sensitivities'])==25 and {r['control'] for r in composition['controls']}==set(ROUTES),'I retain the complete six-route document/sensitivity census.')
 for row in composition['controls']:check(row['direct_refusal'] is True and type(row['private_reason']) is str and row['private_reason'],'I retain each specifically attributed document refusal.')
 typed_children=[r for r in composition['controls'] if r.get('isolated_helper_guard_sensitivity') is True];check(len(typed_children)==30,'I require all30typed-child dimensions.')
 for row in typed_children:
  for key in ('type_edit','flag_edit'):check(row[key]['inverse_checked'] is True and row[key]['original_sha256']!=row[key]['variant_sha256'],'I retain both exact isolated typed-child guard inverses.')
 for row in composition['sensitivities']:
  check(row['inverse_checked'] is True and row['original_sha256']!=row['variant_sha256'],'I retain every exact document guard inverse.')
  if row['reason']=='six-route publication expansion':check(row['current_policy_accepts'] is True and row['old_policy_refuses'] is (row['control'] in ROUTES[:4]),'I retain the exact old/new six-route publication policy difference.')
  else:check(row['invalid_fixture_only'] is True and row['original_refuses'] is True and row['guard_disabled_admits'] is True,'I retain each isolated same-invalid-document witness.')
 methods=evidence['fixed_run_method_controls'];schema(methods,('kind','positives','controls','sensitivities','source_requests','source_executions','initial_and_final_owner_census','real_owner_verifier_calls','source_cases','document_publications','real_normalizer_and_false_claims','constructor_executed','whole_orchestration_executed','synthetic_uid','native_execution','source_host_authenticated','whole_main_approved','release_accepted'),check,'fixed-run method controls');check(methods['kind']=='fixed_run_control_result_method_models' and methods['real_normalizer_and_false_claims'] is True and methods['synthetic_uid']==1001 and all(type(methods[k]) is int and methods[k]==0 for k in ('real_owner_verifier_calls','source_cases','document_publications')) and all(methods[k] is False for k in ('constructor_executed','whole_orchestration_executed','native_execution','source_host_authenticated','whole_main_approved','release_accepted')),'I grant no constructor/source/owner/native scope to method models.')
 check([r['control'] for r in methods['positives']]==list(ROUTES) and len(methods['sensitivities'])==18,'I retain six actual normalized method positives and eighteen scoped witnesses.')
 source_pins={r['file']:r for r in source_raw['source_executions']};source_keys={(r['requester'],r['line'],r['target']) for r in source_raw['source_requests']}
 for row in methods['source_executions']:check(row['file'] in source_pins and all(row[k]==source_pins[row['file']][k] for k in ('role','bytes','sha256')),'I bind every method-model source instance to the same reviewed source bytes.')
 for row in methods['source_requests']:check((row['requester'],row['line'],row['target']) in source_keys and row['sha256']==source_pins[row['target']]['sha256'],'I retain the closed original source request domain for method models.')
 method_owners={r['ordinal']:r for r in methods['source_executions'] if r['file']=='controller_owner.py'};census=methods['initial_and_final_owner_census'];check(len(method_owners)==len(census)==1 and {r['instance'] for r in census}==set(method_owners) and all(r['registry_count']==0 and type(r['registry_count']) is int and r['provider'] is False and r['name']==method_owners[r['instance']]['name'] and r['sha256']==method_owners[r['instance']]['sha256'] for r in census),'I retain the actual initial/final empty method-model owner instance without calling its verifier.')
 for row in methods['positives']:
  value=row['value'];plan=plans[row['control']];check(set(value)==set(plan['outer_keys']) and type(value['data']) is dict and set(value['data'])==set(plan['data_keys']) and value['data']['owner_manifest_readback']['uid']==1001 and value['data']['owner_manifest_readback']['effective_uid']==1001,'I retain every actual normalized source-shaped method positive.')
 for row in methods['controls']:check(row['published'] is False and row['outcome'] in ('success','refusal') and row['continuation'] is (row['outcome']=='success') and (row['error_type'] is None) is (row['outcome']=='success'),'I retain actual continuation/refusal behavior for every method control.')
 for row in methods['sensitivities']:check(row['invalid_fixture_only'] is True and row['original_refuses'] is True and row['inverse_checked'] is True and row['live_globals_checked'] is True and row['variant_admits'] is (row['control'] in ROUTES[:4] if row['name']=='old two-route UID gate' else True),'I retain each exact method UID/typed-int witness.')
 absence=clone(evidence['isolated_absence_guard']);check(absence['inverse_checked'] is True and len(absence['cases'])==2 and absence['other_guards_standalone_sensitivity_not_claimed'] is True,'I retain only the named isolated absence sensitivity.')
 for row in absence['cases']:
  route=row['route'];positive=next(r for r in source_raw['proofs'][route]['successful_forwarding'] if r['variant']=='selected');normalized=next(r for r in source_projection['proofs'][route]['successful_forwarding'] if r['variant']=='selected');check(row['source_clock_tag']==positive['clock_tag'] and row['source_argument_sha256']==sha(encode(positive['binder']['arguments'])) and row['stub_calls_original']==0 and row['stub_calls_variant']==1 and row['actual_binder_positive'] is True and row['same_bad_scalar'] is True and row['actual_binder_negative_type']=='Refusal','I bind absence sensitivity to the exact raw source clock/binder arguments before normalization.');row['source_argument_sha256']=sha(encode(normalized['binder']['arguments']))
 check(len(evidence['selection_tamper_controls'])==10 and all(r['refused'] is True and r['files_edited'] is False for r in evidence['selection_tamper_controls']),'I retain all selection-only trust-role negatives without file mutation or children.')
 stable={k:v for k,v in evidence.items() if k not in ('baseline_capture','isolated_absence_guard','startup','stat_records')};stable['baseline_capture']=normal_base;stable['isolated_absence_guard']=absence
 return stable

def startup(child,worker,version,check):
 optimized=worker['optimized'];action=child['action'];check(action in ('help','invalid_arguments') and type(child['optimized']) is bool and child['optimized'] is optimized,'I retain exact startup action/optimization attribution.');expected=70 if optimized else (0 if action=='help' else 2)
 check(child['complete'] is True and type(child['returncode']) is int and child['returncode']==expected and child['timed_out'] is False and child['reaped'] is True and child['cleanup_failed'] is False and child['timeout_seconds']==10 and type(child['seconds']) in (int,float) and math.isfinite(child['seconds']) and 0<=child['seconds']<=12 and integer(child['program_bytes'],1) and child['program_bytes']<=65536,'I require the original startup10/2second deadline and65536byte prefix limits.')
 for stream in ('stdout','stderr'):
  raw=bytes.fromhex(child[stream+'_hex']);check(len(raw)<=8192 and sha(raw)==child[stream+'_sha256'],'I bind exact bounded startup output bytes.')
 check(child['attempted']==('missing' if optimized else 'False') and child['entry_snapshot_prefix_only'] is True and all(child[k] is False for k in ('native_execution','caller_outcome_authenticated','source_host_authenticated','independent_full_reader_checked','whole_main_approved','release_accepted')),'I require no native attempt and no broader startup authority.');check(child['actual_executable']==worker['executable'] and child['actual_version']==version and integer(child['pid'],1) and type(child['nonce']) is str and child['nonce'],'I bind actual child executable/version/PID/nonce to its parent worker.')
 return (worker['stage'],worker['mode'],action,child['nonce'])
