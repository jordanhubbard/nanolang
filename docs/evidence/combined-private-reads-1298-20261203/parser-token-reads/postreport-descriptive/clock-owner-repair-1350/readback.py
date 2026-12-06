"""I read reviewed inputs and serialized collection evidence; I execute no target."""
from pathlib import Path
import hashlib,json,sys
D=Path(__file__).resolve().parent;R=Path.cwd();B=D.parent;K='owner1350-complete';checks=[]
def need(ok,label):
 if not ok:raise RuntimeError(label)
 checks.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(v):return json.dumps(v,sort_keys=True,allow_nan=False).encode()
def read(path):return json.loads(Path(path).read_bytes())
def main():
 need(len(sys.argv)==2 and sys.argv[1].isalnum(),'I require one attributed collection label.');root=D/'runs'/sys.argv[1];collection=read(root/'collection.json');iraw=(B/(K+'-invocation.json')).read_bytes();i=json.loads(iraw);rr=(B/(K+'-review.json')).read_bytes();review=json.loads(rr)['structured_output'];pr=(B/(K+'-prompt.txt')).read_bytes();before=i['source_before_sha256']
 need(i['kind']==K and i['exit_code']==0 and not i['timed_out'] and i['sources_unchanged'] is True and before==i['source_after_sha256'] and i['tools']==['Read','Glob','Grep'] and i['restricted'] is True and i['mcp_servers']==[] and i['nested_agents_allowed'] is False and i['source_edits_allowed'] is False,'I require my actual restricted completed review.')
 need(sha(iraw)==collection['review_invocation_sha256'] and sha(rr)==i['review_sha256'] and sha(pr)==i['prompt_sha256'] and review['verdict']=='approve' and 'modeled owner-boundary repair complete' in review['scope'] and all(f['severity'].lower() in ('low','info','advisory') for f in review['findings']),'I require actual review custody and approval.')
 for path,h in before.items():need(sha((R/path).read_bytes())==h,'I require unchanged review input '+path)
 cfg=read(D/'collection-inputs.json');need(collection['complete'] is True and collection['retries']==0 and collection['worker_seconds']==180 and collection['worker_count']==20 and collection['startup_child_count']==16 and collection['input_before']==collection['input_after']==before and collection['inputs_unchanged'] is True,'I require my unchanged single fixed collection.')
 for name,row in cfg['external_entries'].items():need(len((R/row['path']).read_bytes())==row['bytes'] and sha((R/row['path']).read_bytes())==row['sha256']==before[row['path']],'I require actual COMPLETE pins for external trust code '+name)
 old=read(R/cfg['paths']['prior-landing-receipt.json']);need(old['count']==len(old['sha256'])==2592,'I require my complete prior2592-input custody.');changed=[p for p,h in old['sha256'].items() if sha((R/p).read_bytes())!=h];need(changed==['docs/ROADMAP.md'],'I preserve every old sealed input except my declared roadmap update.')
 inventory=read(R/cfg['paths']['selection-inventory.json']);need(len(inventory)==125 and sum(r['bytes'] for r in inventory)==11438242,'I require my exact125-snapshot inventory and byte sum.')
 roles={}
 for row in inventory:
  raw=(R/row['path']).read_bytes();need(len(raw)==row['bytes']<=row['limit'] and sha(raw)==row['sha256'],'I require selected source/data inventory bytes '+row['path']);roles[row['role']]=roles.get(row['role'],0)+1
 need(roles.get('producer:code')==31 and roles.get('producer:data')==65 and roles.get('reader')==19 and roles.get('reader-loader')==roles.get('reader-entry')==roles.get('contract')==roles.get('adoption')==1 and sum(n for k,n in roles.items() if k.startswith('reference:'))==6,'I require my96+19+1+1+6+1+1 decomposition.')
 seal=read(R/cfg['paths']['prior-failed-seal.json']);need(seal['collection_complete'] is False,'I retain my failed predecessor as failed.')
 for group in ('current_input_sha256','retained_output_sha256'):
  for path,h in seal[group].items():
   if path=='docs/ROADMAP.md' or path==str(R/'docs/ROADMAP.md'):continue
   need(sha((R/path).read_bytes())==h,'I preserve failed predecessor custody '+path)
 expected_order=[(s,m['name']) for s in cfg['stages'] for m in cfg['modes']];need([(r['stage'],r['mode']) for r in collection['records']]==expected_order,'I require all twenty fixed workers in reviewed order, once.')
 results={};children=[];perstage={};artifacts={}
 for row in collection['records']:
  name=row['stage']+'-'+row['mode'];directory=root/name;need(read(directory/'receipt.json')==row and row['complete'] is True and row['returncode']==0 and row['reaped'] is True and row['group_empty'] is True and row['timed_out'] is False and not row['cleanup_errors'] and row['timeout_seconds']==180 and row['cleanup_seconds']==2 and row['execution_seconds']<=180 and sorted(row['pipe_closed'])==['stderr','stdout'],'I require bounded successful owned worker '+name)
  for stream,info in row['output'].items():
   raw=(directory/(stream+'.bin')).read_bytes();need(len(raw)==info['bytes'] and sha(raw)==info['sha256'] and len(raw)<=(32*1024**2 if stream=='stdout' else 1024**2),'I require exact raw output '+name+' '+stream)
  need(row['output']['stderr']['bytes']==0,'I require empty worker stderr '+name);value=read(directory/'stdout.bin');results[name]=value
  need(value['complete'] is True and value['stage']==row['stage'] and value['executable']==row['executable'] and value['optimized']==row['optimized'] and value['flags']['optimize']==int(row['optimized']) and all(value['flags'][k]==1 for k in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment')),'I require actual worker attribution '+name)
  need(all(value[k] is False for k in ('native_execution','source_host_authenticated','clock_authenticated','independent_full_reader_checked','whole_main_approved','release_accepted')),'I preserve worker authority bounds '+name)
  at=row['argv'].index('-c');program=row['argv'][at+1];need(sha(program.encode())==row['program_sha256'] and len(program.encode())<=65536 and row['argv'][at+3]==str(directory) and row['argv'][at+4]==sha(iraw),'I require the attributed reviewed worker snapshot prefix '+name)
  mode=next(m for m in cfg['modes'] if m['name']==row['mode']);need(row['argv'][:at]==[mode['executable'],'-I','-S','-B','-P']+(['-O'] if mode['optimized'] else []),'I require my actual reviewed interpreter flags '+name)
  if row['stage'].startswith('baseline-'):
   report=value['baseline'];need(report['complete'] is True and report['count']==len(report['checks']),'I require an untrimmed predecessor array '+name)
   if row['stage']=='baseline-clock':need(report['count']==1201 and len(report['preserved_raw_checks'])==1269 and len(report['preserved_source_data_checks'])==4358,'I require all unchanged clock/predecessor assertions '+name)
   elif row['stage']=='baseline-entry':need(report['count']==2119 and report['direct_controls']==4358,'I require all unchanged reusable-entry assertions '+name)
   else:
    need(report['count']==205 and report['actual_child_count']==len(report['actual_children'])==2 and report['failed_probe_receipts']==[],'I require all unchanged selector assertions '+name)
    for child in report['actual_children']:
     raw=(R/child['path']).read_bytes();need(sha(raw)==child['sha256'],'I require historical probe custody '+name);children.append((row,read(R/child['path'])))
   normalized=dict(count=report['count'],checks=report['checks']);perstage.setdefault(row['stage'],[]).append(normalized)
  elif row['stage']=='source-model':
   evidence=value['evidence'];raw=(directory/'source-model.json').read_bytes();need(len(raw)<=8*1024**2 and value['artifacts']=={'source-model.json':dict(bytes=len(raw),sha256=sha(raw),cap_bytes=8*1024**2,closed=True,complete=True)} and json.loads(raw)==evidence and value['first_failure'] is None,'I require bounded closed source artifact/report/descriptor equality '+name);artifacts[row['mode']]=sha(raw)
   need(len(evidence['original_cases']['live'])==6 and len(evidence['original_cases']['alarm'])==21 and len(evidence['source_variants'])==2 and {v['route'] for v in evidence['source_variants']}=={'live','alarm'},'I require full original source matrices and both forwarding sensitivities '+name)
   for variant in evidence['source_variants']:need(variant['live_global_namespace_checked'] is True and variant['inverse_checked'] is True and variant['failed_only_new_forwarding_assertion'] is True and variant['selected_candidate_edited'] is False,'I require an exact private source substitution '+name)
   for route,proof in evidence['proofs'].items():
    need(len(proof['successful_forwarding'])>=2,'I require nonvacuous tagged source positives '+name+route)
    for good in proof['successful_forwarding']:
     t=good['clock_tag']['value'];need(type(t) is int and t==good['returned_finish']==good['q']['finish']==good['binder']['finish_local']==good['binder']['arguments']['finish_request_ns'] and good['q']['deadline']==t+2*10**9 and good['q']['write_before']>t and good['clock_tag']['route']==route and good['clock_tag']['line']==(919 if route=='live' else 1277) and good['exact_source_capture_forwarded'] is True,'I require actual captured clock provenance within my source model '+name+route)
   effect=evidence['effect_report'];need(effect['guard_registered'] is True and effect['blocked_actual_effects']==[] and len(effect['safe_tests'])==4 and bool(effect['safe_refusals']) and effect['secondary_errors']==[] and len(effect['audit_synthetic_refusals'])==11 and effect['owned_fds_restored'] is effect['threads_signals_restored'] is effect['final_guard_bindings_checked'] is True,'I require before-effect refusal and restored state '+name)
   owner=evidence['owner_boundary'];need(owner['latch']==dict(first=None,secondary=[],diagnostics=[]),'I retain no hidden source-worker poison '+name)
   env=owner['environment'];need(env['main_thread'] is True and env['active_count']==1 and env['mask']==[] and env['signals'] and all(r['allowed'] is True for r in env['signals']),'I require my read-only pre-case environment baseline '+name)
   for key,count in (('queue_controls',10),('priority_controls',11),('expectation_controls',5)):
    controls=owner[key];need(len(controls)==count and len({r['name'] for r in controls})==count and all(r['passed'] is True for r in controls),'I require all helper controls '+key+' '+name)
   table=read(R/cfg['paths']['owner-case-table.json'])['cases'];need(len(owner['cases'])==len(table)==len(owner['queues'])==31 and len(owner['boundaries'])==33 and len(owner['probes'])==2,'I require31source cases/queues and33real verifier calls '+name)
   for case,spec,queue in zip(owner['cases'],table,owner['queues']):
    need(all(case[k]==spec[k] for k in ('route','ordinal','args','kwargs','kind')) and case['complete'] is True and case['registry_remaining']==0 and case['registry_identity_retained'] is True and case['factory_calls']==case['notice_with_queue']==1 and case['queue']==queue and queue['close_calls']==queue['raw_counter']==1 and type(queue['raw_counter']) is int,'I require exact per-case original state, queue and real acknowledgment '+name)
    need(all(type(case[k]) in (int,float) and case[k]>=0 for k in ('seconds','body_seconds','boundary_seconds')),'I retain diagnostic-only case times '+name)
    expected=spec['kind']=='q-write-substitution';need(case['expected_variant_primary'] is expected and ('primary' in case) is expected and (not expected or case['primary']['type']=='SourceProofError'),'I scope my expected primary to one variant case '+name)
   acks=[r for r in owner['boundaries'] if r['kind']=='acknowledgment'];negatives=[r for r in owner['boundaries'] if r['kind']=='expected-open-queue-negative'];need(len(acks)==31 and len(negatives)==2 and [r['case'] for r in acks]==list(range(1,32)),'I require every real verifier call once '+name)
   owner_pin=read(R/cfg['paths']['transitive-load-map.json'])['files']['controller_owner.py']['sha256']
   for boundary in owner['boundaries']:
    need(boundary['verifier_identity_checked'] is boundary['registry_identity_retained'] is True and boundary['provider_source_sha256']==owner_pin and sum(r['registry_count'] for r in boundary['before'])==1 and all(r['sha256']==owner_pin and r['registry_count']==int(r['provider']) for r in boundary['before']),'I bind the actual verifier to every owner-module instance '+name)
    if boundary['kind']=='acknowledgment':need(boundary['complete'] is True and all(r['registry_count']==0 for r in boundary['after']),'I require actual successful all-empty owner boundaries '+name)
    else:need(boundary['complete'] is False and boundary['error_type']=='RuntimeError' and boundary['error_message']=='I refuse my standalone owner boundary: an open exit queue.' and boundary['registry_after']==1,'I require my exact real open-queue refusal '+name)
   need({r['route'] for r in negatives}=={'live','alarm'} and [r['case'] for r in negatives]==[1,9],'I probe the unique queue after my first original case per route '+name)
   for probe in owner['probes']:need(probe['registry_retained'] is probe['original_queue_restored'] is True and probe['probe']['close_calls']==probe['probe']['raw_counter']==1 and probe['refusal']['first']['type']=='RuntimeError' and probe['refusal']['secondary']==[],'I retain the isolated exact probe and original queue restoration '+name)
   final=owner['final_owner_census'];source_owners={r['ordinal'] for r in evidence['source_executions'] if r['file']=='controller_owner.py'};need(final and {r['instance'] for r in final}==source_owners and all(r['registry_count']==0 and r['sha256']==owner_pin for r in final),'I census every executed owner instance at worker end '+name)
   enters=[r for r in effect['model_rebinds'] if r['kind']=='enter' and r['attribute']=='make_queue'];need(len(enters)==31 and [r['case'] for r in enters]==list(range(1,32)) and all(r['original_factory_verified'] is r['installed_factory_wrapper'] is True and r['ast_call_index']==2 for r in enters),'I retain every exact original/installed queue-factory lease '+name)
   need(all(r['restoration_checked'] is True for r in effect['model_rebinds'] if r['kind']=='exit'),'I require checked LIFO restoration for every critical lease '+name)
   for route,report in evidence['original_matrices'].items():
    need(evidence['original_prefix_sha256'][route]==[sha(encode(row)) for row in report['controls']] and evidence['extra_append_counts'][route]>0,'I preserve exact original report prefixes before separate extras '+name)
   source_map=read(R/cfg['paths']['transitive-load-map.json']);keys={(r['requester'],r['line'],r['target']) for r in source_map['runtime_request_keys']}
   for request in evidence['source_requests']:need((request['requester'],request['line'],request['target']) in keys and request['sha256']==source_map['files'][request['target']]['sha256'],'I require a closed reviewed source import '+name)
   for instance in evidence['source_executions']:need(instance['sha256']==source_map['files'][instance['file']]['sha256'] and instance['role']==source_map['files'][instance['file']]['role'],'I require exact source-instance custody '+name)
   normalized_owner=json.loads(encode(owner));
   for case in normalized_owner['cases']:
    for key in ('seconds','body_seconds','boundary_seconds'):case.pop(key)
   normalized=dict(owner=normalized_owner,prefixes=evidence['original_prefix_sha256'],extra_appends=evidence['extra_append_counts'],matrices=evidence['original_matrices'],variants=[{k:v for k,v in r.items() if k!='source_clock_tag'} for r in evidence['source_variants']],requests=evidence['source_requests'],executions=evidence['source_executions']);perstage.setdefault(row['stage'],[]).append(normalized)
  else:
   evidence=value['evidence'];need(read(directory/'adopted-api-startup.json')==evidence and row['source_artifact_sha256']==artifacts[row['mode']],'I require adopted API/source artifact custody '+name)
   need(evidence['raw_routes_checked']==6 and evidence['whole_documents_checked']==['forced','held-writer'] and evidence['other_four_whole_documents_checked'] is False and evidence['reader_files']==19 and evidence['graph_instances']==len(evidence['graph_records'])==25,'I require the exact adopted route and graph boundaries '+name)
   positives={}
   for request in evidence['public_requests']:
    if request['outcome']=='domain':need(request['semantic'] is None,'I retain a typed negative without a result '+name);continue
    result=request['semantic'];need(sha((json.dumps(result,sort_keys=True,allow_nan=False)+'\n').encode())==request['semantic_sha256'],'I require serialized semantic custody '+name)
    raw=result if request['api']=='raw' else result['lifecycle'];route=request['control'];trues={'reported_query_relations_match','reported_retained_order_relations_match'}|({'reported_original_finish_request_bound'} if route in ('live','alarm') else set())
    need(all(raw[f] is (f in trues) for f in cfg['raw_flags']),'I preserve every serialized raw authority flag '+name+route)
    obligations=cfg['raw_pending']+(['reported_original_finish_request_requires_source_host_clock_authentication'] if route in ('live','alarm') else [])+(['four_route_publication_readback_not_checked'] if route in ('live','wrong-parent','nonfatal','alarm') else [])
    need(raw['obligations']==obligations,'I preserve exact per-route obligations '+name+route);positives.setdefault(request['api'],set()).add(route)
   need(positives=={'raw':{'live','wrong-parent','nonfatal','alarm','forced','held-writer'},'document':{'forced','held-writer'}},'I require all adopted positive route families '+name)
   absence=evidence['isolated_absence_guard'];need(absence['inverse_checked'] is True and len(absence['cases'])==2 and all(c['stub_calls_original']==0 and c['stub_calls_variant']==1 and c['actual_binder_positive'] is True and c['same_bad_scalar'] is True for c in absence['cases']),'I distinguish isolated absence sensitivity from real binder rejection '+name)
   for child in evidence['startup']:need(read(directory/('startup-'+child['action']+'.json'))==child['evidence']==child['result'],'I require new startup receipt custody '+name);children.append((row,child['evidence']))
   normalized=dict(public_requests=evidence['public_requests'],document_domain=evidence['document_domain_controls'],ownership=evidence['ownership_controls'],graph=evidence['graph_records'],selection=evidence['selection'],selection_tamper=evidence['selection_tamper_controls']);perstage.setdefault(row['stage'],[]).append(normalized)
 for stage,values in perstage.items():need(len(values)==4 and all(v==values[0] for v in values),'I require matching four-mode semantic arrays '+stage)
 need(len(children)==16 and len({(r['stage'],r['mode'],c['action'],c['nonce']) for r,c in children})==16,'I require exactly sixteen distinct attributed startup attempts.')
 for row,c in children:
  optimized=row['optimized'];expected=70 if optimized else (0 if c['action']=='help' else 2)
  need(c['complete'] is True and c['returncode']==expected and c['timed_out'] is False and c['reaped'] is True and c['cleanup_failed'] is False and c['timeout_seconds']==10 and c['seconds']<=12 and c['program_bytes']<=65536 and len(bytes.fromhex(c['stdout_hex']))<=8192 and len(bytes.fromhex(c['stderr_hex']))<=8192 and c['attempted']==('missing' if optimized else 'False'),'I require actual bounded snapshot-only startup without native entry '+row['mode'])
 report=dict(complete=True,checks=checks,count=len(checks),review_inputs=len(before),workers=20,startup_children=16,cohort=str(root),native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
 with (root/'readback.json').open('x') as out:json.dump(report,out,indent=2,sort_keys=True);out.write('\n')
 print(json.dumps(dict(complete=True,count=len(checks),workers=20,startup_children=16)))
if __name__=='__main__':main()
