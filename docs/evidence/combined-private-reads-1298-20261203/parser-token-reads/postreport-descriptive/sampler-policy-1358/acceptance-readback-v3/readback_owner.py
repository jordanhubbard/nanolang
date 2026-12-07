"""I audit serialized owner calls and ordered leases; I execute no source or verifier."""
import collections,json,math

OPEN_ERROR='I refuse my standalone owner boundary: an open exit queue.'
CLOCK_ERROR='I require my captured finish-request clock to pass unchanged through q, binder and returned data.'
FORWARD_ERROR='I require my actual retained publication pair unchanged in returned control data.'
CASE_KEYS=frozenset(('route','ordinal','args','kwargs','kind','complete','body_seconds','boundary_seconds','factory_calls','watched_factory_calls','identity_factory_calls','notice_with_queue','queues','unused_outer_queue','direct_targets','source_lease_counts','direct_bindings_entered','direct_bindings_restored','expected_variant_primary','seconds','registry_remaining','registry_identity_retained'))
LEASE_KEYS=frozenset(('file','case','attribute','target','call_span','ast_sha256','entered','restored','entered_sequence','restored_sequence','original_replacement_verified','queue_adapter','binding'))
BINDING_KEYS=frozenset(('checker','role','attribute','kind','entry_slot_present','entered','restored','method_receiver_verified','method_function_verified','static_mro_verified','synthetic'))
QUEUE_KEYS=frozenset(('ordinal','kind','close_calls','control_calls','fileno_calls','raw_counter'))
BOUNDARY_KEYS=frozenset(('case','route','kind','provider_instance','provider_source_sha256','verifier_identity_checked','registry_identity_retained','before','complete'))
CENSUS_KEYS=frozenset(('instance','name','sha256','registry_count','provider'))


def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def integer(value,minimum=0):return type(value) is int and value>=minimum
def schema(value,keys,check,label):check(type(value) is dict and set(value)==set(keys),label+' exact schema')
def clone(value):return json.loads(canonical(value))
def queue(value,check,kind):
 schema(value,QUEUE_KEYS,check,'actual queue');check(integer(value['ordinal'],1) and value['kind']==kind and integer(value['close_calls'],1) and type(value['raw_counter']) is int and value['close_calls']==value['raw_counter']==1 and integer(value['control_calls']) and integer(value['fileno_calls']),'I require one real modeled queue close and exact typed counters.')

def audit(evidence,specs,site_plan,source_map,critical_plan,check):
 owner=evidence['owner_boundary'];schema(owner,('latch','environment','final_owner_census','cases','boundaries','probes','queues','priority_controls','queue_controls','expectation_controls'),check,'owner boundary report');check(canonical(owner['latch'])==canonical(dict(first=None,secondary=[],diagnostics=[])),'I require no hidden source-worker poison.')
 env=owner['environment'];schema(env,('main_thread','active_count','mask','signals'),check,'pre-case environment');check(env['main_thread'] is True and type(env['active_count']) is int and env['active_count']==1 and env['mask']==[] and type(env['signals']) is list and bool(env['signals']),'I retain the exact standalone pre-case baseline.')
 for signal in env['signals']:
  schema(signal,('number','allowed','kind'),check,'pre-case signal');check(integer(signal['number'],1) and signal['allowed'] is True and signal['kind'] in ('default','default-int','ignored'),'I require every recorded default signal disposition.')
 check(len({s['number'] for s in env['signals']})==len(env['signals']),'I retain a unique signal baseline.')
 for key,count in (('queue_controls',10),('priority_controls',11),('expectation_controls',5)):
  rows=owner[key];check(type(rows) is list and len(rows)==count and len({r['name'] for r in rows})==count,'I require the full original owner helper-control census.')
  for row in rows:schema(row,('name','passed'),check,'original owner control');check(type(row['name']) is str and row['passed'] is True,'I retain every passing original owner helper control.')
 cases=owner['cases'];check(len(cases)==len(specs)==113 and len(owner['queues'])==168,'I retain all113cases and168actual queue views.');flattened=[];first_routes={};normalized_cases=[]
 for ordinal,(case,spec) in enumerate(zip(cases,specs),1):
  kind=spec['kind'];expected=kind in ('q-write-substitution','omitted-receipt','post-public-retained-refusal');schema(case,CASE_KEYS|({'primary'} if expected else set()),check,'actual owner case')
  check(integer(case['ordinal'],1) and case['ordinal']==spec['ordinal']==ordinal and all(canonical(case[k])==canonical(spec[k]) for k in ('route','args','kwargs','kind')) and case['complete'] is True,'I require every exact original/extra source invocation in reviewed order.');first_routes.setdefault(case['route'],ordinal)
  check(type(case['registry_remaining']) is int and case['registry_remaining']==0 and case['registry_identity_retained'] is True and case['direct_bindings_entered'] is True and case['direct_bindings_restored'] is True,'I retain actual empty/unchanged owner registry and direct binding assertions.')
  direct=['w.p']+(['i.cap'] if case['route'] in ('live','wrong-parent','nonfatal') else []);check(case['direct_targets']==direct and case['expected_variant_primary'] is expected,'I scope each direct assignment and one-shot primary exactly.')
  if expected:
   schema(case['primary'],('type','message'),check,'expected case primary');wanted='SourceProofError' if kind=='q-write-substitution' else 'ProofError' if kind=='omitted-receipt' else 'RuntimeError';check(case['primary']['type']==wanted and type(case['primary']['message']) is str and (kind!='q-write-substitution' or case['primary']['message']==CLOCK_ERROR) and (kind!='omitted-receipt' or case['primary']['message']==FORWARD_ERROR) and (kind!='post-public-retained-refusal' or case['primary']['message']=='I refuse my retained publication evidence.'),'I require the exact scoped primary family and refusal message.')
  for key in ('seconds','body_seconds','boundary_seconds'):check(type(case[key]) in (int,float) and math.isfinite(case[key]) and case[key]>=0,'I retain finite nonnegative diagnostic-only case times.')
  wanted=spec['expected_distinct_notice_queues'];check(integer(wanted,1) and type(case['queues']) is list and len(case['queues'])==wanted and type(case['factory_calls']) is int and type(case['notice_with_queue']) is int and case['factory_calls']==case['notice_with_queue']==wanted,'I require every actual distinct notice queue and original factory call.')
  identity=case['route'] in ('wrong-parent','nonfatal');check(type(case['watched_factory_calls']) is int and type(case['identity_factory_calls']) is int and case['watched_factory_calls']==(0 if identity else 1) and case['identity_factory_calls']==(wanted if identity else 0),'I distinguish unused outer identity factories from actual per-notice factories.')
  for value in case['queues']:queue(value,check,'source');flattened.append(value)
  counts=[dict(ast_sha256=r['ast_sha256'],expected=r['count'],actual=r['count']) for r in spec['expected_source_lease_activations']];check(canonical(case['source_lease_counts'])==canonical(counts),'I require exact nonvacuous per-site activation counts.')
  normal=clone(case)
  for key in ('seconds','body_seconds','boundary_seconds'):normal.pop(key)
  normalized_cases.append(normal)
 check(canonical(flattened)==canonical(owner['queues']) and [r['ordinal'] for r in flattened]==list(range(1,169)),'I account for every unique actual queue view once in source acquisition order.')
 boundaries=owner['boundaries'];expected_calls=[]
 for spec in specs:
  if first_routes[spec['route']]==spec['ordinal']:expected_calls.append((spec['ordinal'],spec['route'],'expected-open-queue-negative'))
  expected_calls.append((spec['ordinal'],spec['route'],'acknowledgment'))
 check(len(boundaries)==len(expected_calls)==117 and [(r['case'],r['route'],r['kind']) for r in boundaries]==expected_calls,'I require113real acknowledgments plus four exact real open-queue refusals, once and in order.')
 pin=source_map['files']['controller_owner.py']['sha256'];loaded=[r for r in evidence['source_executions'] if r['file']=='controller_owner.py'];instances={r['ordinal']:r for r in loaded};providers=sorted(n for n,r in instances.items() if r['name']=='product_capture_ownership');auxiliary={n for n,r in instances.items() if r['name']=='integrated_standalone_owner'};check(len(loaded)==len(instances)==5 and len(providers)==3 and len(auxiliary)==2 and set(providers)|auxiliary==set(instances) and all(r['sha256']==pin and r['bytes']==source_map['files']['controller_owner.py']['bytes'] and r['role']=='selected-code' for r in loaded),'I retain exactly three pinned providers and two pinned auxiliary owner instances.')
 phase_files={'live':'check_native_live_control.py','alarm':'check_native_alarm_control.py','wrong-parent':'check_native_identity_controls.py','nonfatal':'check_native_identity_controls.py'};entries={file:[r for r in evidence['source_executions'] if r['file']==file] for file in set(phase_files.values())};check(all(len(rows)==1 and rows[0]['sha256']==source_map['files'][file]['sha256'] and rows[0]['role']=='selected-data-explicit-trusted-test' for file,rows in entries.items()),'I derive each owner census phase from its one pinned checker execution.');phase={route:entries[file][0]['ordinal'] for route,file in phase_files.items()};provider_for={'live':providers[0],'alarm':providers[1],'wrong-parent':providers[2],'nonfatal':providers[2]};late=[r['ordinal'] for r in specs if r['kind'] in ('omitted-receipt','post-public-retained-refusal')];check(late==list(range(106,114)),'I require all eight post-import omission and strict cases.');cutoff={r['ordinal']:(None if r['ordinal'] in late else phase[r['route']]) for r in specs};check(providers[0]<=phase['live']<providers[1]<=phase['alarm']<providers[2]<=phase['wrong-parent']==phase['nonfatal'],'I bind the three provider loads to their exact ordered checker phases.')
 def census(rows,provider,empty,cutoff=None):
  check(type(rows) is list and bool(rows) and len({r['instance'] for r in rows})==len(rows),'I require a nonempty unique actual owner-module census.')
  expected_instances=set(instances) if cutoff is None else {n for n in instances if n<=cutoff};check({r['instance'] for r in rows}==expected_instances,'I retain every source-owner instance loaded by this exact provider phase.')
  for row in rows:
   schema(row,CENSUS_KEYS,check,'actual owner instance');check(integer(row['instance'],1) and row['instance'] in instances and row['name']==instances[row['instance']]['name'] and row['sha256']==pin and type(row['provider']) is bool and row['provider'] is (provider==row['instance']) and type(row['registry_count']) is int and row['registry_count']==(int(row['provider']) if not empty else 0),'I bind every actual owner instance, provider and registry count.')
  if provider is not None:check(sum(r['provider'] for r in rows)==1,'I require exactly one observed provider instance.')
 for boundary in boundaries:
  check(boundary['provider_instance']==provider_for[boundary['route']],'I bind each route to its actual ordered source-owner module phase.');negative=boundary['kind']=='expected-open-queue-negative';schema(boundary,BOUNDARY_KEYS|({'error_type','error_message','registry_after'} if negative else {'after'}),check,'actual real verifier call');check(integer(boundary['provider_instance'],1) and boundary['provider_source_sha256']==pin and boundary['verifier_identity_checked'] is True and boundary['registry_identity_retained'] is True,'I preserve actual selected verifier/registry identity assertions.');census(boundary['before'],boundary['provider_instance'],False,cutoff[boundary['case']])
  if negative:check(boundary['complete'] is False and boundary['error_type']=='RuntimeError' and boundary['error_message']==OPEN_ERROR and type(boundary['registry_after']) is int and boundary['registry_after']==1,'I require the exact actual open-queue refusal without releasing its owner.')
  else:check(boundary['complete'] is True,'I require an actual completed real acknowledgment.');census(boundary['after'],boundary['provider_instance'],True,cutoff[boundary['case']])
 probes=owner['probes'];check(len(probes)==4 and [(r['case'],r['route']) for r in probes]==[(n,r) for r,n in first_routes.items()],'I probe exactly the first source case of each route.')
 for n,probe in enumerate(probes,1):
  schema(probe,('case','route','refusal','registry_retained','original_queue_restored','probe'),check,'open-queue probe');check(probe['registry_retained'] is True and probe['original_queue_restored'] is True,'I restore the actual original queue without clearing its real owner.');queue(probe['probe'],check,'probe');check(probe['probe']['ordinal']==n,'I retain every distinct independent probe queue.');expected=dict(first=dict(sequence=1,type='RuntimeError',message=OPEN_ERROR,stage='expected-open-queue-negative',case=probe['case']),secondary=[],diagnostics=[]);check(canonical(probe['refusal'])==canonical(expected),'I retain only the exact isolated open-queue refusal, never source-worker poison.')
 census(owner['final_owner_census'],None,True);check({r['instance'] for r in owner['final_owner_census']}==set(instances),'I census every executed source-owner instance at worker end.')
 leases=evidence['source_leases'];site_rows=site_plan['rows'];sites={(r['file'],r['ast_sha256']):r for r in site_rows};check(len(sites)==len(site_rows)==32 and len(leases)==sum(r['count'] for s in specs for r in s['expected_source_lease_activations'])==1638,'I require all exact32source sites and1638actual activations.');actual=collections.Counter();events=[]
 for identity,row in enumerate(leases):
  schema(row,LEASE_KEYS,check,'actual source lease');check(integer(row['case'],1) and row['case']<=113 and (row['file'],row['ast_sha256']) in sites,'I require one exact reviewed source site and current case.');site=sites[row['file'],row['ast_sha256']];spec=specs[row['case']-1];file='check_native_identity_controls.py' if spec['route'] in ('wrong-parent','nonfatal') else 'check_native_'+spec['route']+'_control.py';check(row['file']==site['file']==file and all(canonical(row[k])==canonical(site[k]) for k in ('attribute','target','call_span')) and row['entered'] is True and row['restored'] is True and row['original_replacement_verified'] is True,'I bind the actual source replacement and restoration to its reviewed AST site.')
  adapted=file=='check_native_identity_controls.py' and row['attribute']=='make_queue';check(row['queue_adapter'] is adapted,'I adapt only the exact original per-notice identity queue factory.')
  binding=row['binding'];schema(binding,BINDING_KEYS,check,'actual source binding');role='pump' if site['target']=='m.pump' and site['attribute']=='tick' else 'selector' if site['target']=='m.pump.selector' and site['attribute']=='select' else 'stored';inherited=role!='stored';check(binding['checker']==file and binding['role']==role and binding['attribute']==row['attribute'] and binding['kind']==('inherited' if inherited else 'stored') and binding['entry_slot_present'] is (not inherited) and binding['entered'] is True and binding['restored'] is True and binding['synthetic'] is False and all(binding[k] is inherited for k in ('method_receiver_verified','method_function_verified','static_mro_verified')),'I require the exact stored or inherited function/receiver/MRO binding schema.')
  check(integer(row['entered_sequence'],1) and integer(row['restored_sequence'],1) and row['entered_sequence']<row['restored_sequence'],'I retain distinct actual source entry and post-mock-restoration events.');events.extend(((row['entered_sequence'],'enter',identity),(row['restored_sequence'],'exit',identity)));actual[row['case'],row['ast_sha256']]+=1
 check(sorted(n for n,kind,identity in events)==list(range(1,3277)),'I require all3276actual source lease events with no duplicate or missing sequence.');stack=[];closed_cases=set();current=None
 for n,kind,identity in sorted(events):
  row=leases[identity]
  if kind=='enter':
   if row['case']!=current:
    check(not stack and row['case'] not in closed_cases,'I begin each case only after its prior source leases close.');closed_cases.add(current);current=row['case']
   stack.append(identity)
  else:check(bool(stack) and stack[-1]==identity,'I independently reconstruct actual global LIFO source restoration.');stack.pop()
 check(not stack,'I require an empty reconstructed source lease stack.')
 for spec in specs:
  for row in spec['expected_source_lease_activations']:check(actual[spec['ordinal'],row['ast_sha256']]==row['count'],'I recompute every per-case source-site activation count independently.')
 effect=evidence['effects'];watch=[r for r in critical_plan if r['file']=='check_watched_pump.py'];watch_sites={r['attribute']:r for r in watch};check(len(watch_sites)==5,'I retain all five unchanged watched-model critical sites.');counts=collections.Counter();stack=[]
 for row in effect['model_rebinds']:
  if row['kind']=='enter':
   schema(row,('file','function','ast_call_index','observed_call_line','attribute','kind','case','original_factory_verified','installed_factory_wrapper'),check,'watched-model lease entry');check(row['file']=='check_watched_pump.py' and row['function']=='model' and integer(row['case'],1) and row['case']<=113 and row['attribute'] in watch_sites and row['ast_call_index']==watch_sites[row['attribute']]['ast_call_index'] and type(row['observed_call_line']) is int,'I retain one exact original watched critical patch.');is_queue=row['attribute']=='make_queue';check(row['original_factory_verified'] is is_queue and row['installed_factory_wrapper'] is is_queue,'I verify the original watched factory at installation, independently of whether identity uses it.');stack.append(row);counts[row['case'],row['attribute']]+=1
  else:
   schema(row,('attribute','kind','restoration_checked'),check,'watched-model lease exit');check(row['kind']=='exit' and row['restoration_checked'] is True and bool(stack) and stack[-1]['attribute']==row['attribute'],'I reconstruct unchanged watched-model global LIFO restoration.');stack.pop()
 check(not stack and sum(counts.values())==565 and all(counts[n,a]==1 for n in range(1,114) for a in watch_sites),'I retain all565original watched critical leases, including113unused-or-used watched queue installations.')
 normalized=clone(owner);normalized['cases']=normalized_cases
 return dict(owner=normalized,source_leases=leases,watched_model_rebinds=effect['model_rebinds'],source_identity_assertions_independently_authenticated=False,source_lease_events=3276,real_verifier_calls=117,used_queue_views=168,native_execution=False,whole_main_approved=False,release_accepted=False)
