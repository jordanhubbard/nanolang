"""I audit one reviewed collection from bounded metadata; I replay no producer."""
from pathlib import Path
import hashlib,json,os,sys,types,resource
D=Path(__file__).resolve().parent;Q=D.parent/'integration';R=Path.cwd();B=D.parent.parent;K='sampler1358-metadata-v2-complete';CHECKS={}
STAGES=('source-model','baseline-clock','baseline-entry','baseline-selector','adopted-api-startup')
AUTHORITY=('native_execution','source_host_authenticated','clock_authenticated','independent_full_reader_checked','whole_main_approved','release_accepted')

def need(ok,label):
 if not ok:raise RuntimeError(label)
 CHECKS[label]=CHECKS.get(label,0)+1
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def file_sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  while True:
   block=stream.read(65536)
   if not block:break
   h.update(block)
 return h.hexdigest()
def bounded(path,cap):
 with Path(path).open('rb') as stream:raw=stream.read(cap+1)
 need(len(raw)<=cap,'I refuse an oversized metadata input '+str(path));return raw
def parse(raw):
 def pairs(items):
  out={}
  for name,value in items:
   if name in out:raise RuntimeError('I refuse duplicate JSON metadata members.')
   out[name]=value
  return out
 def constant(value):raise RuntimeError('I refuse nonfinite metadata constants.')
 return json.loads(raw,object_pairs_hook=pairs,parse_constant=constant)
def read(path,cap=16*1024**2):return parse(bounded(path,cap))
def current_map(before):
 for name,digest in before.items():need(file_sha(D/'current-reviewed-roadmap.txt' if name=='docs/ROADMAP.md' else R/name)==digest,'I require unchanged COMPLETE input '+name)
def load_metadata(name,before):
 need(name in ('readback_publication.py','readback_storage.py','readback_owner.py','readback_source.py','readback_api.py','readback_focused.py'),'I refuse any target outside my finite metadata audit set.');path=D/name;raw=bounded(path,1024**2);need(sha(raw)==before[str(path.relative_to(R))],'I require exact reviewed metadata auditor bytes.');module=types.ModuleType('fourpub1352_metadata_'+name[:-3]);module.__file__=str(path);exec(compile(raw,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize),module.__dict__);return module

def main():
 resource.setrlimit(resource.RLIMIT_FSIZE,(16*1024**2,16*1024**2));resource.setrlimit(resource.RLIMIT_CPU,(150,152))
 need(len(sys.argv)==3 and sys.argv[1]=='sampler1358a20261207','I require the exact frozen original cohort and one fresh metadata output.');label=sys.argv[1];output=Path(sys.argv[2]);plan_=read(D/'plan.json');volume_out=Path('/vol1');need(os.path.ismount(volume_out) and volume_out==volume_out.resolve(strict=True) and output==output.resolve(strict=True) and output.parent==Path(plan_['metadata_output_parent']) and output.stat().st_dev==volume_out.stat().st_dev,'I require my fresh canonical volume-backed metadata destination.')
 iraw=bounded(B/(K+'-invocation.json'),16*1024**2);inv=parse(iraw);rr=bounded(B/(K+'-review.json'),16*1024**2);review=parse(rr)['structured_output'];prompt=bounded(B/(K+'-prompt.txt'),16*1024**2);before=inv['source_before_sha256']
 need(inv['kind']==K and inv['exit_code']==0 and inv['timed_out'] is False and inv['seconds']<900 and inv['sources_unchanged'] is True and before==inv['source_after_sha256'] and inv['tools']==['Read','Glob','Grep'] and inv['restricted'] is True and inv['mcp_servers']==[] and inv['nested_agents_allowed'] is False and inv['source_edits_allowed'] is False,'I require actual completed restricted COMPLETE custody.')
 need(sha(rr)==inv['review_sha256'] and sha(prompt)==inv['prompt_sha256'] and review['verdict']=='approve' and review['scope']=='sampler policy complete metadata and selection controls' and all(f['severity'].lower() in ('low','info','advisory') for f in review['findings']),'I require actual approval before any metadata helper.')
 current_map(before);cfg_raw=bounded(Q/'collection-inputs.json',16*1024**2);cfg=parse(cfg_raw);old_iraw=bounded(B/(plan_['original_broad_review']+'-invocation.json'),16*1024**2);old_inv=parse(old_iraw);old_review_raw=bounded(B/(plan_['original_broad_review']+'-review.json'),16*1024**2);old_review=parse(old_review_raw)['structured_output'];old_before=old_inv['source_before_sha256']
 need(old_inv['kind']==plan_['original_broad_review'] and old_inv['exit_code']==0 and old_inv['timed_out'] is False and old_inv['sources_unchanged'] is True and old_before==old_inv['source_after_sha256'] and old_inv['tools']==['Read','Glob','Grep'] and old_inv['restricted'] is True and old_inv['mcp_servers']==[] and old_inv['nested_agents_allowed'] is False and old_inv['source_edits_allowed'] is False and sha(old_review_raw)==old_inv['review_sha256'] and old_review['verdict']=='approve' and old_review['scope']=='sampler policy integration complete','I bind the actual original broad execution approval.')
 for name,digest in old_before.items():need(file_sha(R/(plan_['old_broad_ledger_alias'] if name=='docs/ROADMAP.md' else name))==digest,'I preserve each exact original broad input with its reviewed ledger alias.')
 focused_inv=read(B/(plan_['focused_review']+'-invocation.json'))
 for name,digest in focused_inv['source_before_sha256'].items():need(file_sha(R/(plan_['focused_ledger_alias'] if name=='docs/ROADMAP.md' else name))==digest,'I preserve each exact focused input with its reviewed ledger alias.')
 interpreter=cfg['interpreters'][sys.version.split()[0]];need(sys.executable==interpreter['executable'] and sys.version==interpreter['sys_version'] and file_sha(sys.executable)==interpreter['executable_sha256'] and sys.flags.isolated==sys.flags.no_site==sys.flags.no_user_site==sys.flags.ignore_environment==sys.flags.dont_write_bytecode==sys.flags.safe_path==1 and sys.flags.optimize==0,'I require my exact pinned isolated normal metadata interpreter.')
 volume=Path(cfg['workspace_volume']);root=Path(cfg['artifact_root'])/label;need(os.path.ismount(volume) and volume==volume.resolve(strict=True) and root==Path(plan_['original_cohort']) and root.is_relative_to(volume) and root==root.resolve(strict=True),'I read only my exact frozen original mounted cohort.');collection=read(root/'collection.json');need(collection['configuration_sha256']==sha(cfg_raw) and collection['review_invocation_sha256']==sha(old_iraw) and collection['input_before']==collection['input_after']==old_before and collection['inputs_unchanged'] is True,'I bind original collection/configuration/custody without replay.')
 reservation=read(D/'reservation.json');need(reservation['review_invocation_sha256']==sha(iraw) and reservation['artifact_root']==str(output) and reservation['retry_allowed'] is False,'I bind my new exclusive metadata reservation.')
 for name,row in cfg['external_entries'].items():need(row['path']==cfg['paths'][name] and file_sha(R/row['path'])==row['sha256']==before[row['path']] and (R/row['path']).stat().st_size==row['bytes'],'I bind each actual current external trust entry.')
 entry=str((B/'selected_epoch.py').relative_to(R));need(file_sha(B/'selected_epoch.py')==file_sha(D/'selected_epoch.before.py.txt')==plan_['current_external_sha256'] and file_sha(B/'four-route-publication-1298/selected_epoch.before.py.txt')=='49ab72d89e403da33fd551a24214486e6d8b31d572a6dd6ac368a36dd1c4db4e','I preserve the actual external predecessor until independent results acceptance.')
 old=read(R/cfg['paths']['prior-owner-landing.json']);allowed={'docs/ROADMAP.md',entry};changed=set()
 for name,digest in old['current_input_sha256'].items():
  path=R/name;relative=str(path.relative_to(R)) if path.is_relative_to(R) else str(path)
  if file_sha(path)!=digest:changed.add(relative);need(relative in allowed,'I refuse undeclared historical input drift '+name)
 need(changed==allowed,'I require exactly declared historical roadmap/current-entry changes.');need(old['current_input_sha256'][entry]==file_sha(B/'four-route-publication-1298/selected_epoch.before.py.txt'),'I bind current-entry historical drift to its exact backup.')
 for group in ('collection_outputs','failed_predecessor_retained_output_sha256','additional_evidence'):
  for name,value in old[group].items():
   digest=value['sha256'] if type(value) is dict else value;need(file_sha(R/name)==digest,'I preserve every historical retained output '+name)
 inventory=read(R/cfg['paths']['selection-inventory.json']);need(len(inventory)==127 and sum(r['bytes'] for r in inventory)==11488520<=16*1024**2,'I require my exact selected127snapshot byte sum.');roles={}
 for row in inventory:need((R/row['path']).stat().st_size==row['bytes']<=row['limit'] and file_sha(R/row['path'])==row['sha256'],'I verify each selected package size/hash/cap.');roles[row['role']]=roles.get(row['role'],0)+1
 need(roles.get('producer:code')==32 and roles.get('producer:data')==65 and roles.get('reader')==20 and roles.get('reader-loader')==roles.get('reader-entry')==roles.get('contract')==roles.get('adoption')==1 and sum(n for k,n in roles.items() if k.startswith('reference:'))==6,'I retain the exact selected source/data/reader decomposition.')
 audits={name:load_metadata('readback_'+name+'.py',before) for name in ('publication','storage','owner','source','api','focused')};admissions={p.name:read(p,65536) for p in root.glob('admission-*.json')};storage_projection=audits['storage'].audit(collection,read(Q/'collection-reservation-1358.json',65536),admissions,cfg,label,str(Q),need)
 def plan(name):return read(D/'api-schema.json') if name=='readback-api-schema.json' else read(R/cfg['paths'][name])
 adoption=plan('adoption.json');source_map=plan('transitive-load-map.json');specs=plan('source-case-table.json')['cases'];sites=plan('source-lease-sites.json');critical=plan('runtime-effect-bindings.json')['critical_model_leases'];source_contract=plan('readback-source-schema.json');api_contract=plan('readback-api-schema.json');route_plan=plan('route-schema-plan.json')['rows'];loader_plan=plan('loader-plan.json');manifest=bounded(R/cfg['paths']['candidate-manifest.json'],1024**2);native=bounded(R/adoption['producer']['native_controller.py']['path'],1024**2);prior_api=plan('prior-owner-api.json')
 expected_program_raw=bounded(Q/'runtime.py',1024**2);declared=str(Q/'runtime.py');expected_program="import sys\n__file__="+repr(declared)+"\nsys.argv=[__file__]+sys.argv[1:]\nexec(compile("+repr(expected_program_raw)+",__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),globals(),globals())\n";projections={};children=[];source_raw={};source_projection={};artifact_hash={};worker_hashes={}
 for row in collection['records']:
  name=row['stage']+'-'+row['mode'];directory=root/name;need(canonical(read(directory/'receipt.json',1024**2))==canonical(row) and row['complete'] is True and row['launched'] is True and row['returncode']==0 and row['reaped'] is True and row['group_empty'] is True and row['timed_out'] is False and row['cleanup_errors']==[] and row['timeout_seconds']==180 and row['cleanup_seconds']==2 and 0<=row['execution_seconds']<=180 and sorted(row['pipe_closed'])==['stderr','stdout'],'I require each original bounded successful owned worker '+name)
  need(set(row['output'])=={'stdout','stderr'},'I require both exact worker pipes.');outputs={}
  for stream,limit in (('stdout',32*1024**2),('stderr',1024**2)):
   raw=bounded(directory/(stream+'.bin'),limit);need(len(raw)==row['output'][stream]['bytes'] and sha(raw)==row['output'][stream]['sha256'],'I bind the exact original worker pipe bytes.');outputs[stream]=raw
  need(outputs['stderr']==b'','I require empty worker stderr.');value=parse(outputs['stdout']);worker_hashes[name]=sha(outputs['stdout']);need(value['complete'] is True and value['stage']==row['stage'] and value['executable']==row['executable'] and value['optimized'] is row['optimized'] and value['flags']['optimize']==int(row['optimized']) and all(value['flags'][k]==1 for k in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment')) and value['first_failure'] is None and all(value[k] is False for k in AUTHORITY),'I retain exact worker attribution and authority boundaries.')
  mode=next(m for m in cfg['modes'] if m['name']==row['mode']);argv=[mode['executable'],'-I','-S','-B','-P']+(['-O'] if mode['optimized'] else [])+['-c',expected_program,row['stage'],str(directory),sha(old_iraw),row['source_artifact_sha256']];need(row['argv']==argv and row['program_sha256']==sha(expected_program.encode()) and len(expected_program.encode())<=65536 and row['cwd']==str(R),'I bind the whole actual worker command to my reviewed snapshot and original flags.')
  if row['stage'].startswith('baseline-'):
   report=value['baseline'];need(report['complete'] is True and report['count']==len(report['checks']),'I preserve an untrimmed historical worker array.')
   if row['stage']=='baseline-clock':need(report['count']==1201 and len(report['preserved_raw_checks'])==1269 and len(report['preserved_source_data_checks'])==4358,'I retain every1201+1269+4358historical assertion.')
   elif row['stage']=='baseline-entry':need(report['count']==2119 and report['direct_controls']==4358,'I retain every2119+4358historical entry assertion.')
   else:
    need(report['count']==205 and len(report['actual_children'])==report['actual_child_count']==2 and report['failed_probe_receipts']==[],'I retain205historical selector assertions and two actual children.')
    for child in report['actual_children']:
     label=('315' if value['version'].startswith('3.15.') else '312')+('-opt' if row['optimized'] else '');expected_child=directory/'historical-runs'/label/(child['action']+'.json');need(child['action'] in ('help','invalid_arguments') and child['path']==str(expected_child),'I bind my exact volume-backed historical child output path.');raw=bounded(expected_child,1024**2);need(sha(raw)==child['sha256'],'I bind every historical child receipt.');children.append(audits['api'].startup(parse(raw),row,value['version'],need))
   historical=[p for p in old['collection_outputs'] if p.endswith('/'+name+'/stdout.bin')];need(len(historical)==1,'I require one actually qualified historical report for this exact mode.');previous=read(R/historical[0],32*1024**2)['baseline'];excluded=('version','executable','optimized','flags','actual_children');normalized={k:v for k,v in report.items() if k not in excluded};need(canonical(normalized)==canonical({k:v for k,v in previous.items() if k not in excluded}),'I preserve every original same-mode historical semantic/monitor field.');need(report['version']==value['version'] and report['executable']==row['executable'] and report['optimized'] is row['optimized'] and report['flags']['optimize']==int(row['optimized']),'I bind historical interpreter attribution before named mode projection.')
   if row['stage']=='baseline-entry':
    files=['/__nanolang_trusted_reader_1346__/readers/'+n for n in ('held_writer.py','detached_identity.py','sample_status.py')];profile_rows=[];stats=[]
    for profile in normalized['per_call_profiles']:
     need(set(profile)=={'executions','stat_records'} and type(profile['executions']) is int and profile['executions'] in (0,3,17),'I preserve every original finite historical per-call execution profile.');expected_stats=[[p,'ENOENT'] for p in files] if value['version'].startswith('3.12.') and profile['executions']==17 else [];need(profile['stat_records']==expected_stats,'I verify each original version-specific historical resolve profile before normalization.');stats.extend(profile['stat_records']);profile_rows.append(dict(executions=profile['executions'],stat_records=[]))
    need(normalized['stat_records']==stats and [e for e in normalized['stat_monitor_events'] if e['outcome']=='ENOENT']==[dict(path=p,outcome=o) for p,o in stats],'I retain every original version-specific successful stat observation before projection.');normalized['per_call_profiles']=profile_rows;normalized['stat_records']=[];normalized['stat_monitor_events']=[e for e in normalized['stat_monitor_events'] if e['outcome']!='ENOENT']
  elif row['stage']=='source-model':
   raw=bounded(directory/'source-model.json',8*1024**2);evidence=parse(raw);need(canonical(evidence)==canonical(value['evidence']) and canonical(value['artifacts'])==canonical({'source-model.json':dict(bytes=len(raw),sha256=sha(raw),cap_bytes=8*1024**2,closed=True,complete=True)}),'I bind the complete closed source artifact/report/descriptor.');artifact_hash[row['mode']]=sha(raw);source_raw[row['mode']]=evidence
   publication=audits['publication'].audit(raw,specs,row['environment']['TMPDIR'],need);owner=audits['owner'].audit(evidence,specs,sites,source_map,critical,need);source=audits['source'].audit(evidence,source_map,specs,adoption,native,source_contract,row,need);source_projection[row['mode']]=source;normalized=dict(publication=publication,owner=owner,source=source)
  else:
   evidence=read(directory/'adopted-api-startup.json',32*1024**2);need(canonical(evidence)==canonical(value['evidence']) and row['source_artifact_sha256']==artifact_hash[row['mode']],'I bind adopted API evidence to its actual same-mode source artifact.');normalized=audits['api'].audit(evidence,route_plan,api_contract,source_raw[row['mode']],source_projection[row['mode']],prior_api,adoption,manifest,loader_plan,row,value['version'],need)
   need([c['action'] for c in evidence['startup']]==['help','invalid_arguments'],'I require both original new startup actions once.')
   for child in evidence['startup']:need(canonical(read(directory/('startup-'+child['action']+'.json'),1024**2))==canonical(child['evidence'])==canonical(child['result']),'I bind every actual new startup receipt.');children.append(audits['api'].startup(child['evidence'],row,value['version'],need))
  projections.setdefault(row['stage'],[]).append(normalized)
 need(set(projections)==set(STAGES) and all(len(v)==4 and all(canonical(r)==canonical(v[0]) for r in v) for v in projections.values()),'I require every closed semantic projection to match across all four modes.')
 need(len(children)==len(set(children))==16,'I require exactly sixteen distinct actual attributed startup attempts.');focused=audits['focused'].audit(plan_,api_contract,read,bounded,file_sha,need);current_map(before);need(os.path.ismount(volume_out) and os.statvfs(volume_out).f_favail>1000 and os.statvfs(output).f_favail>1000 and output.stat().st_dev==volume_out.stat().st_dev,'I require strict mounted allocation admission before my metadata report.');frozen_counts=dict(CHECKS)
 report=dict(complete=True,metadata_only=True,focused=focused,original_review_invocation_sha256=sha(old_iraw),checks=sorted(frozen_counts),check_counts=frozen_counts,count=sum(frozen_counts.values()),unique_check_labels=len(frozen_counts),metadata_check_count_is_not_independent_assertion_count=True,review_invocation_sha256=sha(iraw),review_inputs=len(before),workers=20,startup_children=16,source_cases_per_mode=113,real_owner_calls_per_mode=117,used_queue_views_per_mode=168,source_lease_events_per_mode=3276,storage_admissions=storage_projection,worker_stdout_sha256=worker_hashes,all_four_modes_semantically_equal=True,target_reexecuted=False,native_execution=False,source_host_authenticated=False,clock_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
 with (output/'readback.json').open('x') as out:json.dump(report,out,sort_keys=True,indent=2,allow_nan=False);out.write('\n')
 print(json.dumps(dict(complete=True,count=sum(frozen_counts.values()),workers=20,startup_children=16)))
if __name__=='__main__':
 try:main()
 except BaseException as error:
  print(json.dumps(dict(complete=False,error_type=type(error).__name__,error=str(error)[:2048],last_successful_check=next(reversed(CHECKS),None),target_reexecuted=False)),flush=True)
  raise
