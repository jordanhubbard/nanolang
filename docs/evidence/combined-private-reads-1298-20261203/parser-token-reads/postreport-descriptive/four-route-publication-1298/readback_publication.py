"""I inspect serialized publication evidence independently; I execute no producer."""
import base64,binascii,collections,errno,hashlib,json,zlib
from pathlib import PurePosixPath

MANIFEST_CAP=32*1024**2
COMPRESSED_CAP=5*1024**2
TABLE_CAP=7*1024**2
RECEIPT_CAP=8*1024**2
PUBLIC_RECEIPT_FIELDS=('bytes','sha256','source_host_identity_checked','caller_bytes_checked','zip_readback_checked')
STORAGE_KEYS=frozenset(('path','published','error','temporary_path','temporary_removed','nlink','bytes','sha256','device','inode'))
RECEIPT_KEYS=frozenset(('schema','path','bytes','sha256','device','inode','mode','uid','gid','nlink','effective_uid','source_host_identity_checked','caller_bytes_checked','zip_readback_checked'))
BASE_CASE_KEYS=frozenset(('ordinal','route','kind','public','retained','forward_attempted','forwarded','strict_oracle','prepared_calls','forbidden_reaches','complete'))
STRICT_KEYS=frozenset(('error_attributes','cleanup_snapshot','manifest_snapshot','cached_storage_snapshot','custody','source_already_closed','model_post_yield_skipped','post_propagation_file_reads'))
NORMAL_EVENT_KEYS=frozenset(('input','complete','sentinel_inserted','sentinel_removed','stable_policy_values','storage_bytes','receipt_bytes','raw_manifest_bytes','size_matches_actual_bytes','storage_snapshot','receipt_snapshot','public_return_matches_retained_projection'))
STRICT_EVENT_KEYS=frozenset(('input','complete','sentinel_inserted','sentinel_removed','error_type','error_message'))
CUSTODY_KEYS=frozenset(('owner_closed','pending_signal','model_finalized','model_root','model_root_exists','model_root_absence_errno','prepared_calls','children','used_queues'))
POLICY_KEYS=('mode','nlink','uid','gid','effective_uid')
STRICT_MESSAGE='I refuse my retained publication evidence.'
ROUTE_TARGET={'live':'live_fixture_control','wrong-parent':'identity_fixture_control','nonfatal':'identity_fixture_control','alarm':'alarm_fixture_control'}

def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def integer(value,minimum=0):return type(value) is int and value>=minimum
def schema(value,keys,check,label):check(type(value) is dict and set(value)==set(keys),label+' exact schema')
def parse(raw,check,label):
 def pairs(items):
  result={}
  for key,value in items:
   check(key not in result,label+' unique JSON member');result[key]=value
  return result
 def constant(value):check(False,label+' finite JSON numbers')
 try:return json.loads(raw,object_pairs_hook=pairs,parse_constant=constant)
 except (ValueError,UnicodeError,RecursionError):check(False,label+' valid bounded JSON')

class Snapshots:
 """I retain decoded metadata only; each raw decode has its own bounded buffer."""
 def __init__(self,rows,check):
  self.rows=rows;self.check=check;self.facts={};self.used=set();check(type(rows) is dict and bool(rows),'I require a nonempty publication blob table.');check(len(encode(rows))<=TABLE_CAP,'I require the independent aggregate blob-table cap.')
  for digest in rows:
   raw=self.raw(digest);value=parse(raw,check,'publication blob');check(type(value) is dict and encode(value)==raw,'I require each exact canonical JSON-projection snapshot.');self.facts[digest]=dict(bytes=len(raw),sha256=sha(raw))
 def raw(self,digest):
  check=self.check;check(type(digest) is str and len(digest)==64 and all(c in '0123456789abcdef' for c in digest) and digest in self.rows,'I require an actual lowercase snapshot address.');row=self.rows[digest]
  schema(row,('bytes','sha256','encoding','compressed_bytes','compressed_sha256','payload'),check,'publication blob')
  check(integer(row['bytes'],1) and row['bytes']<=MANIFEST_CAP and integer(row['compressed_bytes'],1) and row['compressed_bytes']<=COMPRESSED_CAP,'I require independent raw/compressed blob bounds.');check(row['sha256']==digest and row['encoding']=='zlib-base64' and type(row['payload']) is str and type(row['compressed_sha256']) is str,'I require the addressed lossless encoding.')
  check(len(row['payload'])<=4*((COMPRESSED_CAP+2)//3) and len(encode(row))<=TABLE_CAP,'I require encoded row/base64 bounds before decode.')
  try:packed=base64.b64decode(row['payload'],validate=True)
  except (ValueError,binascii.Error):check(False,'I refuse invalid snapshot base64.')
  check(base64.b64encode(packed).decode('ascii')==row['payload'],'I require canonical snapshot base64.');check(len(packed)==row['compressed_bytes'] and sha(packed)==row['compressed_sha256'],'I independently bind compressed bytes and digest.')
  stream=zlib.decompressobj()
  try:raw=stream.decompress(packed,row['bytes']+1)
  except zlib.error:check(False,'I refuse invalid snapshot zlib bytes.')
  check(stream.eof and not stream.unused_data and not stream.unconsumed_tail,'I require one complete bounded stream without tails.');check(len(raw)==row['bytes'] and sha(raw)==digest,'I independently bind decoded byte length and digest.');return raw
 def ref(self,digest):
  self.check(type(digest) is str and digest in self.facts,'I require a validated snapshot reference.');self.used.add(digest);return self.facts[digest]
 def value(self,digest):
  self.ref(digest);return parse(self.raw(digest),self.check,'referenced snapshot')

def storage(value,path,manifest,check):
 schema(value,STORAGE_KEYS,check,'actual retained storage')
 check(type(path) is str and value['path']==path and value['published'] is True and value['error'] is None and value['temporary_removed'] is True,'I require the exact clean retained-storage state.')
 check(value['temporary_path'] is None or type(value['temporary_path']) is str,'I retain typed temporary-path metadata.')
 check(integer(value['nlink'],1) and value['nlink']==1 and integer(value['bytes'],1) and value['bytes']==manifest['bytes'] and value['sha256']==manifest['sha256'],'I bind storage to independently decoded manifest bytes.')
 check(integer(value['device']) and integer(value['inode'],1),'I retain exact typed storage stat values.')

def receipt(value,retained,path,manifest,check):
 schema(value,RECEIPT_KEYS,check,'actual readback receipt');check(integer(value['schema'],1) and value['schema']==1 and integer(value['mode']) and value['mode']==0o100600 and integer(value['nlink'],1) and value['nlink']==1,'I require exact receipt schema/mode/link policy.')
 check(value['path']==path and value['sha256']==manifest['sha256'] and integer(value['bytes'],1) and value['bytes']==manifest['bytes'],'I bind the actual receipt to decoded manifest bytes.')
 check(all(integer(value[k]) and value[k]<=2**32-1 for k in ('uid','gid','effective_uid')) and value['uid']==value['effective_uid'],'I recompute exact UID/GID policy without bools.')
 check(all(integer(value[k],int(k=='inode')) and value[k]==retained[k] for k in ('device','inode')),'I bind actual receipt/storage device and inode.')
 check(value['source_host_identity_checked'] is True and value['caller_bytes_checked'] is True and value['zip_readback_checked'] is False,'I preserve reported source-receipt authority bounds.');return {k:value[k] for k in POLICY_KEYS}

def audit(raw,specs,tmpdir,check):
 """I return a closed stable projection; raw worker-local observations stay raw."""
 check(type(raw) is bytes and len(raw)<=RECEIPT_CAP,'I require the original bounded source artifact bytes.');evidence=parse(raw,check,'source receipt');check(type(evidence) is dict and evidence['kind']=='fourpub1352_source_body_models' and evidence['complete'] is True,'I require an actual completed source-model receipt.')
 check(all(evidence[k] is False for k in ('native_execution','source_host_authenticated','clock_authenticated','independent_full_reader_checked','whole_main_approved','release_accepted')),'I grant no authority from this source-model metadata audit.')
 rows=evidence['publication_blobs'];blobs=Snapshots(rows,check);observations={k:v for k,v in evidence.items() if k!='publication_blobs'};check(len(encode(rows))+len(encode(observations))<=RECEIPT_CAP and len(encode(dict(publication_blobs=rows,observations=observations)))<=RECEIPT_CAP,'I independently measure observation/blob/nesting caps without a one-MiB observation maximum.')
 pub=evidence['publication'];schema(pub,('cases','stable','leases','guards','controls','zlib_version','zlib_runtime_version','document_reaches','assignments'),check,'source publication observations');check(all(type(pub[k]) is str and pub[k] for k in ('zlib_version','zlib_runtime_version')),'I retain worker-local zlib versions without cross-mode equality.');check(pub['document_reaches']==[],'I require no source document-publication reach.')
 cases=pub['cases'];owners=evidence['owner_boundary']['cases'];check(type(specs) is list and len(specs)==len(cases)==len(owners)==113,'I require all113publication cases and actual owner records.');stable=[];strict_stable=[];strict_ordinals=[]
 for index,(row,spec,owner) in enumerate(zip(cases,specs,owners),1):
  strict=spec['kind']=='post-public-retained-refusal';schema(row,BASE_CASE_KEYS|(STRICT_KEYS if strict else frozenset()),check,'publication case')
  check(integer(row['ordinal'],1) and row['ordinal']==spec['ordinal']==owner['ordinal']==index and row['route']==spec['route']==owner['route'] and row['kind']==spec['kind']==owner['kind'] and row['complete'] is True and owner['complete'] is True,'I bind each actual publication case to the reviewed ordered plan.')
  check(type(row['forward_attempted']) is bool and row['forward_attempted'] is spec['expected_forward_attempted'] and type(row['forwarded']) is bool and row['forwarded'] is spec['expected_forwarded'] and row['strict_oracle'] is strict and row['forbidden_reaches']==[],'I require exact planned forwarding and strict reachability outcomes.')
  check(row['prepared_calls'] is None or integer(row['prepared_calls']),'I retain a typed observed prepared-call count.');check(type(row['public']) is list and type(row['retained']) is list and len(row['public'])==spec['expected_actual_public_calls'] and len(row['retained'])==spec['expected_real_retained_calls'],'I require exact actual public/retained call counts.')
  policies=[];sizes=[];matches=[]
  for event in row['public']:
   schema(event,('input','complete','return_snapshot'),check,'actual public event');check(event['complete'] is True,'I require an actual public pass.');schema(event['input'],('manifest','path','storage'),check,'public arguments');clean=event['input'];manifest=blobs.ref(clean['manifest']);retained=blobs.value(clean['storage']);storage(retained,clean['path'],manifest,check);result=blobs.value(event['return_snapshot']);schema(result,PUBLIC_RECEIPT_FIELDS,check,'actual public readback receipt');check(integer(result['bytes'],1) and result['bytes']==manifest['bytes'] and type(result['sha256']) is str and result['sha256']==manifest['sha256'] and result['source_host_identity_checked'] is True and result['caller_bytes_checked'] is True and result['zip_readback_checked'] is False,'I independently bind all five public receipt fields.')
  for event in row['retained']:
   schema(event,STRICT_EVENT_KEYS if strict else NORMAL_EVENT_KEYS,check,'actual retained event');schema(event['input'],('manifest','path','storage'),check,'retained arguments');check(canonical(event['input'])==canonical(row['public'][0]['input']),'I independently bind the exact public/retained input snapshots.');clean=event['input'];manifest=blobs.ref(clean['manifest']);retained=blobs.value(clean['storage']);storage(retained,clean['path'],manifest,check)
   check(event['complete'] is (not strict) and event['sentinel_inserted'] is strict and event['sentinel_removed'] is strict,'I require the exact retained pass or restored transient-fault sequence.')
   if strict:check(event['error_type']=='RuntimeError' and event['error_message']==STRICT_MESSAGE,'I retain the exact real strict-refusal type and message.')
   else:
    check(event['storage_snapshot']==clean['storage'],'I require exact frozen storage equality.');blobs.ref(event['storage_snapshot']);value=blobs.value(event['receipt_snapshot']);policy=receipt(value,retained,clean['path'],manifest,check);check(encode({key:value[key] for key in PUBLIC_RECEIPT_FIELDS})==blobs.raw(row['public'][0]['return_snapshot']),'I independently require exact public bytes from every corresponding retained field.')
    check(canonical(event['stable_policy_values'])==canonical(policy),'I recompute the retained policy projection from raw receipt values.');actual=(retained['bytes'],value['bytes'],manifest['bytes']);check(all(integer(event[k],1) and event[k]==n for k,n in zip(('storage_bytes','receipt_bytes','raw_manifest_bytes'),actual)),'I independently recompute all three byte lengths.');same=actual[0]==actual[1]==actual[2];check(event['size_matches_actual_bytes'] is same and same and event['public_return_matches_retained_projection'] is True,'I require computed nonvacuous size and public-field projection equality.');policies.append(policy);sizes.append(same);matches.append(True)
  unused=owner['unused_outer_queue']
  if row['route'] in ('wrong-parent','nonfatal'):
   schema(unused,('raw_counter','calls','events','watched_factory_calls','source_assertions'),check,'unused original identity queue');check(type(unused['raw_counter']) is int and unused['raw_counter']==0 and unused['calls']==[] and unused['events']==[] and type(unused['watched_factory_calls']) is int and unused['watched_factory_calls']==0,'I preserve the actual unused outer queue counter/calls/events.');schema(unused['source_assertions'],('exact_original_queue_type','shared_with_state','distinct_from_used_queues'),check,'unused-queue source identity assertions');check(all(v is True for v in unused['source_assertions'].values()),'I retain explicitly labeled source identity assertions.')
  else:check(unused is None,'I keep the unused-identity observation in its exact route scope.')
  if strict:
   strict_ordinals.append(index);check(row['error_attributes']==['native_control_cleanup','native_control_manifest'] and row['prepared_calls']==1 and type(row['prepared_calls']) is int and row['source_already_closed'] is True and row['model_post_yield_skipped'] is True and type(row['post_propagation_file_reads']) is int and row['post_propagation_file_reads']==0,'I retain exact strict-primary attachment and continuation boundaries.')
   clean=row['retained'][0]['input'];cleanup=blobs.value(row['cleanup_snapshot']);expected=dict(manifest_path=clean['path'],forensic_path=str(PurePosixPath(clean['path']).parent/'forensic.json'),cleanup_deadlines_ns={},owner_remains_unclosed=False);check(canonical(cleanup)==canonical(expected),'I recompute exact strict cleanup from the observed path.');check(row['manifest_snapshot']==clean['manifest'] and row['cached_storage_snapshot']==clean['storage'],'I bind strict attached/cached snapshots to actual clean inputs.');blobs.ref(row['manifest_snapshot']);blobs.ref(row['cached_storage_snapshot'])
   custody=row['custody'];schema(custody,CUSTODY_KEYS,check,'strict cached custody');check(custody['owner_closed'] is True and custody['pending_signal'] is None and custody['model_finalized'] is True and custody['model_root_exists'] is False and type(custody['model_root_absence_errno']) is int and custody['model_root_absence_errno']==errno.ENOENT and type(custody['prepared_calls']) is int and custody['prepared_calls']==1,'I require raw observed closed/pending/prepared/root-absence values.')
   model_root=PurePosixPath(custody['model_root']);check(type(custody['model_root']) is str and model_root.is_absolute() and model_root.parent==PurePosixPath(tmpdir)/'source-model-private' and model_root.name.startswith('watched-pump-data-') and PurePosixPath(clean['path']).is_relative_to(model_root),'I bind removed model-root metadata to this worker private scope.')
   check(type(custody['children']) is list and bool(custody['children']) and len({c['label'] for c in custody['children']})==len(custody['children']),'I retain a nonempty unique actual strict child census.')
   for child in custody['children']:
    schema(child,('label','terminal_ns','process_present','process_returncode'),check,'strict actual child');check(type(child['label']) is str and child['label'] and integer(child['terminal_ns']) and child['process_present'] is True and type(child['process_returncode']) is int,'I retain exact observed terminal/process-returncode types.')
   queues=custody['used_queues'];check(type(queues) is list and len(queues)==spec['expected_distinct_notice_queues'] and canonical(queues)==canonical(owner['queues']),'I bind strict custody queues to the actual owner boundary records.')
   for queue in queues:check(type(queue['raw_counter']) is int and type(queue['close_calls']) is int and queue['raw_counter']==queue['close_calls']==1,'I retain one actual close per strict used queue.')
   strict_stable.append(dict(ordinal=index,**{k:v for k,v in custody.items() if k!='model_root'},cached_storage_matches_input=True,cleanup_matches_observed_path=True))
  stable.append(dict(ordinal=index,route=row['route'],kind=row['kind'],public_calls=len(row['public']),public_passes=len(row['public']),retained_calls=len(row['retained']),retained_passes=len(policies),stable_policy=policies,size_checked_events=len(sizes),size_matches_actual_bytes=all(sizes) if sizes else None,public_return_matches_retained_projection=matches,forward_attempted=row['forward_attempted'],forwarded=row['forwarded'],strict_oracle=strict,prepared_calls=row['prepared_calls'],forbidden_reaches=[],complete=True))
 check(canonical(pub['stable'])==canonical(stable),'I independently recompute the entire closed publication stable projection.');check(blobs.used==set(blobs.rows),'I validate and account for every referenced or extra blob without hidden payloads.')
 expected_assignments=[dict(route=s['route'],kind=s['kind'],ordinal=s['ordinal'],target=ROUTE_TARGET[s['route']],body_is_original=s['kind']=='post-public-retained-refusal',entered=True,restored=True) for s in specs if s['kind'] in ('q-write-substitution','omitted-receipt','post-public-retained-refusal')];check(len(expected_assignments)==10 and canonical(pub['assignments'])==canonical(expected_assignments),'I require all ten exact restored one-case assignments.')
 guards=[dict(case=n,target=target,installed=True,restored=True) for n in strict_ordinals for target in ('identity-retained-query','report-final-verification','negative-report-final-verification')];check(len(guards)==12 and canonical(pub['guards'])==canonical(guards),'I require twelve exact restored strict reachability guards.')
 expected_leases=collections.Counter({('_publish','source-document-reachability-guard'):1,('model','watched-state-observer'):3,('readback','publication-recorder'):3,('retained_readback','publication-recorder'):3,('command','clock-command-observer'):2,('bind_negative_lifecycle','clock-binder-observer'):1,('bind_alarm_lifecycle','clock-binder-observer'):1,('live_fixture_control','clock-production-observer'):1,('alarm_fixture_control','clock-production-observer'):1,('identity_fixture_control','identity-production-observer'):1,('run_case','original-matrix-wrapper'):3});actual_leases=collections.Counter()
 for lease in pub['leases']:
  schema(lease,('target','kind','entered','restored'),check,'permanent publication lease');check(lease['entered'] is True and lease['restored'] is True,'I retain exact permanent lease restoration.');actual_leases[lease['target'],lease['kind']]+=1
 check(actual_leases==expected_leases,'I require my exact twenty permanent publication leases.')
 names=['lossless JSON projection roundtrip','deduplicate immutable bytes','input mutation cannot rewrite snapshot','invalid-base64','truncated-stream','trailing-stream','long-length','short-length','wrong-digest','over-cap','compressed-length','compressed-hash','malformed-schema','compressed-over-cap','base64-over-cap','noncanonical-base64','aggregate-blob-budget','cached-receipt-budget','dedupe-conflict'];check(canonical(pub['controls'])==canonical([dict(name=n,passed=True) for n in names]),'I require the exact original publication codec-control array.')
 return dict(publication=stable,strict_custody=strict_stable,assignments=pub['assignments'],guards=pub['guards'],leases=pub['leases'],controls=pub['controls'],blob_count=len(blobs.rows),object_identity_independently_proved=False,source_model_metadata_only=True,native_execution=False,whole_main_approved=False,release_accepted=False)
