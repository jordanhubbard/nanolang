"""I return a data-only reference frontier, never full-reader or native acceptance.

My caller must authenticate its manifest pin and obtain a real byte-store index.
I never execute retained source or compare source-host identities to reader inodes.
"""
from dataclasses import dataclass
import hashlib
import json
import re
import stat
import reader_source as source

PRODUCT='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
ZIP_BYTES=73993603
ZIP_SHA='f2b8ca59e9a943d4f28d46808cb66af62fd2fce5ddd9ea76560ebcfd804cdca3'
MAX_JSON=2*1024**2
MAX_DEPTH=16
MAX_TOKENS=100000
MAX_STRING=4096
MAX_VALUES=100000
MAX_FILES=16384
MAX_FILE=1024**3
MAX_TOTAL=8*1024**3
MAX_BUNDLE_FILES=512
MAX_BUNDLE_FILE=16*1024**2
MAX_BUNDLE_TOTAL=128*1024**2
LABELS=('live','wrong-parent','nonfatal','alarm','forced','held-writer')
FALSE=('accepted_interior_postreport','accepted_cleanup_cost','accepted_cpu_attribution','accepted_speedup','original_gate_passed','adopted','release_accepted')
LIMIT_FLAGS=('whole_main_approved','independent_full_reader_checked','retained_bootstrap_bytes_bound_to_executing_bootstrap','descriptive_raw_report_valid',*FALSE)
FINGERPRINTS=('root','home','environment','job','host','git_tool','query','origin_mapping')
GIT_FALSE=('configuration_keys_exported','configuration_values_exported','private_captures_exported','authenticated_host_attestation',
           'git_transitive_tools_qualified','native_controls_qualified','whole_main_approved','release_accepted')
GIT_KEYS={'kind','fingerprint_algorithm','option_rows','origin_files','initial_double_query_checked','collector_trusted',*GIT_FALSE,
          *(name+'_fingerprint' for name in FINGERPRINTS)}
METADATA=('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns')
HEX=re.compile(r'[0-9a-f]{64}')
PRE=('manifest','layout','git-module','git-context','git-evidence','prepare','prepared','preparation-inputs',
     'baseline-resources','prepared-document','bundle-retention')
STAGES=PRE+tuple(stage for label in LABELS for stage in (label+'-output',label+'-git',label+'-prepared',label+'-preparation-inputs',
    label+'-resources',label,label+'-document'))+('product-output','product-git','product-prepared','product-preparation-inputs',
    'product-resources','product','product-document','final-git','final-prepared','final-readback','envelope')

class RootsRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Reference:
    role:str
    path:str
    bytes:int
    sha256:str

@dataclass(frozen=True,slots=True)
class Result:
    references:tuple
    unresolved_paths:tuple
    inventory_paths:int
    closed_namespace_paths:int
    provided_manifest_sha256:str
    declared_bundle_files:int
    reported_effective_uid:int
    supplied_inventory_relations_match:bool=True
    root_schema_relations_match:bool=True
    manifest_pin_authenticated:bool=False
    trusted_outcome_checked:bool=False
    host_attestation_checked:bool=False
    full_artifact_reference_closure_checked:bool=False
    descendant_document_semantics_checked:bool=False
    provider_packet_checked:bool=False
    raw_control_product_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(value):
    if not value:raise _Invalid('I refuse my reader root frontier.')

def _sha(raw):return hashlib.sha256(raw).hexdigest()

def _refuse():
    try:raise RootsRefusal('I refuse my reader root frontier.') from None
    except RootsRefusal as error:
        error.__cause__=None;error.__context__=None
        raise

def _integer(raw):
    _need(len(raw)<=40);value=int(raw);_need(-(1<<127)<=value<(1<<127));return value

def _nonnumber(raw):_need(False)

def _scan(raw):
    quoted=False;escape=False;start=0;stack=[];tokens=0
    for position,char in enumerate(raw):
        if quoted:
            _need(position-start<=MAX_STRING)
            if escape:escape=False
            elif char==92:escape=True
            elif char==34:quoted=False
        elif char==34:quoted=True;start=position+1
        elif char in (123,125,91,93,58,44):
            tokens+=1;_need(tokens<=MAX_TOKENS)
            if char in (123,91):stack.append(char);_need(len(stack)<=MAX_DEPTH)
            elif char in (125,93):_need(bool(stack) and stack.pop()==(123 if char==125 else 91))
    _need(not quoted and not stack)

def _strings(value):
    pending=[value];count=0
    while pending:
        value=pending.pop();count+=1;_need(count<=MAX_VALUES)
        if type(value) is str:source._text(value)
        elif type(value) is dict:
            for key,item in value.items():source._text(key);pending.append(item)
        elif type(value) is list:pending.extend(value)
        else:_need(value is None or type(value) in (int,bool))

def _json(raw):
    _need(type(raw) is bytes and 0<len(raw)<=MAX_JSON);_scan(raw)
    value=json.loads(raw.decode('utf-8'),object_pairs_hook=source._pairs,parse_int=_integer,parse_float=_nonnumber,parse_constant=_nonnumber)
    _need(type(value) is dict);_strings(value);return value

def _keys(value,keys):_need(type(value) is dict and set(value)==set(keys))
def _same(left,right):
    if type(left) is not type(right):return False
    if type(left) is dict:return set(left)==set(right) and all(_same(left[k],right[k]) for k in left)
    if type(left) is list:return len(left)==len(right) and all(_same(a,b) for a,b in zip(left,right))
    return left==right
def _hex(value):_need(type(value) is str and HEX.fullmatch(value) is not None)
def _int(value,low=0,high=(1<<127)-1):_need(type(value) is int and low<=value<=high)

def _path(path):
    _need(type(path) is str and bool(path) and path.isascii() and len(path)<=4096)
    parts=path.split('/');_need(len(parts)<=24)
    _need(all(1<=len(p)<=200 and p not in ('.','..') and re.fullmatch(r'[A-Za-z0-9_.-]+',p) is not None for p in parts))
    _need(not any(p.startswith('.owned-capture-') for p in parts))
    return parts

def _flat(name):
    _need(type(name) is str and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}',name) is not None)

def _index(entries):
    _need(type(entries) is tuple and 1<=len(entries)<=MAX_FILES)
    result={};prefixes={};total=0
    for row in entries:
        _need(type(row) is tuple and len(row)==3);path,size,digest=row;parts=_path(path)
        _int(size,0,MAX_FILE);_hex(digest);_need(path not in result)
        for number in range(1,len(parts)+1):
            prefix='/'.join(parts[:number]);fold=prefix.lower();_need(fold not in prefixes or prefixes[fold]==prefix);prefixes[fold]=prefix
        total+=size;_need(total<=MAX_TOTAL);result[path]=(size,digest)
    # I refuse file/directory conflicts in a supplied inventory as well as aliases.
    for path in result:
        parts=path.split('/')
        _need(not any('/'.join(parts[:n]) in result for n in range(1,len(parts))))
    return result

def _false(value,names):
    for name in names:_need(value[name] is False)

def _git(value):
    _keys(value,GIT_KEYS)
    _need(value['kind']=='last_checked_effective_git_configuration_custody_only' and value['fingerprint_algorithm']=='private-keyed-BLAKE2b-256')
    for name in FINGERPRINTS:_hex(value[name+'_fingerprint'])
    _need(value['initial_double_query_checked'] is True and value['collector_trusted'] is True);_false(value,GIT_FALSE)
    _int(value['option_rows'],0,4096);rows=value['origin_files'];_need(type(rows) is list and len(rows)<=64)
    for row in rows:
        _keys(row,('path_fingerprint','contents_fingerprint','scopes','metadata'));_hex(row['path_fingerprint']);_hex(row['contents_fingerprint'])
        _keys(row['metadata'],METADATA)
        for item in row['metadata'].values():_int(item,-(1<<127))
        scopes=row['scopes'];_need(type(scopes) is list and 1<=len(scopes)<=4 and all(type(s) is str and s in ('system','global','local','worktree') for s in scopes))
        _need(len(set(scopes))==len(scopes))

def _source_identity(value):
    _keys(value,('kind','effective_uid','boundary_policy','host_authenticated'))
    _need(tuple(value)==('kind','effective_uid','boundary_policy','host_authenticated'))
    _need(value['kind']=='reported_fixed_run_effective_uid_v1' and value['boundary_policy']=='checked_at_fixed_run_boundaries' and value['host_authenticated'] is False)
    _int(value['effective_uid'],0,2**32-1);return value['effective_uid']

def _execution_residual(value):
    _keys(value,('kind','admitted_digests_only','sources','open_boundaries','git_configuration_execution'))
    _need(tuple(value)==('kind','admitted_digests_only','sources','open_boundaries','git_configuration_execution'))
    _need(value['kind']=='unqualified_repo_tree_execution_admission' and value['admitted_digests_only'] is True)
    _need(value['open_boundaries']==['Git configuration-driven execution','transitive tools','stdlib and launcher trust'])
    plans=(('scripts/ci_select_capture_clang.py','whole_module','5715114a039807f595ce9fb8d0af57a8d19203ec12df07e81522cbeac6c86d41'),
        ('scripts/ci_selfhosted_compound_audit.py','whole_frozen_guard','889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b'),
        ('scripts/ci_current_emitter_cpu.py','provider_bytes_ast_only','16d9ce82fb716a60c736e33a7c239ee947d010289db6b3bf702a0fbd0240768a'))
    rows=value['sources'];_need(type(rows) is list and len(rows)==3)
    keys=('path','form','admitted_sha256','outside_verified_bundle','bootstrap_ast_scan_checked','executable_closure_qualified')
    for row,(path,form,digest) in zip(rows,plans):
        _keys(row,keys);_need(tuple(row)==keys and row['path']==path and row['form']==form and row['admitted_sha256']==digest)
        _need(row['outside_verified_bundle'] is True and row['bootstrap_ast_scan_checked'] is False and row['executable_closure_qualified'] is False)
    git=value['git_configuration_execution']
    false=('configuration_policy_enforced','configuration_child_census_checked','transitive_execution_qualified','absence_of_configuration_execution_established','fingerprints_establish_execution_policy','configuration_keys_exported','configuration_values_exported')
    keys=('kind','policy','route_inventory','unowned_git_routes_present',*false,'routes')
    _keys(git,keys);_need(tuple(git)==keys and git['kind']=='unqualified_git_configuration_execution' and git['policy']=='record_only_no_key_policy' and git['route_inventory']=='declared_source_routes_only' and git['unowned_git_routes_present'] is True);_false(git,false)
    routes=git['routes'];_need(type(routes) is list and len(routes)==3)
    for row,(file,symbol,owned) in zip(routes,(('native_admission.py','git',False),('guard_commands.py','PinnedCommands.check_output',False),('main_git_context.py','GitContext._query',True))):
        _keys(row,('file','symbol','argv0','root_process_owned'))
        _need(tuple(row)==('file','symbol','argv0','root_process_owned') and row['file']==file and row['symbol']==symbol and row['argv0']=='/usr/bin/git' and row['root_process_owned'] is owned)

def _identity(row,size):
    file=row['original_file_identity'];parent=row['original_parent_identity']
    _need(type(file) is list and len(file)==9 and type(parent) is list and len(parent)==5)
    for number,item in enumerate(file):_int(item,-(1<<127) if number>=7 else 0)
    for item in parent:_int(item)
    _need(file[1]>0 and parent[1]>0 and stat.S_ISREG(file[2]) and stat.S_ISDIR(parent[2]) and file[3]==1
          and not file[2]&0o022 and not parent[2]&0o022 and file[4]==parent[3] and file[6]==size)
    return tuple(file[:2])

def _verify(ready_raw,run_raw,manifest_raw,bundle_inventory_raw,index_entries,expected_manifest_sha256):
    _need(all(type(cap) is int and cap>0 for cap in (MAX_JSON,MAX_DEPTH,MAX_TOKENS,MAX_STRING,MAX_VALUES,MAX_FILES,MAX_FILE,MAX_TOTAL,
          MAX_BUNDLE_FILES,MAX_BUNDLE_FILE,MAX_BUNDLE_TOTAL)))
    _hex(expected_manifest_sha256);files=_index(index_entries);refs={};used=set()
    def bind(role,path,size,digest):
        _path(path);_int(size,1,MAX_FILE);_hex(digest)
        _need(role not in refs and path not in used and files.get(path)==(size,digest))
        refs[role]=Reference(role,path,size,digest);used.add(path)
    for role,path,raw in [('root:ready','entry-ready.json',ready_raw),('root:run','run-envelope.json',run_raw),
        ('root:manifest','verified-bundle/manifest.json',manifest_raw),('root:inventory','verified-bundle/inventory.json',bundle_inventory_raw)]:
        _need(type(raw) is bytes and 0<len(raw)<=MAX_JSON);bind(role,path,len(raw),_sha(raw))
    ready=_json(ready_raw);run=_json(run_raw);manifest=_json(manifest_raw);inventory=_json(bundle_inventory_raw)
    _keys(ready,{'kind','classification','product','body_authorizations','controls','run_envelope','inputs','entry_sha256','bootstrap_sha256',
        'manifest_sha256','entry_bootstrap_snapshot_matches_verified_bundle','entry_file_snapshot_matches_verified_bundle','zip_claim',
        'complete_transitive_inventory_proved',*LIMIT_FLAGS})
    _need(ready['kind']=='fixed_observer_entry_ready_for_outer_exit_readback' and ready['classification']=='entry_ready_pending_trusted_outer_exit_and_independent_readback'
          and ready['product']==PRODUCT and type(ready['body_authorizations']) is int and ready['body_authorizations']==1
          and ready['controls']==list(LABELS) and ready['entry_bootstrap_snapshot_matches_verified_bundle'] is True
          and ready['entry_file_snapshot_matches_verified_bundle'] is True and ready['zip_claim']=='same_file_identity_and_bytes_before_and_after_body')
    _false(ready,(*LIMIT_FLAGS,'complete_transitive_inventory_proved'))
    for name in ('entry_sha256','bootstrap_sha256','manifest_sha256'):_hex(ready[name])
    _keys(ready['run_envelope'],('path','bytes','sha256'))
    _need(ready['run_envelope']==dict(path='run-envelope.json',bytes=len(run_raw),sha256=_sha(run_raw)) and type(ready['run_envelope']['bytes']) is int)
    _keys(run,{'kind','classification','product','controls','product_authorizations','stages','documents','resources','preparation_inputs',
               'verified_bundle','git_custody','native_controls_returned_normally','repo_tree_execution','source_identity',*LIMIT_FLAGS})
    _need(run['kind']=='fixed_observer_run_body_source_result' and run['classification']=='fixed_run_completed_pending_independent_readback'
          and run['product']==PRODUCT and run['controls']==list(LABELS) and type(run['product_authorizations']) is int and run['product_authorizations']==1
          and run['native_controls_returned_normally'] is True and run['stages']==list(STAGES))
    _false(run,LIMIT_FLAGS);_git(run['git_custody']);_execution_residual(run['repo_tree_execution'])
    reported_uid=_source_identity(run['source_identity'])
    def reference(role,row,path,limit,*,size_field=True):
        _keys(row,('path','bytes','sha256') if size_field else ('path','sha256'));_need(row['path']==path and path in files)
        size=row['bytes'] if size_field else files[path][0];_int(size,1,limit);bind(role,path,size,row['sha256'])
    _keys(ready['inputs'],('provider.zip','provider-metadata.json','provider-job.json'));identities=[]
    for name,row in ready['inputs'].items():
        _keys(row,('path','bytes','sha256','original_file_identity','original_parent_identity'))
        plain={k:row[k] for k in ('path','bytes','sha256')};limit=ZIP_BYTES if name=='provider.zip' else 1024*1024
        reference('input:'+name,plain,'entry-inputs/'+name,limit);identities.append(_identity(row,row['bytes']))
    input_rows=tuple(ready['inputs'].values())
    _need(all(row['original_file_identity'][4]==row['original_parent_identity'][3]==reported_uid for row in input_rows))
    parents={}
    for row in input_rows:
        parent=tuple(row['original_parent_identity']);key=parent[:2]
        _need(key not in parents or parents[key]==parent)
        parents[key]=parent
    _need(len(set(identities))==3 and ready['inputs']['provider.zip']['bytes']==ZIP_BYTES and ready['inputs']['provider.zip']['sha256']==ZIP_SHA)
    _keys(run['documents'],('prepared',*LABELS,'product'))
    for label,row in run['documents'].items():reference('document:'+label,row,'documents/'+label+'.json',64*1024**2)
    _keys(run['resources'],(*LABELS,'product'))
    for label,row in run['resources'].items():reference('resource:'+label,row,'resources/'+label+'/admission.json',64*1024**2,size_field=False)
    _keys(run['preparation_inputs'],('restore-intent','original-resources'))
    for label,path in [('restore-intent','fixed-preparation/restore-intent.json'),('original-resources','fixed-preparation/inputs/resource-admission.original.json')]:
        reference('preparation:'+label,run['preparation_inputs'][label],path,1024*1024)
    _keys(inventory,('kind','external_manifest_sha256','manifest_bytes','manifest_sha256','files','complete_transitive_inventory_proved','retained_bootstrap_bytes_bound_to_executing_bootstrap'))
    _need(_same(inventory,run['verified_bundle']) and inventory['kind']=='declared_verified_source_bundle_only' and type(inventory['manifest_bytes']) is int
          and inventory['manifest_bytes']==len(manifest_raw) and len(manifest_raw)<=1024*1024
          and ready['manifest_sha256']==inventory['manifest_sha256']==inventory['external_manifest_sha256']==expected_manifest_sha256==_sha(manifest_raw))
    _false(inventory,('complete_transitive_inventory_proved','retained_bootstrap_bytes_bound_to_executing_bootstrap'))
    _keys(manifest,('schema','entry','files','python_files'));_need(type(manifest['schema']) is int and manifest['schema']==1 and manifest['entry']=='native_controller.py')
    declared=manifest['files'];code=manifest['python_files'];_need(type(declared) is dict and 1<=len(declared)<=MAX_BUNDLE_FILES and type(code) is list and all(type(n) is str for n in code))
    _need(code==sorted(set(code)) and set(code)<=set(declared) and {'native_controller.py','observer_run.py','main_git_context.py'}<=set(code)
          and {'observer_bootstrap.py','observer_entry.py'}<=set(declared) and not {'observer_bootstrap.py','observer_entry.py'}&set(code))
    expected=[];total=0
    for name,row in sorted(declared.items()):
        _flat(name);_keys(row,('bytes','sha256'));_int(row['bytes'],1,MAX_BUNDLE_FILE);_hex(row['sha256']);total+=row['bytes'];_need(total<=MAX_BUNDLE_TOTAL)
        expected.append(dict(name=name,role='code' if name in code else 'data',bytes=row['bytes'],sha256=row['sha256'],path='files/'+name))
        bind('bundle:'+name,'verified-bundle/files/'+name,row['bytes'],row['sha256'])
    _need(type(inventory['files']) is list and _same(inventory['files'],expected))
    # I recheck scalar types, since Python equality would otherwise equate True and 1.
    for row in inventory['files']:_keys(row,('name','role','bytes','sha256','path'));_int(row['bytes'],1,MAX_BUNDLE_FILE)
    _need(ready['entry_sha256']==declared['observer_entry.py']['sha256'] and ready['bootstrap_sha256']==declared['observer_bootstrap.py']['sha256'])
    closed=set();pending=[]
    for path in files:
        if path in ('entry-ready.json','run-envelope.json') or path.startswith(('entry-inputs/','documents/','resources/','verified-bundle/')):closed.add(path)
        else:
            parts=path.split('/');allowed=path.startswith(('fixed-preparation/','single-product/')) or (len(parts)>=3 and parts[0]=='controls' and parts[1] in LABELS)
            _need(allowed);pending.append(path)
    _need(closed=={path for path in used if not path.startswith('fixed-preparation/')})
    _need(len(closed)+len(pending)==len(files))
    return Result(tuple(refs[role] for role in sorted(refs)),tuple(sorted(pending)),len(files),len(closed),expected_manifest_sha256,len(declared),reported_uid)

def verify(ready_raw,run_raw,manifest_raw,bundle_inventory_raw,index_entries,expected_manifest_sha256):
    ok=False;result=None
    try:result=_verify(ready_raw,run_raw,manifest_raw,bundle_inventory_raw,index_entries,expected_manifest_sha256);ok=True
    except Exception:pass
    if not ok:_refuse()
    return result
