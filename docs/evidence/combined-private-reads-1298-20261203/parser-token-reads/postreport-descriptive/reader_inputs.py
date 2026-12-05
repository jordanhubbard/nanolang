"""I bind reported preparation copies to inventory data, never to host authority."""
from dataclasses import dataclass
import hashlib
import json
import math
import re
import stat
import reader_roots as roots
import reader_admission as admission
import helper_build_argv as build_argv
import helper_capture_policy as capture_policy

SOURCE_ROOT='/Users/runner/work/nanolang/nanolang'
OUTPUT=SOURCE_ROOT+'/.test_output/postreport-descriptive-native'
PREPARATION=OUTPUT+'/fixed-preparation'
INPUTS=PREPARATION+'/inputs'
TREE_SHA='54a8be6cd022b6267c5bea208c1e3e844612119cadcef13a25015e3a26b58ab4'
TREE_BYTES=118559218
BOOTSTRAP_BYTES=159675
BOOTSTRAP_SHA='031ad984074e3508466fbbf8ab277d4e08cefc2b091de7a91777d6a4482045e7'
MAX_PREPARED=64*1024**2
MAX_RESOLUTION_RECEIPT=32*1024**2
MAX_DEPTH=16
MAX_STRING=4096
MAX_TOKENS=400000
MAX_VALUES=250000
MAX_DEPENDENCIES=512
MAX_OBSERVER=256
MAX_ARGV=64
DOCS=('roles','bootstrap','provider_custody','selected_toolchain','source_custody','resource-admission')
DOC_LIMITS=(16*1024**2,16*1024**2,1024**2,1024**2,32*1024**2,1024**2)
TOOLS=('compiler-clang','compiler-as','compiler-ld','wrapper-cc','wrapper-clang','path-cc','path-make','path-python3','path-as','path-ld','python-controller','sample','sdk-settings')
HELPERS=('query_identity','owned_fixture','owned_held_writer')
SOURCE_FALSE=('tools_SDK_admitted','provider_restored','native_controls_qualified','native_execution_approved','descriptive_raw_report_valid','original_gate_passed','adopted','release_accepted')
PENDING=('original_source_catalog_and_git_correspondence','provider_api_zip_and_bootstrap_semantics','tool_sdk_pins_wrappers_environment_and_host_authentication','observer_package_completeness_and_pin_authentication','raw_helper_commands_dependency_rules_images_and_captures','seven_resource_refreshes','full_preparation_and_control_product_semantics','trusted_outer_launch_outcome_and_complete_artifact_closure')

class InputsRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Result:
    references:tuple
    closed_input_paths:tuple
    remaining_preparation_paths:tuple
    semantic_obligations:tuple
    roles:int
    retained_files:int
    helper_dependencies:int
    observer_files:int
    prepared_sha256:str
    dependency_resolution_documents:int
    dependency_resolution_paths:tuple
    helper_command_documents:int
    helper_command_paths:tuple
    compiler_resource_resolution_documents:int
    compiler_resource_resolution_paths:tuple
    reported_copy_relations_match:bool=True
    source_host_contents_checked:bool=False
    source_uid_checked:bool=False
    resource_observation_authenticated:bool=False
    tool_sdk_authenticated:bool=False
    manifest_pin_authenticated:bool=False
    full_preparation_semantics_checked:bool=False
    full_artifact_reference_closure_checked:bool=False
    trusted_outcome_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(value):
    if not value:raise _Invalid('I refuse my prepared input correspondence.')

def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _same(a,b):return roots._same(a,b)
def _encode(value):return (json.dumps(value,indent=2)+'\n').encode()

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

def _json(raw,limit,*,pinned_bootstrap=False):
    _need(type(pinned_bootstrap) is bool)
    if pinned_bootstrap:
        _need(type(raw) is bytes)
        _need(len(raw)==BOOTSTRAP_BYTES and _sha(raw)==BOOTSTRAP_SHA)
    for cap in (MAX_PREPARED,MAX_DEPTH,MAX_STRING,MAX_TOKENS,MAX_VALUES):_need(type(cap) is int and cap>0)
    _need(type(limit) is int and 0<limit<=MAX_PREPARED and type(raw) is bytes and 0<len(raw)<=limit)
    _scan(raw)
    value=json.loads(raw.decode('utf-8'),object_pairs_hook=roots.source._pairs,parse_int=roots._integer,parse_float=float if pinned_bootstrap else roots._nonnumber,parse_constant=roots._nonnumber)
    _need(type(value) is dict);pending=[value];count=0
    while pending:
        item=pending.pop();count+=1;_need(count<=MAX_VALUES)
        if type(item) is str:roots.source._text(item)
        elif type(item) is dict:
            for key,child in item.items():roots.source._text(key);pending.append(child)
        elif type(item) is list:pending.extend(item)
        else:_need(item is None or type(item) in (int,bool) or (pinned_bootstrap and type(item) is float and math.isfinite(item)))
    return value

def _text(value):
    roots.source._text(value);_need(bool(value) and not any(ord(c)<32 or ord(c)==127 for c in value))

def _absolute(path):admission._absolute(path)

def _metadata(row,seen):
    roots._keys(row,admission.METADATA_KEYS);_absolute(row['path']);roots._hex(row['sha256'])
    for key in ('device','inode','size','links','mode'):roots._int(row[key])
    for key in ('mtime_ns','ctime_ns'):roots._int(row[key],-(1<<127))
    _need(row['inode']>0 and 0<row['size']<=roots.MAX_FILE and row['links']>=1 and 0<=row['mode']<=0o177777 and stat.S_ISREG(row['mode']))
    path=row['path'];_need(path not in seen or _same(seen[path],row));seen[path]=row

def _source(value):
    roots._keys(value,('kind','product','root','job','host','environment_sha256','source_tree_sha256','sources','source_custody_checked','job_identity_is_not_host_attestation',*SOURCE_FALSE))
    _need(value['kind']=='native_controller_source_admission_only' and value['product']==admission.PRODUCT and value['root']==SOURCE_ROOT)
    _need(value['source_custody_checked'] is True and value['job_identity_is_not_host_attestation'] is True);roots._false(value,SOURCE_FALSE)
    for key in ('environment_sha256','source_tree_sha256'):roots._hex(value[key])
    _need(value['source_tree_sha256']==TREE_SHA)
    job=value['job'];roots._keys(job,('GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT','GITHUB_JOB','GITHUB_SHA','GITHUB_REPOSITORY'))
    for key in ('GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT'):_need(type(job[key]) is str and re.fullmatch(r'[1-9][0-9]{0,19}',job[key]) is not None)
    _need(type(job['GITHUB_JOB']) is str and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]{0,99}',job['GITHUB_JOB']) is not None)
    _need(type(job['GITHUB_SHA']) is str and re.fullmatch(r'[0-9a-f]{40}',job['GITHUB_SHA']) is not None and job['GITHUB_REPOSITORY']=='jordanhubbard/nanolang')
    host=value['host'];roots._keys(host,('system','machine','kernel_release','kernel_version','macos_version'))
    for item in host.values():_text(item)
    _need(host['system']=='Darwin' and host['machine']=='arm64');roots.source._records(value['sources'],modes=False)

def _tools(value,seen):
    roots._keys(value,('kind','tools','record','complete_executed_host_closure','native_execution_approved'))
    _need(value['kind']=='native_selected_tools_and_SDK_custody' and value['complete_executed_host_closure'] is False and value['native_execution_approved'] is False)
    selected=value['tools'];roots._keys(selected,TOOLS)
    for row in selected.values():_metadata(row,seen)
    record=value['record'];roots._keys(record,('developer_dir','sdk_root','sdk_version','sdk_resolved','sdk_settings_sha256','tools','wrappers','version'))
    for key in ('developer_dir','sdk_root','sdk_resolved'):_absolute(record[key])
    roots._hex(record['sdk_settings_sha256']);_text(record['sdk_version'])
    version=record['version'];_need(type(version) is str and bool(version) and len(version.encode())<=MAX_STRING and '\0' not in version)
    roots._keys(record['tools'],('clang','as'));roots._keys(record['wrappers'],('cc','clang'))
    for group,prefix in (('tools','compiler-'),('wrappers','wrapper-')):
        for name,row in record[group].items():
            roots._keys(row,('path','sha256'));_absolute(row['path']);roots._hex(row['sha256'])
            _need((row['path'],row['sha256'])==(selected[prefix+name]['path'],selected[prefix+name]['sha256']))
    _need(record['sdk_settings_sha256']==selected['sdk-settings']['sha256'])
    return selected,record

def _custody(value,policy):
    flags=('frozen_provider_data_checks_pass','image_header_checks_frozen_not_full_executable_validation','native_restore_and_tool_SDK_guards_not_checked','native_execution_not_checked')
    false=('descriptive_raw_report_valid','original_gate_passed','adopted','release_accepted')
    hashes=('controller_source_sha256','guard_source_sha256','provider_function_ast_sha256','provider_function_source_sha256')
    roots._keys(value,('product','run','job','artifact','root','zip_bytes','zip_sha256',*hashes,'ast_fingerprint_python_version',*flags,*false))
    _need(value['product']==admission.PRODUCT and value['root']==SOURCE_ROOT)
    for key,other in (('run','provider_run'),('job','provider_job'),('artifact','provider_artifact'),('zip_bytes','provider_zip_bytes')):
        roots._int(value[key],1);_need(value[key]==policy[other])
    _need(value['zip_sha256']==policy['provider_zip_sha256'])
    for name in hashes:roots._hex(value[name])
    _need(value['controller_source_sha256']=='16d9ce82fb716a60c736e33a7c239ee947d010289db6b3bf702a0fbd0240768a' and value['guard_source_sha256']=='889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b')
    _need(type(value['ast_fingerprint_python_version']) is str and re.fullmatch(r'[0-9A-Za-z.+-]{1,100}',value['ast_fingerprint_python_version']) is not None)
    for name in flags:_need(value[name] is True)
    roots._false(value,false)

def _resolution_reference(row,absolute):
    roots._keys(row,('path','published','error','temporary_path','temporary_removed','nlink','bytes','sha256','device','inode'))
    _need(row['path']==absolute);_absolute(row['path'])
    temporary=row['temporary_path'];_absolute(temporary)
    prefix=absolute.rpartition('/')[0]+'/.owned-capture-'
    _need(temporary.startswith(prefix) and re.fullmatch(r'[A-Za-z0-9_-]{1,200}',temporary[len(prefix):]) is not None)
    _need(row['published'] is True and row['error'] is None and row['temporary_removed'] is True)
    roots._int(row['nlink'],1,1);roots._int(row['bytes'],1,MAX_RESOLUTION_RECEIPT)
    roots._hex(row['sha256']);roots._int(row['device']);roots._int(row['inode'],1)
    return (row['device'],row['inode'])

def _capture_reference(row,absolute,limit):
    _need(type(limit) is int and 0<limit<=MAX_RESOLUTION_RECEIPT)
    identity=_resolution_reference(row,absolute)
    _need(row['bytes']<=limit)
    return identity


def _verify(prepared_raw,documents,index_entries,policy_raw,intent_raw,resource_raw):
    for cap in (MAX_DEPENDENCIES,MAX_OBSERVER,MAX_ARGV,MAX_RESOLUTION_RECEIPT,capture_policy.MAX_COMMAND_RECEIPT,capture_policy.MAX_RESOURCE_RECEIPT,capture_policy.MAX_HELPER_IMAGE):_need(type(cap) is int and cap>0)
    index=roots._index(index_entries);prepared=_json(prepared_raw,MAX_PREPARED)
    roots._keys(prepared,('source','retained_inputs','observer','tools','restored','helpers','helper_commands'));_need(prepared_raw==_encode(prepared))
    _need(type(documents) is tuple and len(documents)==len(DOCS));parsed={};raw_docs={};refs=[]
    def bind(role,path,size,digest):
        roots._path(path);roots._int(size,1,roots.MAX_FILE);roots._hex(digest);_need(index.get(path)==(size,digest))
        refs.append(roots.Reference(role,path,size,digest))
    bind('prepared','documents/prepared.json',len(prepared_raw),_sha(prepared_raw))
    for number,pair in enumerate(documents):
        _need(type(pair) is tuple and len(pair)==2 and type(pair[0]) is str and pair[0]==DOCS[number]);name,raw=pair
        value=_json(raw,DOC_LIMITS[number],pinned_bootstrap=(name=='bootstrap'));_need(raw==_encode(value));parsed[name]=value;raw_docs[name]=raw
        bind('input-document:'+name,'fixed-preparation/inputs/'+name+'.json',len(raw),_sha(raw))
    _source(prepared['source']);_need(_same(parsed['source_custody'],prepared['source']))
    seen={};selected,record=_tools(prepared['tools'],seen);_need(_same(parsed['selected_toolchain'],record))
    plan=admission._policy(policy_raw);policy=admission._json(policy_raw);_custody(parsed['provider_custody'],policy)
    admission.verify_restore(intent_raw,_encode(prepared['restored']),policy_raw)
    bind('restore-intent','fixed-preparation/restore-intent.json',len(intent_raw),_sha(intent_raw))
    original,temp=admission._resource(resource_raw,None);normalized,other=admission._resource(raw_docs['resource-admission'],temp)
    _need(_same(original,normalized))
    bind('baseline-resources','fixed-preparation/admission.json',len(resource_raw),_sha(resource_raw))
    expected={}
    def role(name,path,size,digest):
        _need(name not in expected);expected[name]=dict(path=path,bytes=size,sha256=digest)
    for row in plan[:6]:role('image:'+row['path'][4:],'images/'+row['path'][4:],row['bytes'],row['sha256'])
    for number,row in enumerate(plan[6:12]):role('host:'+row['path'],'hosts/'+str(number),row['bytes'],row['sha256'])
    row=plan[12];role('generated-index','generated-index.json',row['bytes'],row['sha256'])
    role('provider-source-tree','provider-source-tree.txt',TREE_BYTES,prepared['source']['source_tree_sha256'])
    role('resource-admission','resource-admission.original.json',len(resource_raw),_sha(resource_raw))
    for name,row in selected.items():role('tool:'+name,'tools/'+row['sha256'],row['size'],row['sha256'])
    observer=prepared['observer'];_need(type(observer) is dict and 1<=len(observer)<=MAX_OBSERVER);parents=set();basenames=set()
    for path,row in observer.items():
        _absolute(path);_metadata(row,seen);_need(row['path']==path);parent,_,name=path.rpartition('/')
        _need(re.fullmatch(r'[A-Za-z0-9_.-]+',name) is not None and name not in basenames);roots._path(name);_need('/' not in name)
        parents.add(parent);basenames.add(name);role('observer:'+name,'observer/'+name,row['size'],row['sha256'])
    _need(len(parents)==1);base=next(iter(parents));dependencies={};helpers=prepared['helpers'];roots._keys(helpers,HELPERS)
    resolution_identities=[];resolution_paths=[];helper_identities=set()
    for name,row in helpers.items():
        roots._keys(row,('path','image','source','dependencies','preprocess_dep_sha256','compile_dep_sha256','argv','compiler_resource_root','dependency_resolution'))
        folder='held-helper' if name=='owned_held_writer' else 'helpers';relative='fixed-preparation/'+folder+'/'+name;absolute=PREPARATION+'/'+folder+'/'+name
        _need(row['path']==absolute);_metadata(row['image'],seen);_need(row['image']['path']==absolute and row['image']['size']<=capture_policy.MAX_HELPER_IMAGE)
        bind('helper-image:'+name,relative,row['image']['size'],row['image']['sha256'])
        helper_identities.add((row['image']['device'],row['image']['inode']))
        _metadata(row['source'],seen);source_path=base+'/'+name+'.c';_need(row['source']['path']==source_path and source_path in observer and _same(row['source'],observer[source_path]))
        deps=row['dependencies'];_need(type(deps) is dict and 1<=len(deps)<=MAX_DEPENDENCIES and source_path in deps and _same(deps[source_path],row['source']))
        for path,metadata in deps.items():
            _absolute(path);_metadata(metadata,seen);_need(metadata['path']==path and (path not in dependencies or _same(dependencies[path],metadata)));dependencies[path]=metadata
        for key,suffix in (('preprocess_dep_sha256','.before.d'),('compile_dep_sha256','.after.d')):
            roots._hex(row[key]);path=relative+suffix;_need(path in index);bind(key+':'+name,path,index[path][0],row[key])
        argv=row['argv'];_need(type(argv) is list and 1<=len(argv)<=MAX_ARGV)
        for argument in argv:_text(argument)
        _need(argv[0]==record['tools']['clang']['path'])
        resource=row['compiler_resource_root'];_absolute(resource)
        resource_parent=record['tools']['clang']['path'].rsplit('/',2)[0]+'/lib/clang'
        _need(resource.startswith(resource_parent+'/'))
        for flag,operand in (('-isysroot',record['sdk_resolved']),('-resource-dir',resource)):
            _need(argv.count(flag)==1 and argv.index(flag)+1<len(argv) and argv[argv.index(flag)+1]==operand)
        build_argv.verify_compile(argv,helper=name,compiler=record['tools']['clang']['path'],source=source_path,
            sdk=record['sdk_resolved'],resource=resource,linker=selected['compiler-ld']['path'],
            output=absolute,depfile=absolute+'.after.d')
        resolution=row['dependency_resolution'];roots._keys(resolution,('preprocess','compile'))
        for stage,suffix in (('preprocess','.before.resolution.json'),('compile','.after.resolution.json')):
            ref=resolution[stage];identity=_resolution_reference(ref,absolute+suffix)
            path=relative+suffix;bind('dependency_resolution:'+name+':'+stage,path,ref['bytes'],ref['sha256'])
            resolution_identities.append(identity);resolution_paths.append(path)
    commands=prepared['helper_commands'];roots._keys(commands,('environment_sha256','commands','resources'));roots._hex(commands['environment_sha256'])
    roots._keys(commands['commands'],capture_policy.COMMAND_KEYS)
    roots._keys(commands['resources'],tuple(group for group,_ in capture_policy.GROUPS))
    capture_identities=[];command_paths=[];resource_paths=[]
    for key in capture_policy.COMMAND_KEYS:
        group,name=key.split(':');path='fixed-preparation/'+group+'/'+name+'/command.json'
        row=commands['commands'][key];identity=_capture_reference(row,OUTPUT+'/'+path,capture_policy.MAX_COMMAND_RECEIPT)
        bind('helper_command:'+key,path,row['bytes'],row['sha256']);capture_identities.append(identity);command_paths.append(path)
    for group,_ in capture_policy.GROUPS:
        path='fixed-preparation/'+group+'/compiler-resource-resolution.json';row=commands['resources'][group]
        identity=_capture_reference(row,OUTPUT+'/'+path,capture_policy.MAX_RESOURCE_RECEIPT)
        bind('compiler_resource_resolution:'+group,path,row['bytes'],row['sha256']);capture_identities.append(identity);resource_paths.append(path)
    for path,row in dependencies.items():role('dependency:'+path,'dependencies/'+row['sha256'],row['size'],row['sha256'])
    roles=parsed['roles'];_need(_same(roles,expected))
    _need(type(parsed['bootstrap'].get('sources')) is dict and parsed['bootstrap']['sources'].get('modules/index.json')==expected['generated-index']['sha256'])
    retained=prepared['retained_inputs'];roots._keys(retained,('kind','complete','files','source_host_identity_only','native_execution_approved'))
    _need(retained['kind']=='exclusive_restored_file_custody' and retained['complete'] is True and retained['source_host_identity_only'] is True and retained['native_execution_approved'] is False)
    destinations={}
    for name,row in roles.items():
        path=row['path'];roots._path(path);_need(path not in destinations or _same(destinations[path],row));destinations[path]=row
        bind('role:'+name,'fixed-preparation/inputs/'+path,row['bytes'],row['sha256'])
    records=retained['files'];roots._keys(records,destinations);identities={(r['device'],r['inode']) for r in prepared['restored']['files'].values()}
    for path,expected_row in destinations.items():
        row=records[path];roots._keys(row,admission.RECORD_KEYS);absolute=INPUTS+'/'+path
        _need(row['path']==absolute and row['complete'] is True)
        for key in ('device','inode','expected_bytes','mode','written_bytes'):roots._int(row[key])
        _need(row['mode']==0o600 and row['expected_bytes']==row['written_bytes']==expected_row['bytes'] and row['expected_sha256']==expected_row['sha256'])
        metadata=row['metadata'];_metadata(metadata,seen)
        _need(metadata['path']==absolute and metadata['links']==1 and metadata['mode']==(stat.S_IFREG|0o600) and metadata['size']==expected_row['bytes'] and metadata['sha256']==expected_row['sha256'] and (metadata['device'],metadata['inode'])==(row['device'],row['inode']))
        identity=(row['device'],row['inode']);_need(identity not in identities);identities.add(identity)
    for identity in (*resolution_identities,*capture_identities):
        _need(identity not in identities and identity not in helper_identities);identities.add(identity)
    closed=tuple(sorted({'fixed-preparation/inputs/'+path for path in destinations}|{'fixed-preparation/inputs/'+name+'.json' for name in DOCS}))
    _need({path for path in index if path.startswith('fixed-preparation/inputs/')}==set(closed))
    remaining=tuple(sorted(path for path in index if path.startswith('fixed-preparation/') and path not in closed))
    return Result(tuple(refs),closed,remaining,PENDING,len(roles),len(destinations),len(dependencies),len(observer),_sha(prepared_raw),len(resolution_paths),tuple(sorted(resolution_paths)),len(command_paths),tuple(sorted(command_paths)),len(resource_paths),tuple(sorted(resource_paths)))

def verify(prepared_raw,documents,index_entries,restoration_policy_raw,restore_intent_raw,original_resource_raw):
    ok=False;result=None
    try:result=_verify(prepared_raw,documents,index_entries,restoration_policy_raw,restore_intent_raw,original_resource_raw);ok=True
    except Exception:pass
    if not ok:
        try:raise InputsRefusal('I refuse my prepared input correspondence.') from None
        except InputsRefusal as error:
            error.__cause__=None;error.__context__=None
            raise
    return result
