"""I bind reported helper captures and images; I authenticate no native host or launch."""
from dataclasses import dataclass
import hashlib
import reader_inputs as inputs
import reader_helper_resolutions as resolutions
import reader_helper_capture as capture
import macho_image as macho

roots=inputs.roots
policy=inputs.capture_policy
COMMAND_FIELDS=('kind','version','key','argv','cwd','environment_sha256','declared_spawn_policy','wait_completion','owner_manifest','stdout','stderr','observer_before','observer_after','tools_before','tools_after','caller_returned')
RESOURCE_FIELDS=('kind','version','group','command_key','command_receipt_sha256','raw_bytes','raw_sha256','raw_decoded','canonical_resource','compiler_resource_parent')
SPAWN_POLICY=(('stdin_pipe',False),('start_new_session',True),('observe_exit',False),('reap_after_finalizers',False),('close_fds',True),('restore_signals',True))
PENDING=('original_caller_publication_failure_and_outer_outcome_custody','source_host_clock_signal_census_child_environment_session_and_stream_identity_authentication','qualified_tool_SDK_compiler_provenance_and_actual_native_image_behavior','trusted_package_full_reader_preparation_composition_main_native_and_release')
class HelperCommandRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Resource:
    group:str
    receipt_sha256:str
    command_receipt_sha256:str
    raw_bytes:int
    raw_sha256:str
    raw_decoded:str
    canonical_resource:str
    compiler_resource_parent:str

@dataclass(frozen=True,slots=True)
class Image:
    helper:str
    bytes:int
    sha256:str
    metadata_raw:bytes

@dataclass(frozen=True,slots=True)
class Result:
    prepared_sha256:str
    inventory_sha256:str
    components:tuple
    references:tuple
    validated_paths:tuple
    captures:tuple
    resource_resolutions:tuple
    images:tuple
    commands:int
    streams:int
    resource_documents:int
    image_documents:int
    semantic_obligations:tuple
    reported_relations_match:bool=True
    source_host_authenticated:bool=False
    clock_authenticated:bool=False
    signal_census_checked:bool=False
    child_environment_session_authenticated:bool=False
    source_stream_identity_checked:bool=False
    actual_owner_exit_qualified:bool=False
    publication_caller_outcome_checked:bool=False
    tool_SDK_compiler_images_authenticated:bool=False
    full_preparation_semantics_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(ok):
    if not ok:raise _Invalid('I refuse my helper command correspondence.')
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _typed(value,kind,true_names):return resolutions._typed(value,kind,true_names)
def _refuse():
    try:raise HelperCommandRefusal('I refuse my helper command correspondence.')
    except HelperCommandRefusal as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=False
        raise

def _resource_json(raw):
    _need(type(policy.MAX_RESOURCE_RECEIPT) is int and policy.MAX_RESOURCE_RECEIPT>0 and type(raw) is bytes and 0<len(raw)<=policy.MAX_RESOURCE_RECEIPT)
    return resolutions.resolution._json(raw)


def _argv(prepared,key):
    group,name=key.split(':');record=prepared['tools']['record'];compiler=record['tools']['clang']['path']
    if name=='compiler-version':return (compiler,'--version')
    if name=='compiler-resources':return (compiler,'-print-resource-dir')
    suffix='-dependencies' if name.endswith('-dependencies') else '-build';helper=name[:-len(suffix)];row=prepared['helpers'][helper]
    base=inputs.PREPARATION+'/'+group+'/'+helper
    fields=dict(compiler=compiler,source=row['source']['path'],sdk=record['sdk_resolved'],resource=row['compiler_resource_root'])
    if suffix=='-dependencies':return tuple(inputs.build_argv.dependency_argv(**fields,depfile=base+'.before.d'))
    return tuple(inputs.build_argv.compile_argv(**fields,helper=helper,linker=prepared['tools']['tools']['compiler-ld']['path'],output=base,depfile=base+'.after.d'))

def _verify(prepared_raw,documents,index_entries,restoration_policy_raw,restore_intent_raw,original_resource_raw,helper_resolution_inputs,command_inputs,resource_resolution_inputs,image_inputs):
    for cap in (policy.MAX_COMMAND_RECEIPT,policy.MAX_MANIFEST,policy.MAX_STREAM,policy.MAX_RESOURCE_RECEIPT,policy.MAX_HELPER_IMAGE):_need(type(cap) is int and cap>0)
    _need(type(command_inputs) is tuple and len(command_inputs)==10)
    for pair,key in zip(command_inputs,policy.COMMAND_KEYS):
        _need(type(pair) is tuple and len(pair)==5 and type(pair[0]) is str and pair[0]==key)
        for raw,limit,low in zip(pair[1:],(policy.MAX_COMMAND_RECEIPT,policy.MAX_MANIFEST,policy.MAX_STREAM,policy.MAX_STREAM),(1,1,0,0)):_need(type(raw) is bytes and low<=len(raw)<=limit)
    _need(type(resource_resolution_inputs) is tuple and len(resource_resolution_inputs)==2)
    for pair,(group,_) in zip(resource_resolution_inputs,policy.GROUPS):
        _need(type(pair) is tuple and len(pair)==2 and type(pair[0]) is str and pair[0]==group and type(pair[1]) is bytes and 0<len(pair[1])<=policy.MAX_RESOURCE_RECEIPT)
    _need(type(image_inputs) is tuple and len(image_inputs)==3)
    for pair,helper in zip(image_inputs,inputs.HELPERS):
        _need(type(pair) is tuple and len(pair)==2 and type(pair[0]) is str and pair[0]==helper and type(pair[1]) is bytes and 0<len(pair[1])<=policy.MAX_HELPER_IMAGE)
    shared=(prepared_raw,documents,index_entries,restoration_policy_raw,restore_intent_raw,original_resource_raw)
    admitted=_typed(inputs.verify(*shared),inputs.Result,('reported_copy_relations_match',))
    dependency=_typed(resolutions.verify(*shared,helper_resolution_inputs),resolutions.Result,('reported_relations_match',))
    inventory_sha=resolutions._inventory(index_entries)
    _need(roots._same([admitted.prepared_sha256,dependency.prepared_sha256,dependency.inventory_sha256,admitted.dependency_resolution_documents,dependency.documents,admitted.dependency_resolution_paths,admitted.helper_command_documents,admitted.compiler_resource_resolution_documents],[_sha(prepared_raw),_sha(prepared_raw),inventory_sha,6,6,dependency.validated_resolution_paths,10,2]))
    prepared=inputs._json(prepared_raw,inputs.MAX_PREPARED);index=roots._index(index_entries);public=prepared['helper_commands'];refs=[];captures=[];resources=[];images=[];last_tick=None;commands={};command_paths=[];resource_paths=[]
    identities={(row['device'],row['inode']) for group in ('commands','resources') for row in public[group].values()}
    for row in prepared['helpers'].values():
        identities.add((row['image']['device'],row['image']['inode']))
        identities.update((ref['device'],ref['inode']) for ref in row['dependency_resolution'].values())
    for group in ('restored','retained_inputs'):identities.update((row['device'],row['inode']) for row in prepared[group]['files'].values())
    def bind(role,path,raw):
        digest=_sha(raw);_need(index.get(path)==(len(raw),digest));refs.append(roots.Reference(role,path,len(raw),digest))
    for key,receipt_raw,manifest_raw,stdout,stderr in command_inputs:
        group,name=key.split(':');base='fixed-preparation/'+group+'/'+name;absolute=inputs.OUTPUT+'/'+base;label=name.replace('_','-');argv=_argv(prepared,key)
        bind('helper_command:'+key,base+'/command.json',receipt_raw);ref=public['commands'][key]
        _need(roots._same([ref['bytes'],ref['sha256']],[len(receipt_raw),_sha(receipt_raw)]));command_paths.append(base+'/command.json')
        value=inputs._json(receipt_raw,policy.MAX_COMMAND_RECEIPT);roots._keys(value,COMMAND_FIELDS);_need(receipt_raw==inputs._encode(value))
        _need(value['kind']=='preparatory_command_capture' and type(value['version']) is int and value['version']==1 and value['key']==key and value['caller_returned'] is True)
        _need(roots._same(value['argv'],list(argv)) and value['cwd']==inputs.SOURCE_ROOT and value['environment_sha256']==public['environment_sha256'])
        for when in ('before','after'):
            _need(roots._same(value['observer_'+when],prepared['observer']) and roots._same(value['tools_'+when],prepared['tools']))
        declared=value['declared_spawn_policy'];roots._keys(declared,tuple(key for key,_ in SPAWN_POLICY));_need(all(declared[key] is expected for key,expected in SPAWN_POLICY))
        identity=inputs._resolution_reference(value['owner_manifest'],absolute+'/manifest.json');_need(identity not in identities);identities.add(identity)
        bind('helper_owner:'+key,base+'/manifest.json',manifest_raw)
        _need(roots._same([value['owner_manifest']['bytes'],value['owner_manifest']['sha256']],[len(manifest_raw),_sha(manifest_raw)]))
        child=_typed(capture.verify(manifest_raw,stdout,stderr,label,argv,inputs.SOURCE_ROOT,absolute+'/capture',60),capture.Result,('reported_capture_relations_match',))
        manifest=inputs._json(manifest_raw,policy.MAX_MANIFEST);proc=manifest['processes'][0]
        expected=[_sha(manifest_raw),_sha(stdout),_sha(stderr),len(stdout),len(stderr),label,proc['pid'],argv,inputs.SOURCE_ROOT,len(manifest['ticks']),len(manifest['controller_owner']['initial_dispositions'])]
        actual=[child.manifest_sha256,child.stdout_sha256,child.stderr_sha256,child.stdout_bytes,child.stderr_bytes,child.label,child.pid,child.argv,child.cwd,child.tick_count,child.initial_signal_dispositions]
        _need(roots._same(actual,expected))
        wait=value['wait_completion'];roots._keys(wait,('deadline_ns','completion_ns'))
        for field in wait:roots._int(wait[field])
        _need(roots._same([wait['deadline_ns'],wait['completion_ns']],[child.wait_deadline_ns,child.completion_ns]))
        _need(last_tick is None or last_tick<=proc['spawn_start_ns']);last_tick=manifest['ticks'][-1]
        for channel,raw in (('stdout',stdout),('stderr',stderr)):
            _need(roots._same(value[channel],proc['files'][channel]));bind('helper_'+channel+':'+key,base+'/capture/'+label+'.'+channel,raw)
        if name=='compiler-version':_need(stdout==prepared['tools']['record']['version'].encode('utf-8'))
        captures.append(child);commands[key]=(value,receipt_raw,stdout)
    for (group,receipt_raw),(_,helpers) in zip(resource_resolution_inputs,policy.GROUPS):
        path='fixed-preparation/'+group+'/compiler-resource-resolution.json';bind('compiler_resource_resolution:'+group,path,receipt_raw);resource_paths.append(path);ref=public['resources'][group]
        _need(roots._same([ref['bytes'],ref['sha256']],[len(receipt_raw),_sha(receipt_raw)]))
        value=_resource_json(receipt_raw);roots._keys(value,RESOURCE_FIELDS);_need(receipt_raw==inputs._encode(value))
        key=group+':compiler-resources';_,command_raw,raw=commands[key]
        _need(value['kind']=='compiler_resource_resolution' and type(value['version']) is int and value['version']==1 and value['group']==group and value['command_key']==key and value['command_receipt_sha256']==_sha(command_raw))
        _need(raw.endswith(b'\n') and raw.count(b'\n')==1);decoded=raw[:-1].decode('utf-8',errors='strict');resolutions.resolution.words.raw_path(decoded)
        canonical=resolutions.resolution.words.canonical_path(value['canonical_resource']);parent=prepared['tools']['record']['tools']['clang']['path'].rsplit('/',2)[0]+'/lib/clang'
        _need(canonical.startswith(parent+'/') and value['compiler_resource_parent']==parent and all(prepared['helpers'][helper]['compiler_resource_root']==canonical for helper in helpers))
        _need(roots._same([value['raw_bytes'],value['raw_sha256'],value['raw_decoded']],[len(raw),_sha(raw),decoded]))
        resources.append(Resource(group,_sha(receipt_raw),_sha(command_raw),len(raw),_sha(raw),decoded,canonical,parent))
    for helper,raw in image_inputs:
        row=prepared['helpers'][helper];folder='held-helper' if helper=='owned_held_writer' else 'helpers';path='fixed-preparation/'+folder+'/'+helper
        bind('helper-image:'+helper,path,raw);_need(roots._same([row['image']['size'],row['image']['sha256']],[len(raw),_sha(raw)]))
        metadata=macho.image_metadata(raw);_need(type(metadata) is dict and metadata.get('kind')=='arm64_macho_image_metadata' and metadata.get('sha256')==_sha(raw) and metadata.get('full_executable_verification') is False and metadata.get('descriptive_raw_report_valid') is False)
        images.append(Image(helper,len(raw),_sha(raw),inputs._encode(metadata)))
    _need(admitted.helper_command_paths==tuple(sorted(command_paths)) and admitted.compiler_resource_resolution_paths==tuple(sorted(resource_paths)))
    return Result(_sha(prepared_raw),inventory_sha,(('inputs',admitted),('helper_resolutions',dependency)),tuple(refs),tuple(sorted(ref.path for ref in refs)),tuple(captures),tuple(resources),tuple(images),len(captures),len(captures)*2,len(resources),len(images),PENDING)

def verify(prepared_raw,documents,index_entries,restoration_policy_raw,restore_intent_raw,original_resource_raw,helper_resolution_inputs,command_inputs,resource_resolution_inputs,image_inputs):
    ok=False;result=None
    try:result=_verify(prepared_raw,documents,index_entries,restoration_policy_raw,restore_intent_raw,original_resource_raw,helper_resolution_inputs,command_inputs,resource_resolution_inputs,image_inputs);ok=True
    except Exception:pass
    if not ok:_refuse()
    return result
