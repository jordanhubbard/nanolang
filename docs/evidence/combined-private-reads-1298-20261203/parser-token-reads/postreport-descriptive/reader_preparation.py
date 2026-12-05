"""I compose reported preparation data without granting host or launch authority."""
from dataclasses import dataclass,fields,asdict
import hashlib
import json
import reader_inputs as inputs
import reader_source as source
import reader_provider as provider
import reader_helper_resolutions as helper_resolutions
import reader_helper_commands as helper_commands

roots=inputs.roots
admission=inputs.admission
SOURCE_NAMES=('tree','commit','catalog','bootstrap-policy','generated-index','restoration-policy')
PROVIDER_NAMES=('zip','metadata','job')
ADMISSION_NAMES=('restore-intent','original-resources',*admission.LABELS)
PENDING=('API_clock_source_host_and_job_origin_authentication','tool_SDK_interpreter_wrappers_and_native_helper_semantics','observer_package_completeness_and_pin_provenance','raw_helper_commands_dependency_rules_images_and_captures','raw_six_control_product_and_exit_semantics','generic_outer_artifact_ZIP_transport','trusted_outer_launch_outcome_and_complete_artifact_closure','whole_main_and_actual_native_host_qualification')

class CompositionRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Result:
    components:tuple
    references:tuple
    referenced_paths:tuple
    unreferenced_paths:tuple
    semantic_obligations:tuple
    inventory_paths:int
    inventory_sha256:str
    original_source_records:int
    original_tree_rows:int
    original_tree_oid:str
    original_provider_run:int
    original_provider_job:int
    original_provider_artifact:int
    original_provider_conclusion:str
    reported_diagnostic_job:tuple
    resource_documents:int
    resource_refreshes:int
    original_restored_files:int
    original_restored_bytes:int
    untransported_source_paths:tuple
    producer_python_version:str
    helper_resolution_documents:int
    helper_command_documents:int
    helper_stream_documents:int
    helper_resource_documents:int
    helper_image_documents:int
    partial_composition:bool=True
    source_content_transport_checked:bool=False
    policy_provenance_authenticated:bool=False
    source_host_authenticated:bool=False
    job_origin_authenticated:bool=False
    resource_observation_authenticated:bool=False
    full_preparation_semantics_checked:bool=False
    full_artifact_reference_closure_checked:bool=False
    trusted_outcome_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(value):
    if not value:raise _Invalid('I refuse my preparation reader composition.')

def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _derived(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('utf-8')

def _pairs(value,names,limits):
    _need(type(value) is tuple and len(value)==len(names));result={}
    for number,pair in enumerate(value):
        _need(type(pair) is tuple and len(pair)==2 and type(pair[0]) is str and pair[0]==names[number])
        raw=pair[1];_need(type(raw) is bytes and 0<len(raw)<=limits[number]);result[pair[0]]=raw
    return result

def _typed(value,kind,true_names):
    _need(type(value) is kind)
    for item in fields(kind):
        if item.type is bool:_need(type(getattr(value,item.name)) is bool and getattr(value,item.name) is (item.name in true_names))
    return value

def _refuse():
    try:raise CompositionRefusal('I refuse my preparation reader composition.')
    except CompositionRefusal as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=False
        raise


def _helper_bindings(child,admitted,resolved,index_entries,index):
    inventory_sha=_sha(_derived(tuple(sorted(index_entries))))
    _need(roots._same([child.prepared_sha256,child.inventory_sha256,child.commands,child.streams,child.resource_documents,child.image_documents],
        [admitted.prepared_sha256,inventory_sha,10,20,2,3]))
    _need(type(child.components) is tuple and len(child.components)==2)
    for pair,name,kind,true_names,original in zip(child.components,('inputs','helper_resolutions'),(inputs.Result,helper_resolutions.Result),
            (('reported_copy_relations_match',),('reported_relations_match',)),(admitted,resolved)):
        _need(type(pair) is tuple and len(pair)==2 and type(pair[0]) is str and pair[0]==name)
        nested=_typed(pair[1],kind,true_names)
        _need(_derived(asdict(nested))==_derived(asdict(original)))
    expected={}
    for key in inputs.capture_policy.COMMAND_KEYS:
        group,name=key.split(':');base='fixed-preparation/'+group+'/'+name;label=name.replace('_','-')
        expected['helper_command:'+key]=base+'/command.json';expected['helper_owner:'+key]=base+'/manifest.json'
        for channel in ('stdout','stderr'):expected['helper_'+channel+':'+key]=base+'/capture/'+label+'.'+channel
    for group,_ in inputs.capture_policy.GROUPS:expected['compiler_resource_resolution:'+group]='fixed-preparation/'+group+'/compiler-resource-resolution.json'
    for helper in inputs.HELPERS:expected['helper-image:'+helper]='fixed-preparation/'+('held-helper' if helper=='owned_held_writer' else 'helpers')+'/'+helper
    _need(type(child.references) is tuple and len(child.references)==45 and type(child.validated_paths) is tuple and child.validated_paths==tuple(sorted(expected.values())))
    seen=set()
    for ref in child.references:
        _need(type(ref) is roots.Reference and ref.role in expected and ref.role not in seen and ref.path==expected[ref.role]);seen.add(ref.role)
        roots._int(ref.bytes);roots._hex(ref.sha256);_need(index.get(ref.path)==(ref.bytes,ref.sha256))
    _need(seen==set(expected))


def _verify(prepared_raw,documents,index_entries,source_inputs,provider_inputs,admission_inputs,helper_resolution_inputs,command_inputs,resource_resolution_inputs,image_inputs):
    s=_pairs(source_inputs,SOURCE_NAMES,(source.git_tree.MAX_INPUT,282,source.MAX_JSON,source.MAX_JSON,63328,admission.MAX_JSON))
    p=_pairs(provider_inputs,PROVIDER_NAMES,(provider.ZIP_BYTES,1024**2,1024**2))
    a=_pairs(admission_inputs,ADMISSION_NAMES,(admission.MAX_JSON,)*len(ADMISSION_NAMES))
    d=_pairs(documents,inputs.DOCS,inputs.DOC_LIMITS);index=roots._index(index_entries)
    _need(len(s['commit'])==282 and len(s['generated-index'])==63328 and len(p['zip'])==provider.ZIP_BYTES)
    prepared=inputs._json(prepared_raw,inputs.MAX_PREPARED);roots._keys(prepared,('source','retained_inputs','observer','tools','restored','helpers','helper_commands'))
    bootstrap=inputs._json(d['bootstrap'],inputs.DOC_LIMITS[1],pinned_bootstrap=True)
    refs=[]
    def bind(role,path,raw):
        _need(index.get(path)==(len(raw),_sha(raw)));refs.append(roots.Reference(role,path,len(raw),_sha(raw)))
    bind('prepared','documents/prepared.json',prepared_raw)
    for name,raw in d.items():bind('input-document:'+name,'fixed-preparation/inputs/'+name+'.json',raw)
    bind('source-tree','fixed-preparation/inputs/provider-source-tree.txt',s['tree'])
    bind('generated-index','fixed-preparation/inputs/generated-index.json',s['generated-index'])
    for name,filename in (('zip','provider.zip'),('metadata','provider-metadata.json'),('job','provider-job.json')):bind('provider:'+name,'entry-inputs/'+filename,p[name])
    bind('restore-intent','fixed-preparation/restore-intent.json',a['restore-intent'])
    bind('original-resources','fixed-preparation/admission.json',a['original-resources'])
    for label in admission.LABELS:bind('resource:'+label,'resources/'+label+'/admission.json',a[label])
    source_records=_derived(prepared['source']['sources']);bootstrap_records=_derived(bootstrap['sources']);restored_raw=inputs._encode(prepared['restored'])
    # I call cheap gates first; any refusal prevents every later gate.
    i=_typed(inputs.verify(prepared_raw,documents,index_entries,s['restoration-policy'],a['restore-intent'],a['original-resources']),inputs.Result,('reported_copy_relations_match',))
    h=_typed(helper_resolutions.verify(prepared_raw,documents,index_entries,s['restoration-policy'],a['restore-intent'],a['original-resources'],helper_resolution_inputs),helper_resolutions.Result,('reported_relations_match',))
    _need(h.prepared_sha256==i.prepared_sha256 and h.inventory_sha256==_sha(_derived(tuple(sorted(index_entries)))) and h.documents==i.dependency_resolution_documents==6 and h.validated_resolution_paths==i.dependency_resolution_paths)
    c=_typed(helper_commands.verify(prepared_raw,documents,index_entries,s['restoration-policy'],a['restore-intent'],a['original-resources'],helper_resolution_inputs,command_inputs,resource_resolution_inputs,image_inputs),helper_commands.Result,('reported_relations_match',))
    _helper_bindings(c,i,h,index_entries,index)
    r=_typed(admission.verify_restore(a['restore-intent'],restored_raw,s['restoration-policy']),admission.RestorationResult,('reported_policy_relations_match',))
    q=_typed(admission.verify_resources(a['original-resources'],d['resource-admission'],tuple(a[label] for label in admission.LABELS)),admission.ResourceResult,('reported_policy_relations_match',))
    v=_typed(provider.verify(p['zip'],p['metadata'],p['job'],d['bootstrap'],d['provider_custody'],s['catalog'],s['restoration-policy']),provider.Result,('fixed_provider_data_relations_match','fixed_provider_crc_and_hash_streams_checked','provider_fingerprint_relations_checked','reported_Git_source_subset_checked'))
    g=_typed(source.verify_original(s['tree'],s['commit'],s['catalog'],s['bootstrap-policy'],source_records,bootstrap_records,s['generated-index']),source.Result,('original_commit_checked','original_tree_checked','reported_sources_match_original','reported_bootstrap_sources_match_original','generated_index_bytes_checked'))
    _need(g.root_oid==source.git_tree.ORIGINAL_TREE and g.source_records==5465 and g.bootstrap_git_records==1394)
    _need((g.tree_sha256,g.catalog_sha256,g.bootstrap_policy_sha256,g.generated_index_sha256,g.source_records_sha256,g.bootstrap_records_sha256)==tuple(_sha(raw) for raw in (s['tree'],s['catalog'],s['bootstrap-policy'],s['generated-index'],source_records,bootstrap_records)))
    _need(r.records==13 and r.reported_bytes==52644168 and (r.policy_sha256,r.intent_sha256,r.restored_sha256)==tuple(_sha(raw) for raw in (s['restoration-policy'],a['restore-intent'],restored_raw)))
    resource_raw=(a['original-resources'],d['resource-admission'],*(a[label] for label in admission.LABELS))
    _need(q.documents==9 and q.refreshes==7 and q.raw_sha256==tuple(_sha(raw) for raw in resource_raw))
    custody=inputs._json(d['provider_custody'],1024**2)
    _need(v.original_job_conclusion=='failure' and len(v.members)==1912 and v.reported_git_source_hashes==1394 and v.transported_git_source_files==0 and v.producer_python_version==custody['ast_fingerprint_python_version'])
    _need(v.untransported_source_paths==tuple(sorted(set(bootstrap['sources'])-{'modules/index.json'})))
    _need(i.prepared_sha256==_sha(prepared_raw))
    refs.extend(i.references);refs.extend(h.references);refs.extend(c.references);paths=tuple(sorted({row.path for row in refs}));unreferenced=tuple(sorted(set(index)-set(paths)))
    job=prepared['source']['job'];diagnostic=tuple((name,job[name]) for name in ('GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT','GITHUB_JOB','GITHUB_SHA','GITHUB_REPOSITORY'))
    components=(('inputs',i),('helper_resolutions',h),('helper_commands',c),('restoration',r),('resources',q),('provider',v),('source',g))
    inventory_sha=_sha(_derived(tuple(sorted(index_entries))))
    return Result(components,tuple(refs),paths,unreferenced,PENDING,len(index),inventory_sha,g.source_records,g.tree_rows,g.root_oid,provider.RUN,provider.JOB,provider.ARTIFACT,v.original_job_conclusion,diagnostic,q.documents,q.refreshes,r.records,r.reported_bytes,v.untransported_source_paths,v.producer_python_version,h.documents,c.commands,c.streams,c.resource_documents,c.image_documents)

def verify(prepared_raw,documents,index_entries,source_inputs,provider_inputs,admission_inputs,helper_resolution_inputs,command_inputs,resource_resolution_inputs,image_inputs):
    ok=False;value=None
    try:value=_verify(prepared_raw,documents,index_entries,source_inputs,provider_inputs,admission_inputs,helper_resolution_inputs,command_inputs,resource_resolution_inputs,image_inputs);ok=True
    except Exception:pass
    if not ok:_refuse()
    return value
