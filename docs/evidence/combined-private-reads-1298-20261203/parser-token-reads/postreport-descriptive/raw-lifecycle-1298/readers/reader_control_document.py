"""I derive reported projections from indexed documents; I authenticate no host."""
from dataclasses import dataclass,fields
import hashlib,json,math
import reader_roots as roots
import reader_control_capture as capture
import reader_publication as publication
import reader_epoch as epoch
import reader_json as grammar
import reader_query_lifecycle as raw_lifecycle
from reader_json import MAX_DOCUMENT,MAX_DEPTH,MAX_TOKENS,MAX_VALUES,MAX_STRING,_Invalid,_need,_encode,_pairs,_integer,_float,_nonnumber,_json,_same






SCHEMAS={
    'forced':('disk_guard','fixture_custody','forced_sampler','independent_parent_exit','lifecycle','mid_context','observation_refused_before_cleanup','owner_manifest_readback','owner_manifest_storage','policy','post_context','pre_context','ready','report_custody','report_mode','sampler_custody'),
    'held-writer':('coverage_count','coverage_start_index','detached_context','disk_guard','final_custody','guard','lifecycle','owner_manifest_readback','owner_manifest_storage','pre_context','protocol','writer_group')}
EXTRAS={'forced':('attach_or_suspension_established','kill_causation_established'),'held-writer':('kill_causation_established','kernel_delivery_bound_established')}
KINDS={'forced':'native_forced_fixture_source_result','held-writer':'native_held_writer_source_result'}
BINDINGS={'forced':'e48476233e8b5b79125e6c10f5c05ab511b273a279474c7bd4b4e5d53f55ae35','held-writer':'35b81c9abe4de8b1b94e823389dee7e3e801f78c4f2b60ad0b66f392e0c12456'}
PENDING=('actual_owner_caller_host_clock_credential_and_outer_provenance','raw_query_lifecycle_report_image_and_full_held_semantics','complete_reference_closure_and_independent_full_reader','whole_main_native_security_platform_and_release')
class DocumentRefusal(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Result:
    control:str
    document_reference:tuple
    prepared_sha256:str
    owner_reference:tuple
    reported_effective_uid:int
    controller_pid:int
    root:roots.Result
    capture:capture.Result
    publication:publication.Result
    lifecycle:raw_lifecycle.Result
    obligations:tuple=PENDING
    reported_control_document_relations_match:bool=True
    reported_publication_projection_bound:bool=True
    reported_protocol_projection_bound:bool=True
    reported_run_uid_bound:bool=True
    reported_raw_query_lifecycle_bound:bool=True
    actual_owner_custody_checked:bool=False
    caller_outcome_authenticated:bool=False
    source_host_authenticated:bool=False
    clock_authenticated:bool=False
    credential_history_checked:bool=False
    raw_control_semantics_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    security_accepted:bool=False
    platform_accepted:bool=False
    release_accepted:bool=False


def _sha(raw):return hashlib.sha256(raw).hexdigest()








def _keys(value,keys,reason):_need(type(value) is dict and set(value)==set(keys),reason)
def _index(rows):
    # I check the common subset before any child verifier, keeping this original tuple.
    index=roots._index(rows);previous=''
    for path,size,digest in rows:_need(previous<path,'index_order');previous=path
    return index

def _child(value,kind,true_fields,reason):
    _need(type(value) is kind,reason+'_type')
    for field in fields(kind):
        if field.type is bool:_need(getattr(value,field.name) is (field.name in true_fields),reason+'_claims')

def _verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows):
    _need(type(control) is str and control in SCHEMAS,'control');index=_index(index_rows)
    _need(type(policy_raw) is bytes and 0<len(policy_raw)<=roots.MAX_BUNDLE_FILE and _sha(policy_raw)==epoch.POLICY_SHA256,'policy_epoch')
    _need(type(manifest_raw) is bytes and _sha(manifest_raw)==epoch.MANIFEST_SHA256,'manifest_epoch')
    _need(type(streams) is tuple,'streams_type');previous=''
    for stream in streams:
        _need(type(stream) is tuple and len(stream)==2 and type(stream[0]) is str and type(stream[1]) is bytes,'stream_row')
        _need(previous<stream[0],'stream_order');previous=stream[0]
    root=roots.verify(ready_raw,run_raw,manifest_raw,inventory_raw,index_rows,epoch.MANIFEST_SHA256)
    _child(root,roots.Result,('supplied_inventory_relations_match','root_schema_relations_match'),'root')
    references={ref.role:ref for ref in root.references}
    def bind(role,path,raw):
        _need(type(raw) is bytes and 0<len(raw)<=MAX_DOCUMENT,'bound_bytes');wanted=(len(raw),_sha(raw));_need(index.get(path)==wanted,'document_index')
        if role is not None:
            ref=references.get(role);_need(type(ref) is roots.Reference and (ref.path,ref.bytes,ref.sha256)==(path,*wanted),'root_reference')
        return (path,*wanted)
    bind('document:prepared','documents/prepared.json',prepared_raw)
    document_ref=bind('document:'+control,'documents/'+control+'.json',control_raw)
    owner_ref=bind(None,'controls/'+control+'/manifest.json',owner_raw)
    prepared=_json(prepared_raw);document=_json(control_raw)
    _keys(document,('kind','contract','data','prepared_context','remaining_matrix_not_qualified','descriptive_raw_report_valid',*EXTRAS[control],*roots.FALSE),'control_keys')
    _need(document['kind']==KINDS[control] and document['remaining_matrix_not_qualified'] is True,'control_kind')
    for key in ('descriptive_raw_report_valid',*EXTRAS[control],*roots.FALSE):_need(document[key] is False,'control_claim')
    contract=document['contract'];_keys(contract,('binding_sha256','implementation_approved','native_execution_approved'),'contract_keys')
    _need(contract['binding_sha256']==BINDINGS[control] and contract['implementation_approved'] is False and contract['native_execution_approved'] is False,'contract_values')
    _need(_same(document['prepared_context'],prepared),'prepared_context')
    data=document['data'];_keys(data,SCHEMAS[control],'data_keys')
    storage_raw=_encode(data['owner_manifest_storage']);readback_raw=_encode(data['owner_manifest_readback'])
    protocol=data['fixture_custody' if control=='forced' else 'protocol'];_need(type(protocol) is dict,'protocol_object')
    events=protocol.get('events' if control=='forced' else 'rows');_need(type(events) is list and bool(events),'protocol_events')
    first=events[0];_need(type(first) is dict and type(first.get('row')) is dict,'protocol_first');ready=first['row'];pid=ready.get('controller')
    _need(type(pid) is int and 1<=pid<=2**31-1,'controller_pid')
    if control=='forced':_need(_same(data['ready'],ready),'forced_ready')
    protocols=(('fixture' if control=='forced' else 'held-parent',_encode(protocol)),)
    captured=capture.verify(control,owner_raw,storage_raw,streams,protocols,index_rows,pid)
    _child(captured,capture.Result,('reported_capture_relations_match','reported_exit_relations_match'),'capture')
    published=publication.verify(control,owner_raw,storage_raw,readback_raw,index_rows,root.reported_effective_uid)
    _child(published,publication.Result,('reported_publication_relations_match',),'publication')
    _need(captured.storage_projection_sha256==published.storage_sha256 and captured.source_publication_identity==published.source_identity[:2],'projection_identity')
    lifecycle=raw_lifecycle.verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows)
    _child(lifecycle,raw_lifecycle.Result,('reported_query_relations_match','reported_retained_order_relations_match'),'lifecycle')
    _need(lifecycle.root==root and lifecycle.capture==captured and lifecycle.document_reference==document_ref and
        lifecycle.owner_reference==owner_ref and lifecycle.controller_pid==pid and lifecycle.manifest_sha256==_sha(owner_raw),
        'lifecycle_consistency')
    return Result(control,document_ref,_sha(prepared_raw),owner_ref,root.reported_effective_uid,pid,root,captured,published,lifecycle)

def _refuse():
    try:raise DocumentRefusal('I refuse my reported control document.') from None
    except DocumentRefusal as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=True;raise

def verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows):
    ok=False;value=None
    try:value=_verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows);ok=True
    except Exception:pass
    if not ok:_refuse()
    return value
