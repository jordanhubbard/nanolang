"""I compose six reported control envelopes; I authenticate no host or full reader."""
from dataclasses import dataclass,fields
import hashlib,json,math
import reader_roots as roots
import reader_control_capture as capture
import reader_publication as publication
import reader_epoch as epoch
import reader_json as grammar
import reader_query_lifecycle as raw_lifecycle
import reader_sampler_policy as sampler_policy
from reader_json import MAX_DOCUMENT,MAX_DEPTH,MAX_TOKENS,MAX_VALUES,MAX_STRING,_Invalid,_need,_encode,_pairs,_integer,_float,_nonnumber,_json,_same

SCHEMAS={'live': ('absent', 'absent_context', 'absent_refusal', 'disk_guard', 'finish_request_ns', 'fixture_custody', 'generation_refusal', 'heartbeat', 'independent_parent_exit', 'lifecycle', 'owner_manifest_readback', 'owner_manifest_storage', 'pair', 'path_refusal', 'policy', 'post_context', 'pre_context', 'ready', 'report', 'report_custody', 'sampler_status', 'start_command', 'zombie', 'zombie_context', 'zombie_refusal'), 'wrong-parent': ('actual_child_parent', 'fixture_custody', 'launched_executables', 'mixed_context', 'mixed_query', 'owner_manifest_readback', 'owner_manifest_storage', 'policies', 'queried_parent', 'raw_query_rewritten', 'references', 'refusal', 'retained_queries'), 'nonfatal': ('arbitrary_signal_handlers_inspected', 'arm', 'fixture_custody', 'handler_acknowledgment', 'heartbeat', 'launched_executables', 'owner_manifest_readback', 'owner_manifest_storage', 'policy_incompatible', 'references', 'refusal', 'retained_queries'), 'alarm': ('absent_context', 'absent_refusal', 'arm', 'attach_success_established', 'disk_guard', 'finish_request_ns', 'fixture_custody', 'independent_parent_exit', 'lifecycle', 'mid_context', 'negative_sampler', 'note', 'owner_manifest_readback', 'owner_manifest_storage', 'policy', 'pre_context', 'ready', 'reap', 'report_custody', 'report_mode', 'sampler_custody', 'start_command', 'zombie_context', 'zombie_refusal'), 'forced': ('disk_guard', 'fixture_custody', 'forced_sampler', 'independent_parent_exit', 'lifecycle', 'mid_context', 'observation_refused_before_cleanup', 'owner_manifest_readback', 'owner_manifest_storage', 'policy', 'post_context', 'pre_context', 'ready', 'report_custody', 'report_mode', 'sampler_custody'), 'held-writer': ('coverage_count', 'coverage_start_index', 'detached_context', 'disk_guard', 'final_custody', 'guard', 'lifecycle', 'owner_manifest_readback', 'owner_manifest_storage', 'pre_context', 'protocol', 'row_policy', 'writer_group')}
OUTER_KEYS={'live': ('accepted_cleanup_cost', 'accepted_cpu_attribution', 'accepted_interior_postreport', 'accepted_speedup', 'adopted', 'data', 'descriptive_raw_report_valid', 'kind', 'original_gate_passed', 'prepared_context', 'release_accepted', 'remaining_matrix_not_qualified'), 'wrong-parent': ('accepted_cleanup_cost', 'accepted_cpu_attribution', 'accepted_interior_postreport', 'accepted_speedup', 'adopted', 'control', 'data', 'descriptive_raw_report_valid', 'kind', 'original_gate_passed', 'prepared_context', 'release_accepted', 'remaining_matrix_not_qualified'), 'nonfatal': ('accepted_cleanup_cost', 'accepted_cpu_attribution', 'accepted_interior_postreport', 'accepted_speedup', 'adopted', 'control', 'data', 'descriptive_raw_report_valid', 'kind', 'original_gate_passed', 'prepared_context', 'release_accepted', 'remaining_matrix_not_qualified'), 'alarm': ('accepted_cleanup_cost', 'accepted_cpu_attribution', 'accepted_interior_postreport', 'accepted_speedup', 'adopted', 'contract', 'data', 'descriptive_raw_report_valid', 'kind', 'original_gate_passed', 'prepared_context', 'release_accepted', 'remaining_matrix_not_qualified'), 'forced': ('accepted_cleanup_cost', 'accepted_cpu_attribution', 'accepted_interior_postreport', 'accepted_speedup', 'adopted', 'attach_or_suspension_established', 'contract', 'data', 'descriptive_raw_report_valid', 'kill_causation_established', 'kind', 'original_gate_passed', 'prepared_context', 'release_accepted', 'remaining_matrix_not_qualified'), 'held-writer': ('accepted_cleanup_cost', 'accepted_cpu_attribution', 'accepted_interior_postreport', 'accepted_speedup', 'adopted', 'contract', 'data', 'descriptive_raw_report_valid', 'kernel_delivery_bound_established', 'kill_causation_established', 'kind', 'original_gate_passed', 'prepared_context', 'release_accepted', 'remaining_matrix_not_qualified')}
EXTRAS={'live': (), 'wrong-parent': (), 'nonfatal': (), 'alarm': (), 'forced': ('attach_or_suspension_established', 'kill_causation_established'), 'held-writer': ('kernel_delivery_bound_established', 'kill_causation_established')}
KINDS={'live': 'native_live_fixture_source_result', 'wrong-parent': 'native_identity_fixture_source_result', 'nonfatal': 'native_identity_fixture_source_result', 'alarm': 'native_alarm_fixture_source_result', 'forced': 'native_forced_fixture_source_result', 'held-writer': 'native_held_writer_source_result'}
BINDINGS={'alarm': 'd6d13c50ff0fe823de862a3eb7b1802bf6d33e96d5be71125073c75c00e695bf', 'forced': 'e48476233e8b5b79125e6c10f5c05ab511b273a279474c7bd4b4e5d53f55ae35', 'held-writer': '35b81c9abe4de8b1b94e823389dee7e3e801f78c4f2b60ad0b66f392e0c12456'}
PROTOCOL_LABELS={'live': ('fixture',), 'wrong-parent': ('parent-a', 'parent-b'), 'nonfatal': ('nonfatal',), 'alarm': ('fixture',), 'forced': ('fixture',), 'held-writer': ('held-parent',)}
FRONTIERS={'live': (('disk_guard', 'independent_parent_exit', 'owner_manifest_readback', 'report', 'report_custody'), ('sampler_status.original_start_clock_and_native_row_policy',)), 'wrong-parent': (('owner_manifest_readback',), ('fixture_custody.*.disk_guard',)), 'nonfatal': (('owner_manifest_readback',), ('fixture_custody.*.disk_guard',)), 'alarm': (('attach_success_established', 'disk_guard', 'independent_parent_exit', 'owner_manifest_readback', 'report_custody', 'report_mode', 'sampler_custody'), ('negative_sampler.original_sample_start_clock_and_derived_upper_bound', 'negative_sampler.strict_attempt', 'negative_sampler.native_row_policy')), 'forced': (('disk_guard', 'independent_parent_exit', 'observation_refused_before_cleanup', 'owner_manifest_readback', 'report_custody', 'report_mode', 'sampler_custody'), ('forced_sampler.sample_start_ns', 'forced_sampler.refusal_ns', 'forced_sampler.startup.observed_ns', 'forced_sampler.native_owned_cleanup_finalizer_policy')), 'held-writer': (('disk_guard', 'final_custody', 'owner_manifest_readback', 'row_policy'), ('guard.pre_cleanup.checked_ns', 'coverage_count.original_observation', 'writer_group.pid_pgid_and_clock_observation', 'guard.native_owned_cleanup_notice_and_finalizer_policy'))}
OBLIGATIONS={'live': ('actual_owner_caller_host_clock_credential_and_outer_provenance', 'remaining_sampler_report_image_product_semantics', 'complete_reference_closure_and_independent_full_reader', 'whole_main_native_security_platform_and_release'), 'wrong-parent': ('actual_owner_caller_host_clock_credential_and_outer_provenance', 'remaining_fixture_image_product_semantics', 'complete_reference_closure_and_independent_full_reader', 'whole_main_native_security_platform_and_release'), 'nonfatal': ('actual_owner_caller_host_clock_credential_and_outer_provenance', 'remaining_fixture_image_product_semantics', 'complete_reference_closure_and_independent_full_reader', 'whole_main_native_security_platform_and_release'), 'alarm': ('actual_owner_caller_host_clock_credential_and_outer_provenance', 'remaining_sampler_report_image_product_semantics', 'complete_reference_closure_and_independent_full_reader', 'whole_main_native_security_platform_and_release'), 'forced': ('actual_owner_caller_host_clock_credential_and_outer_provenance', 'remaining_forced_report_sampler_image_product_semantics', 'complete_reference_closure_and_independent_full_reader', 'whole_main_native_security_platform_and_release'), 'held-writer': ('actual_owner_caller_host_clock_credential_and_outer_provenance', 'remaining_full_held_image_product_semantics', 'complete_reference_closure_and_independent_full_reader', 'whole_main_native_security_platform_and_release')}
DISCHARGED={'live': (('capture', ()), ('publication', ('projection_bytes_to_actual_control_document_binding', 'expected_effective_uid_to_run_host_projection_binding')), ('raw_lifecycle', ('four_route_publication_readback_not_checked',))), 'wrong-parent': (('capture', ()), ('publication', ('projection_bytes_to_actual_control_document_binding', 'expected_effective_uid_to_run_host_projection_binding')), ('raw_lifecycle', ('four_route_publication_readback_not_checked',))), 'nonfatal': (('capture', ()), ('publication', ('projection_bytes_to_actual_control_document_binding', 'expected_effective_uid_to_run_host_projection_binding')), ('raw_lifecycle', ('four_route_publication_readback_not_checked',))), 'alarm': (('capture', ()), ('publication', ('projection_bytes_to_actual_control_document_binding', 'expected_effective_uid_to_run_host_projection_binding')), ('raw_lifecycle', ('four_route_publication_readback_not_checked',))), 'forced': (('capture', ()), ('publication', ('projection_bytes_to_actual_control_document_binding', 'expected_effective_uid_to_run_host_projection_binding')), ('raw_lifecycle', ())), 'held-writer': (('capture', ()), ('publication', ('projection_bytes_to_actual_control_document_binding', 'expected_effective_uid_to_run_host_projection_binding')), ('raw_lifecycle', ()))}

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
    sampler_policy:object=None
    sampler_policy_present:bool=False
    reported_sampler_policy_consistent:bool=False
    envelope_data_keys:tuple=()
    raw_child_unvalidated_data_keys:tuple=()
    raw_child_record_only_fields:tuple=()
    additionally_relation_bound_keys:tuple=()
    discharged_child_obligations:tuple=()
    obligations:tuple=()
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

def _verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows,*,require_sampler_policy=False):
    _need(type(control) is str and control in SCHEMAS,'control');index=_index(index_rows)
    _need(type(require_sampler_policy) is bool,'sampler_policy_requirement')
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
    prepared=_json(prepared_raw);document=_json(control_raw);_keys(document,OUTER_KEYS[control],'control_keys')
    _need(document['kind']==KINDS[control] and document['remaining_matrix_not_qualified'] is True,'control_kind')
    for key in ('descriptive_raw_report_valid',*EXTRAS[control],*roots.FALSE):_need(document[key] is False,'control_claim')
    if control in ('wrong-parent','nonfatal'):_need(document['control']==control,'identity_control')
    if control in BINDINGS:
        contract=document['contract'];_keys(contract,('binding_sha256','implementation_approved','native_execution_approved'),'contract_keys')
        _need(contract['binding_sha256']==BINDINGS[control] and contract['implementation_approved'] is False and contract['native_execution_approved'] is False,'contract_values')
    _need(_same(document['prepared_context'],prepared),'prepared_context')
    data=document['data'];_need(type(data) is dict,'data_keys')
    sampling=control in ('live','alarm','forced')
    present=sampling and 'sampler_row_policy' in data
    expected=tuple(sorted((*SCHEMAS[control],'sampler_row_policy'))) if present else SCHEMAS[control]
    _keys(data,expected,'data_keys')
    _need(not (sampling and require_sampler_policy) or present,'sampler_policy_required')
    labels=PROTOCOL_LABELS[control];protocols=[];pid=None
    if control in ('wrong-parent','nonfatal'):
        _keys(data['fixture_custody'],labels,'identity_custody_labels');_keys(data['references'],labels,'identity_reference_labels')
    for label in labels:
        protocol=data['fixture_custody'][label]['protocol'] if control in ('wrong-parent','nonfatal') else data['protocol'] if control=='held-writer' else data['fixture_custody']
        _need(type(protocol) is dict,'protocol_object');events=protocol.get('rows' if control=='held-writer' else 'events');_need(type(events) is list and bool(events),'protocol_events')
        first=events[0];_need(type(first) is dict and type(first.get('row')) is dict,'protocol_first');ready=first['row'];candidate=ready.get('controller')
        _need(type(candidate) is int and 1<=candidate<=2**31-1,'controller_pid')
        if pid is None:pid=candidate
        else:_need(candidate==pid,'controller_pid_consistency')
        if control in ('wrong-parent','nonfatal'):
            reference=data['references'][label];_need(type(reference) is dict,'identity_reference');_need(_same(reference.get('ready'),ready),'identity_ready')
        elif control!='held-writer':_need(_same(data['ready'],ready),'fixture_ready')
        protocols.append((label,_encode(protocol)))
    protocols=tuple(protocols);storage_raw=_encode(data['owner_manifest_storage']);readback_raw=_encode(data['owner_manifest_readback'])
    captured=capture.verify(control,owner_raw,storage_raw,streams,protocols,index_rows,pid)
    _child(captured,capture.Result,('reported_capture_relations_match','reported_exit_relations_match'),'capture')
    protocol_children=dict(captured.protocols);_need(set(protocol_children)==set(labels),'captured_protocol_labels')
    for label in labels:
        child=protocol_children[label];_child(child,capture.protocols.Result,('reported_protocol_bytes_match',),'protocol')
        _need(child.controller_pid==pid,'captured_protocol_pid')
    published=publication.verify(control,owner_raw,storage_raw,readback_raw,index_rows,root.reported_effective_uid)
    _child(published,publication.Result,('reported_publication_relations_match',),'publication')
    _need(captured.storage_projection_sha256==published.storage_sha256 and captured.source_publication_identity==published.source_identity[:2],'projection_identity')
    lifecycle=raw_lifecycle.verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows)
    true_lifecycle=('reported_query_relations_match','reported_retained_order_relations_match')+(('reported_original_finish_request_bound',) if control in ('live','alarm') else ())
    _child(lifecycle,raw_lifecycle.Result,true_lifecycle,'lifecycle')
    _need(lifecycle.root==root and lifecycle.capture==captured and lifecycle.document_reference==document_ref and
        lifecycle.owner_reference==owner_ref and lifecycle.controller_pid==pid and lifecycle.manifest_sha256==_sha(owner_raw),'lifecycle_consistency')
    unvalidated,record_only=FRONTIERS[control]
    if present:unvalidated=tuple(sorted((*unvalidated,'sampler_row_policy')))
    _need((lifecycle.unvalidated_data_keys,lifecycle.record_only_fields)==(unvalidated,record_only),'raw_child_frontier')
    policy_result=None
    if present:
        # I parse the same owner bytes only after fresh capture/lifecycle verification.
        owner=capture._owner_json(owner_raw)
        samples=[row for row in owner['processes'] if row['label']=='sample']
        _need(len(samples)==1,'sampler_policy_owner')
        status_key={'live':'sampler_status','alarm':'negative_sampler','forced':'forced_sampler'}[control]
        policy_result=sampler_policy.verify(control,data['sampler_row_policy'],samples[0],data[status_key])
        _child(policy_result,sampler_policy.Result,('reported_sampler_policy_consistent',),'sampler_policy')
        _need(policy_result.control==control and policy_result.pid==samples[0]['pid'],'sampler_policy_binding')
    return Result(control,document_ref,_sha(prepared_raw),owner_ref,root.reported_effective_uid,pid,root,captured,published,lifecycle,
        sampler_policy=policy_result,sampler_policy_present=present,reported_sampler_policy_consistent=present,
        envelope_data_keys=tuple(sorted(data)),raw_child_unvalidated_data_keys=lifecycle.unvalidated_data_keys,
        raw_child_record_only_fields=lifecycle.record_only_fields,additionally_relation_bound_keys=('owner_manifest_readback',)+(('sampler_row_policy',) if present else ()),
        discharged_child_obligations=DISCHARGED[control],obligations=OBLIGATIONS[control])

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


def verify_policy_document(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows):
    """I require my current sampler capsule; full-reader authority stays false."""
    ok=False;value=None
    try:
        value=_verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows,require_sampler_policy=True);ok=True
    except Exception:pass
    if not ok:_refuse()
    return value
