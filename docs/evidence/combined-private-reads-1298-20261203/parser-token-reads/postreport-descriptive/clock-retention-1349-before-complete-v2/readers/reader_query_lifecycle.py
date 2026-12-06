"""I bind reported raw queries and retained order; I authenticate no native run."""
from dataclasses import dataclass,fields
import copy,hashlib,json,re
from pathlib import PurePosixPath
import reader_roots as roots
import reader_control_capture as capture
import reader_epoch as epoch
import reader_json as grammar
import forced_sampler as forced
identity=capture.protocols.ordinary.identity
checks=capture.protocols.ordinary.checks
held=capture.protocols.held
NS=1000000000
CONTEXT=('controller_pid','parent_pid','child_pid','helper_pid','executable','outer_start_ns','outer_end_ns','helper_returncode')
CONSUMED={
'live':('finish_request_ns','fixture_custody','owner_manifest_storage','ready','policy','start_command','heartbeat','pre_context','post_context','zombie_context','absent_context','sampler_status','pair','zombie','absent','lifecycle','zombie_refusal','absent_refusal','path_refusal','generation_refusal'),
'wrong-parent':('fixture_custody','owner_manifest_storage','references','retained_queries','launched_executables','mixed_context','mixed_query','actual_child_parent','queried_parent','policies','refusal','raw_query_rewritten'),
'nonfatal':('fixture_custody','owner_manifest_storage','references','retained_queries','launched_executables','arm','handler_acknowledgment','heartbeat','refusal','policy_incompatible','arbitrary_signal_handlers_inspected'),
'alarm':('finish_request_ns','fixture_custody','owner_manifest_storage','ready','policy','start_command','pre_context','mid_context','zombie_context','absent_context','arm','note','reap','lifecycle','negative_sampler','zombie_refusal','absent_refusal'),
'forced':('fixture_custody','owner_manifest_storage','ready','policy','pre_context','mid_context','post_context','lifecycle','forced_sampler'),
'held-writer':('protocol','owner_manifest_storage','pre_context','detached_context','guard','lifecycle','writer_group','coverage_start_index','coverage_count')}
FORCED=set('kind clock label sampler_pid target_pid argv sample_start_ns control_deadline_ns refusal_ns cleanup_deadline_ns sampler_reap_observation_ns returncode forced_cleanup forced_actions pipes startup strict_refusal_text'.split())
HELD=set('kind clock parent_pid writer_pid parent_generation writer_generation g_ack_ns exit_notice_ns drain_deadline_ns refusal_ns cleanup_deadline_ns cleanup_action reap_observation_ns returncode pre_cleanup pipes refusal_messages classification absence_attempts'.split())
SAMPLE=set('kind clock label sampler_pid target_pid argv sample_start_ns sampler_reap_observation_ns normal_exit returncode forced_cleanup pipes'.split())
PIPE=set('eof first_read_zero_ns eof_processing_complete_ns total_bytes retained_bytes raw_hex sha256'.split())
PENDING=('native_owner_cached_policy_clock_credential_caller_and_outer_authentication','sampler_report_image_product_other_document_and_complete_reference_closure','trusted_tree_zip_outer_main_native_platform_security_release')

class LifecycleRefusal(RuntimeError):pass
class _Invalid(RuntimeError):
    def __init__(self,reason):self.reason=reason;super().__init__(reason)
@dataclass(frozen=True,slots=True)
class Result:
    control:str
    document_reference:tuple
    owner_reference:tuple
    manifest_sha256:str
    controller_pid:int
    root:roots.Result
    capture:capture.Result
    query_references:tuple
    recomputed_refusals:tuple
    replayed_lifecycle_projection:tuple
    lifecycle_claim_kind:str
    record_only_fields:tuple
    unvalidated_data_keys:tuple
    obligations:tuple
    reported_query_relations_match:bool=True
    reported_retained_order_relations_match:bool=True
    reported_original_finish_request_bound:bool=False
    original_finish_request_clock_observed:bool=False
    original_finish_request_ordering_bound:bool=False
    actual_owner_custody_checked:bool=False
    native_policies_cross_bound:bool=False
    sampler_full_status_checked:bool=False
    caller_outcome_authenticated:bool=False
    source_host_authenticated:bool=False
    clock_authenticated:bool=False
    signal_census_checked:bool=False
    raw_control_semantics_checked:bool=False
    full_artifact_reference_closure_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    platform_accepted:bool=False
    security_accepted:bool=False
    release_accepted:bool=False

def _need(ok,reason):
    if not ok:raise _Invalid(reason)
def _keys(v,keys,reason):_need(type(v) is dict and set(v)==set(keys),reason)
def _int(v,reason,low=0,high=2**127-1):
    _need(type(v) is int and low<=v<=high,reason);return v
def _same(a,b,reason):_need(grammar._same(a,b),reason)
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _encode(v):return grammar._encode(v)
def _freeze(v):
    if type(v) is dict:return tuple((k,_freeze(x)) for k,x in sorted(v.items()))
    if type(v) in (list,tuple):return tuple(_freeze(x) for x in v)
    return v
def _source(fn,kind,reason):
    try:return fn()
    except kind as error:raise _Invalid(reason) from error
def _child(v,kind,true,reason):
    _need(type(v) is kind,reason+'_type');flags=[f.name for f in fields(kind) if f.type is bool]
    _need(bool(flags) and set(true)<=set(flags) and all(getattr(v,k) is (k in true) for k in flags),reason+'_claims')
def _refusal(fn,kind,fragment,receipt,tag,observations):
    _keys(receipt,('expected_refusal','error'),'refusal_keys:'+tag)
    try:fn()
    except kind as error:
        _need(fragment in str(error),'refusal_source:'+tag)
        _need(receipt['expected_refusal'] is True and type(receipt['error']) is str and receipt['error']==str(error),'refusal_value:'+tag)
        observations.append((tag,str(error)));return
    raise _Invalid('refusal_missing:'+tag)
def _default_policy(ready):
    identity.require(type(ready) is dict and ready.get('event')=='owned-ready' and ready.get('kind') in ('live','alarm') and ready.get('nonfatal_fixture') is False,'I refuse a non-default alarm fixture policy')
    return dict(default_alarm_fixture_policy=True,arbitrary_signal_handlers_inspected=False)
def _original_order_replay(binder,arguments,*,absent_end_ns,finish_request_ns,quit_write_before_ns,fixture_terminal_ns):
    """I bind a reported original value to an interval; I authenticate no clock."""
    finish=_int(finish_request_ns,'finish_request_integer')
    _int(quit_write_before_ns,'quit_write_clock');_int(fixture_terminal_ns,'quit_terminal')
    _need(absent_end_ns<=finish,'finish_request_absence_order')
    _need(finish<=quit_write_before_ns<fixture_terminal_ns,'finish_request_quit_order')
    _need(quit_write_before_ns<finish+2*NS,'finish_request_q_deadline')
    return binder(**arguments,finish_request_ns=finish,fixture_terminal_ns=fixture_terminal_ns)

def _pipes(record,row,rawmap,base,*,forced_action=None):
    _keys(record,('stdout','stderr'),'pipes_keys')
    for name,p in record.items():
        _keys(p,PIPE,'pipe_keys');s=row['channels'][name];raw=rawmap[base+row['label']+'.'+name]
        _need(p['eof'] is True,'pipe_eof')
        for k in ('first_read_zero_ns','eof_processing_complete_ns','total_bytes','retained_bytes'):_int(p[k],'pipe_integer:'+k);_same(p[k],s[k],'pipe_binding:'+k)
        _need(type(p['raw_hex']) is str and p['raw_hex']==raw.hex() and type(p['sha256']) is str and p['sha256']==_sha(raw) and p['retained_bytes']==p['total_bytes']==len(raw),'pipe_bytes')
        _need(p['first_read_zero_ns']<=p['eof_processing_complete_ns']<=row['terminal_ns'],'pipe_order')
        if forced_action is not None:_need(forced_action<=p['first_read_zero_ns'],'pipe_action_order')
def _sampler_common(record,row,rawmap,base,child_pid,kind,keys):
    _keys(record,keys,'sampler_record_keys')
    _need(record['kind']==kind and record['clock']=='CLOCK_MONOTONIC' and record['label']=='sample','sampler_identity')
    for k,expected in [('sampler_pid',row['pid']),('target_pid',child_pid),('argv',row['argv']),('returncode',row['returncode']),('sampler_reap_observation_ns',row['terminal_ns'])]:_same(record[k],expected,'sampler_row:'+k)
    start=_int(record['sample_start_ns'],'sampler_start');end=row['terminal_ns']
    _need(start<=row['spawn_start_ns']<=row['spawn_returned_ns']<end,'sampler_spawn_order')
    _pipes(record['pipes'],row,rawmap,base);return start,end
def _forced_record(record,row,rawmap,base,child_pid):
    start,end=_sampler_common(record,row,rawmap,base,child_pid,'forced_control_sampler_v1',FORCED)
    _need(record['returncode']==-9 and type(record['returncode']) is int and record['forced_cleanup'] is True,'forced_status')
    for k,want in [('control_deadline_ns',start+forced.CONTROL_NS),('cleanup_deadline_ns',start+forced.CONTROL_NS+forced.CLEANUP_NS)]:_int(record[k],'forced_deadline:'+k);_need(record[k]==want,'forced_deadline_value:'+k)
    refused=_int(record['refusal_ns'],'forced_refusal')
    _need(record['control_deadline_ns']<=refused<=end<=record['cleanup_deadline_ns'],'forced_window')
    _same(record['forced_actions'],row['forced_actions'],'forced_actions')
    _need(len(record['forced_actions'])==1,'forced_action_count');action=record['forced_actions'][0];_keys(action,('reason','group','monotonic_ns','call_completed'),'forced_action_keys')
    _need(action['reason']==forced.REASON and action['group'] is True and action['call_completed'] is True,'forced_action')
    at=_int(action['monotonic_ns'],'forced_action_clock');_need(refused<=at<=end,'forced_action_order')
    _pipes(record['pipes'],row,rawmap,base,forced_action=at)
    startup=record['startup'];_keys(startup,('observed_ns','stdout_bytes','stdout_sha256','stderr_bytes','stderr_sha256'),'startup_keys')
    expected=forced.status.expected_stderr(row['argv']);first=expected.splitlines(keepends=True)[0]
    stamp=_int(startup['observed_ns'],'startup_stamp')
    _need(row['spawn_returned_ns']<=stamp<record['control_deadline_ns'],'startup_window')
    _need(type(startup['stdout_bytes']) is int and startup['stdout_bytes']==0 and startup['stdout_sha256']==_sha(b'') and type(startup['stderr_bytes']) is int and startup['stderr_bytes']==len(first) and startup['stderr_sha256']==_sha(first),'startup_bytes')
    out=rawmap[base+'sample.stdout'];err=rawmap[base+'sample.stderr']
    _need(out==b'' and len(err)>=len(first) and expected.startswith(err) and record['strict_refusal_text']==forced.REFUSAL,'forced_raw_status')
    return copy.deepcopy(record)
def _alarm_record(record,row,rawmap,base,child_pid):
    start,end=_sampler_common(record,row,rawmap,base,child_pid,'death_control_sampler_v1',SAMPLE|{'strict_attempt'})
    _need(type(record['returncode']) is int and 0<=record['returncode']<=255 and record['normal_exit'] is True and record['forced_cleanup'] is False,'alarm_record_status')
    _need(end<=start+held.status.SAMPLE_NS,'alarm_reported_sample_window')
    for p in record['pipes'].values():_need(start<p['first_read_zero_ns'],'alarm_pipe_start')
    attempt=record['strict_attempt'];_keys(attempt,('accepted','refusal_text'),'strict_attempt_keys')
    _need(type(attempt['accepted']) is bool and (attempt['refusal_text'] is None if attempt['accepted'] else type(attempt['refusal_text']) is str),'strict_attempt_report')
    return copy.deepcopy(record)

def _verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows):
    _need(type(control) is str and control in CONSUMED,'control')
    _need(type(policy_raw) is bytes and _sha(policy_raw)==epoch.POLICY_SHA256,'policy_epoch')
    index=roots._index(index_rows);_need(all(a[0]<b[0] for a,b in zip(index_rows,index_rows[1:])),'index_order')
    root=roots.verify(ready_raw,run_raw,manifest_raw,inventory_raw,index_rows,epoch.MANIFEST_SHA256)
    _child(root,roots.Result,('supplied_inventory_relations_match','root_schema_relations_match'),'root')
    refs={r.role:r for r in root.references}
    def bind(role,path,raw):
        _need(type(raw) is bytes and 0<len(raw)<=grammar.MAX_DOCUMENT,'bound_bytes')
        pair=(len(raw),_sha(raw));_need(index.get(path)==pair,'index_binding:'+path)
        if role is not None:
            ref=refs.get(role);_need(type(ref) is roots.Reference and (ref.path,ref.bytes,ref.sha256)==(path,*pair),'root_reference:'+role)
        return (path,*pair)
    document_ref=bind('document:'+control,'documents/'+control+'.json',control_raw);bind('document:prepared','documents/prepared.json',prepared_raw)
    owner_ref=bind(None,'controls/'+control+'/manifest.json',owner_raw)
    document=_source(lambda:grammar._json(control_raw),grammar._Invalid,'control_json')
    prepared=_source(lambda:grammar._json(prepared_raw),grammar._Invalid,'prepared_json')
    kind={'live':'native_live_fixture_source_result','alarm':'native_alarm_fixture_source_result','forced':'native_forced_fixture_source_result','held-writer':'native_held_writer_source_result'}.get(control,'native_identity_fixture_source_result')
    _need(document.get('kind')==kind and document.get('remaining_matrix_not_qualified') is True,'document_kind')
    for k in ('descriptive_raw_report_valid',*roots.FALSE):_need(document.get(k) is False,'document_claim:'+k)
    if control in ('wrong-parent','nonfatal'):_need(document.get('control')==control,'identity_control')
    _same(document.get('prepared_context'),prepared,'prepared_context')
    data=document.get('data');_need(type(data) is dict and set(CONSUMED[control])<=set(data),'consumed_data_keys')
    if control not in ('live','alarm'):_need('finish_request_ns' not in data,'finish_request_unexpected')
    if control in ('wrong-parent','nonfatal'):
        labels=('parent-a','parent-b') if control=='wrong-parent' else ('nonfatal',)
        custody=data['fixture_custody'];_keys(custody,labels,'identity_custody_keys')
        protocol_map={label:custody[label]['protocol'] for label in labels}
    else:
        labels=('held-parent',) if control=='held-writer' else ('fixture',)
        protocol_map={labels[0]:data['protocol' if control=='held-writer' else 'fixture_custody']}
    first=protocol_map[labels[0]];events=first['rows' if control=='held-writer' else 'events']
    _need(type(events) is list and bool(events) and type(events[0]) is dict and type(events[0].get('row')) is dict,'protocol_candidate')
    candidate=_int(events[0]['row'].get('controller'),'protocol_candidate_pid',1,2**31-1)
    captured=capture.verify(control,owner_raw,_encode(data['owner_manifest_storage']),streams,tuple((k,_encode(v)) for k,v in protocol_map.items()),index_rows,candidate)
    _child(captured,capture.Result,('reported_capture_relations_match','reported_exit_relations_match'),'capture')
    children=dict(captured.protocols);_need(set(children)==set(labels),'protocol_labels')
    for c in children.values():_child(c,capture.protocols.Result,('reported_protocol_bytes_match',),'protocol')
    pid=children[labels[0]].controller_pid;_need(pid==candidate and all(c.controller_pid==pid for c in children.values()),'protocol_reported_pid')
    owner=capture._owner_json(owner_raw);rows={r['label']:r for r in owner['processes']};rawmap=dict(streams);base='controls/'+control+'/capture/'
    used={};query_refs=[];refusals=[];record_only=[];obligations=list(PENDING)
    def query(label,context,parent,child,executable):
        _need(label in rows and label not in used,'query_label:'+label);r=rows[label];_keys(context,CONTEXT,'context_keys:'+label)
        for k in CONTEXT:
            if k!='executable':_int(context[k],'context_integer:'+label+':'+k,-255 if k=='helper_returncode' else 1 if k.endswith('_pid') else 0,2**31-1 if k.endswith('_pid') else 255 if k=='helper_returncode' else 2**127-1)
        for k,v in [('controller_pid',pid),('parent_pid',parent),('child_pid',child),('helper_pid',r['pid']),('helper_returncode',r['returncode']),('executable',executable)]:_same(context[k],v,'context_binding:'+label+':'+k)
        _need(context['outer_start_ns']<=r['spawn_start_ns']<=r['spawn_returned_ns']<=r['terminal_ns']<=context['outer_end_ns'],'context_brackets:'+label)
        raw=rawmap[base+label+'.stdout'];packet=_source(lambda:identity.parse_query(raw),identity.Refusal,'query_parse:'+label)
        used[label]=(packet,context,raw);query_refs.append((base+label+'.stdout',len(raw),_sha(raw)));return packet
    def live(packet,context,generations=None):
        return _source(lambda:identity.validate_query(packet,**context,**({} if generations is None else {'expected_generations':generations})),identity.Refusal,'query_live')
    def command(protocol,letter):
        found=[x['row'] for x in protocol['events'] if x['row'].get('event')=='owned-command' and x['row'].get('command')==letter]
        _need(len(found)==1,'command:'+letter);return found[0]
    def event(protocol,event_name):
        found=[x['row'] for x in protocol['events'] if x['row'].get('event')==event_name];_need(len(found)==1,'event:'+event_name);return found[0]
    def write(protocol,letter):
        found=[w for w in protocol['writes'] if w['command']==letter];_need(len(found)==1,'write:'+letter);return found[0]
    def retained(receipt,fn,fragment,tag):_refusal(fn,identity.Refusal,fragment,receipt,tag,refusals)
    replay={};claim='source_reported_relations_only'
    if control in ('live','alarm','forced'):
        protocol=protocol_map['fixture'];child=children['fixture'];fixture=rows['fixture'];ready=protocol['events'][0]['row'];sample=rows['sample']
        _same(data['ready'],ready,'ready_binding');_same(data['policy'],_source(lambda:_default_policy(ready),identity.Refusal,'default_policy'),'policy_binding')
        pc=data['pre_context'];pre=query(control+'-pre',pc,child.parent_pid,child.child_pid,capture.FIXTURE);pre_live=live(pre,pc);generations=pre_live['generations']
        if control in ('live','alarm'):_same(data['start_command'],command(protocol,'g'),'start_command')
        if control=='live':
            poc=data['post_context'];post=query('live-post',poc,child.parent_pid,child.child_pid,capture.FIXTURE);live(post,poc,generations)
            status=data['sampler_status'];start,end=_sampler_common(status,sample,rawmap,base,child.child_pid,'owned_sampler_status_v1',SAMPLE|{'expected_stderr_sha256'})
            _source(lambda:held.status.validate(status),held.status.StatusRefusal,'live_status_data')
            pair=_source(lambda:identity.validate_pair(pre,post,pre_context=pc,post_context=poc,sample_start_ns=start,sample_end_ns=end),identity.Refusal,'live_pair')
            _same(data['pair'],pair,'live_pair_projection')
            _need(poc['outer_end_ns']-pc['outer_start_ns']<=identity._phase.ADMISSION_NS and poc['outer_end_ns']<=write(protocol,'h')['before_ns'],'live_schedule')
            _same(data['heartbeat'],command(protocol,'h'),'heartbeat_projection')
            zc=data['zombie_context'];ac=data['absent_context']
            zombie=query('owned-zombie',zc,child.parent_pid,child.child_pid,capture.FIXTURE);absent=query('owned-absent',ac,child.parent_pid,child.child_pid,capture.FIXTURE)
            retained(data['zombie_refusal'],lambda:identity.validate_query(zombie,**zc),'zombie, stopped' if zc['helper_returncode']==0 else 'failed identity helper','zombie_refusal')
            retained(data['absent_refusal'],lambda:identity.validate_query(absent,**ac),'failed identity helper','absent_refusal')
            z=_source(lambda:identity.decode_unlive(zombie,state='zombie',expected_generations=generations,**zc),identity.Refusal,'zombie_data')
            a=_source(lambda:identity.decode_unlive(absent,state='absent',expected_generations=generations,**ac),identity.Refusal,'absent_data')
            _same(data['zombie'],z,'zombie_projection');_same(data['absent'],a,'absent_projection')
            kwargs=dict(pre_packet=pre,pre_context=pc,zombie_packet=zombie,zombie_context=zc,absent_packet=absent,absent_context=ac,ready=ready,request_exit=command(protocol,'x'),note=event(protocol,'owned-exit-note'),reap=command(protocol,'r'),finished=event(protocol,'owned-finished'),fixture_returncode=fixture['returncode'])
            replay=_source(lambda:_original_order_replay(checks.bind_negative_lifecycle,kwargs,absent_end_ns=ac['outer_end_ns'],finish_request_ns=data['finish_request_ns'],quit_write_before_ns=write(protocol,'q')['before_ns'],fixture_terminal_ns=fixture['terminal_ns']),identity.Refusal,'live_retained_lifecycle')
            wrong_path=dict(pc,executable=str(PurePosixPath(capture.FIXTURE).with_name('wrong-owned_fixture')))
            retained(data['path_refusal'],lambda:identity.validate_query(pre,**wrong_path),'retained executable path','path_refusal')
            wrong=copy.deepcopy(generations);token=list(wrong['child']);token[-1]=1 if token[-1]!=1 else 2;wrong['child']=tuple(token)
            retained(data['generation_refusal'],lambda:identity.validate_query(pre,**pc,expected_generations=wrong),'changed child generation','generation_refusal')
            record_only.append('sampler_status.original_start_clock_and_native_row_policy')
        elif control=='alarm':
            mc=data['mid_context'];mid=query('alarm-mid',mc,child.parent_pid,child.child_pid,capture.FIXTURE);live(mid,mc,generations)
            zc=data['zombie_context'];ac=data['absent_context']
            zombie=query('alarm-zombie',zc,child.parent_pid,child.child_pid,capture.FIXTURE);absent=query('alarm-absent',ac,child.parent_pid,child.child_pid,capture.FIXTURE)
            retained(data['zombie_refusal'],lambda:identity.validate_query(zombie,**zc),'zombie, stopped' if zc['helper_returncode']==0 else 'failed identity helper','zombie_refusal')
            retained(data['absent_refusal'],lambda:identity.validate_query(absent,**ac),'failed identity helper','absent_refusal')
            sampler=_alarm_record(data['negative_sampler'],sample,rawmap,base,child.child_pid)
            for key,expected in [('arm',command(protocol,'z')),('note',event(protocol,'owned-exit-note')),('reap',command(protocol,'r'))]:_same(data[key],expected,'alarm_projection:'+key)
            kwargs=dict(pre_packet=pre,pre_context=pc,mid_packet=mid,mid_context=mc,zombie_packet=zombie,zombie_context=zc,absent_packet=absent,absent_context=ac,ready=ready,arm=data['arm'],note=data['note'],reap=data['reap'],finished=event(protocol,'owned-finished'),fixture_returncode=fixture['returncode'],sample_start_ns=sampler['sample_start_ns'],sampler_spawn_returned_ns=sample['spawn_returned_ns'],sample_end_ns=sampler['sampler_reap_observation_ns'])
            replay=_source(lambda:_original_order_replay(checks.bind_alarm_lifecycle,kwargs,absent_end_ns=ac['outer_end_ns'],finish_request_ns=data['finish_request_ns'],quit_write_before_ns=write(protocol,'q')['before_ns'],fixture_terminal_ns=fixture['terminal_ns']),identity.Refusal,'alarm_retained_lifecycle')
            record_only.extend(('negative_sampler.original_sample_start_clock_and_derived_upper_bound','negative_sampler.strict_attempt','negative_sampler.native_row_policy'))
        else:
            mc=data['mid_context'];poc=data['post_context']
            mid=query('forced-mid',mc,child.parent_pid,child.child_pid,capture.FIXTURE);post=query('forced-post',poc,child.parent_pid,child.child_pid,capture.FIXTURE)
            live(mid,mc,generations);live(post,poc,generations)
            sampler=_forced_record(data['forced_sampler'],sample,rawmap,base,child.child_pid)
            replay=_source(lambda:forced.bind_lifecycle(pre_packet=pre,pre_context=pc,mid_packet=mid,mid_context=mc,post_packet=post,post_context=poc,ready=ready,rows=protocol['events'],writes=protocol['writes'],finished=event(protocol,'owned-finished'),fixture_returncode=fixture['returncode'],sampler=sampler,spawn_returned_ns=sample['spawn_returned_ns'],fixture_terminal_ns=fixture['terminal_ns']),(forced.status.StatusRefusal,forced.checks.identity.Refusal),'forced_lifecycle')
            record_only.extend(('forced_sampler.sample_start_ns','forced_sampler.refusal_ns','forced_sampler.startup.observed_ns','forced_sampler.native_owned_cleanup_finalizer_policy'))
        _same(data['lifecycle'],replay,'lifecycle_projection')
        if control in ('live','alarm'):
            claim='replayed_under_reported_original_finish_request'
            obligations.append('reported_original_finish_request_requires_source_host_clock_authentication')
        else:claim='retained_forced_query_and_lifecycle_relations'
    elif control in ('wrong-parent','nonfatal'):
        references=data['references'];_keys(references,labels,'identity_references')
        expected_refs={};pre_states={};post_ends=[]
        _same(data['launched_executables'],[{k:r[k] for k in ('label','pid','argv')} for r in owner['processes']],'launched_executables')
        for label in labels:
            child=children[label];protocol=protocol_map[label];ready=protocol['events'][0]['row'];ref=references[label]
            _keys(ref,('ready','policy','start_command','pre_context','pre_live','post_context','post_live','finish_commands'),'reference_keys:'+label)
            _keys(data['fixture_custody'][label],('protocol','disk_guard','independent_parent_exit','exit_data_kind','coverage_armed'),'fixture_custody_keys')
            _same(data['fixture_custody'][label]['independent_parent_exit'],rows[label]['exit_observation'],'identity_exit_projection')
            _need(data['fixture_custody'][label]['exit_data_kind']=='notice_only_unarmed' and data['fixture_custody'][label]['coverage_armed'] is False,'identity_notice_policy')
            _same(ref['ready'],ready,'identity_ready')
            policy=_default_policy(ready) if control=='wrong-parent' else dict(known_nonfatal_fixture_policy=True,arbitrary_signal_handlers_inspected=False)
            if control=='nonfatal':_need(ready['kind']=='nonfatal' and ready['nonfatal_fixture'] is True,'nonfatal_kind')
            _same(ref['policy'],policy,'identity_policy');_same(ref['start_command'],command(protocol,'g'),'identity_start')
            pc=ref['pre_context'];poc=ref['post_context']
            pre=query(label+'-pre',pc,child.parent_pid,child.child_pid,capture.FIXTURE);post=query(label+'-post',poc,child.parent_pid,child.child_pid,capture.FIXTURE)
            pre_state=live(pre,pc);post_state=live(post,poc,pre_state['generations']);pre_states[label]=pre_state
            _same(ref['pre_live'],pre_state,'identity_pre_live');_same(ref['post_live'],post_state,'identity_post_live')
            _need(pc['outer_end_ns']<=poc['outer_start_ns'] and poc['outer_end_ns']<=write(protocol,'x')['before_ns'],'identity_query_order');post_ends.append(poc['outer_end_ns'])
            _keys(ref['finish_commands'],('x','r','q'),'finish_commands')
            for letter in ('x','r'):_same(ref['finish_commands'][letter],command(protocol,letter),'finish_command:'+letter)
            # q returns the completed protocol before bind_capture adds these THREE fields.
            q={k:v for k,v in protocol.items() if k not in ('stdout_custody_checked','owner_manifest_checked','full_artifact_readback_not_checked')}
            _same(ref['finish_commands']['q'],q,'finish_command:q')
            for query_label in (label+'-pre',label+'-post'):expected_refs[query_label]=child.parent_pid
        if control=='wrong-parent':
            a,b=(children[label] for label in labels);mc=data['mixed_context'];mixed=query('wrong-parent-query',mc,a.parent_pid,b.child_pid,capture.FIXTURE)
            retained(data['refusal'],lambda:identity.validate_query(mixed,**mc),'wrong child first BSD parent chain','wrong_parent_refusal')
            _same(data['actual_child_parent'],b.parent_pid,'actual_child_parent');_same(data['queried_parent'],a.parent_pid,'queried_parent')
            _need(data['raw_query_rewritten'] is False,'raw_query_rewritten')
            _same(data['policies'],[_default_policy(protocol_map[label]['events'][0]['row']) for label in labels],'identity_policies')
            _same(data['mixed_query'],data['retained_queries'].get('wrong-parent-query'),'mixed_projection');expected_refs['wrong-parent-query']=b.parent_pid
            _need(max(references[label]['pre_context']['outer_end_ns'] for label in labels)<=mc['outer_start_ns'] and mc['outer_end_ns']<=min(references[label]['post_context']['outer_start_ns'] for label in labels),'mixed_query_order')
            _need(max(post_ends)<=write(protocol_map['parent-a'],'x')['before_ns'] and rows['parent-a']['terminal_ns']<=write(protocol_map['parent-b'],'x')['before_ns'],'identity_finish_order')
        else:
            protocol=protocol_map['nonfatal'];ready=protocol['events'][0]['row']
            for key,letter in [('arm','z'),('handler_acknowledgment','a'),('heartbeat','h')]:_same(data[key],command(protocol,letter),'nonfatal_command:'+letter)
            _need(data['policy_incompatible'] is True and data['arbitrary_signal_handlers_inspected'] is False,'nonfatal_policy_claims')
            retained(data['refusal'],lambda:_default_policy(ready),'non-default alarm fixture policy','nonfatal_policy_refusal')
            _need(references['nonfatal']['pre_context']['outer_end_ns']<=write(protocol,'z')['before_ns'] and command(protocol,'h')['after_ns']<=references['nonfatal']['post_context']['outer_start_ns'],'nonfatal_ack_order')
        _keys(data['retained_queries'],expected_refs,'retained_query_labels')
        facts={}
        for label,parent in expected_refs.items():
            packet,ctx,raw=used[label];v=data['retained_queries'][label]
            _keys(v,('bytes','sha256','context','generations','brackets'),'retained_query_keys')
            a,b,start,end,path,pg,pb=_source(lambda:identity._query_parent(packet,**ctx),identity.Refusal,'retained_parent')
            cg,cb=_source(lambda:identity.process_read(packet['child'],ctx['child_pid'],parent,path,'retained child'),identity.Refusal,'retained_child')
            _need(a<=start<=pb[0]<pb[1]<=cb[0]<cb[1]<=end<=b,'retained_query_brackets')
            actual=dict(bytes=len(raw),sha256=_sha(raw),context=ctx,generations=dict(parent=pg,child=cg),brackets=dict(outer=(a,b),collection=(start,end),parent=pb,child=cb))
            _same(v,actual,'retained_query_facts:'+label);facts[label]=actual['generations']
        if control=='wrong-parent':_same(facts['wrong-parent-query'],dict(parent=pre_states['parent-a']['generations']['parent'],child=pre_states['parent-b']['generations']['child']),'mixed_generations')
        replay=dict(generations=facts);claim='reported_identity_references_and_command_order'
        record_only.append('fixture_custody.*.disk_guard')
    else:
        protocol=protocol_map['held-parent'];child=children['held-parent'];row=rows['held-parent'];pc=data['pre_context'];dc=data['detached_context']
        pre=query('held-pre',pc,child.parent_pid,child.child_pid,capture.HELD);generations=live(pre,pc)['generations']
        detached=query('held-detached',dc,child.parent_pid,child.child_pid,capture.HELD)
        record=_held_record(data['guard'],row,protocol,rawmap,base,generations)
        absence=[]
        for item in record['absence_attempts']:
            ctx=item['context'];query(item['label'],ctx,child.parent_pid,child.child_pid,capture.HELD);raw=used[item['label']][2];absence.append(raw)
            _need(item['bytes']==len(raw) and item['sha256']==_sha(raw),'held_absence_bytes')
        start=_int(data['coverage_start_index'],'coverage_start');count=_int(data['coverage_count'],'coverage_count')
        iterations=row['exit_observation']['exit_iterations']
        _need(start==row['exit_observation']['exit_coverage_index'] and start<count<=len(iterations),'held_coverage_slice_bounds')
        group=data['writer_group'];_keys(group,('before_ns','after_ns','pid','pgid'),'writer_group')
        for k,v in group.items():_int(v,'writer_group:'+k,1 if k in ('pid','pgid') else 0)
        replay=_source(lambda:held.bind_lifecycle(record,pre_packet=pre,pre_context=pc,detached_packet=detached,detached_context=dc,absence_packets=absence,protocol=protocol,group=group,iterations=iterations[start:count]),held.identity.Refusal,'held_lifecycle')
        _same(data['lifecycle'],replay,'held_lifecycle_projection');claim='retained_held_query_and_lifecycle_relations'
        record_only.extend(('guard.pre_cleanup.checked_ns','coverage_count.original_observation','writer_group.pid_pgid_and_clock_observation','guard.native_owned_cleanup_notice_and_finalizer_policy'))
    helpers=set(rows)-set(labels)-{'sample'};_need(set(used)==helpers,'all_query_streams_consumed')
    if control in ('live','wrong-parent','nonfatal','alarm'):obligations.append('four_route_publication_readback_not_checked')
    return Result(control,document_ref,owner_ref,_sha(owner_raw),pid,root,captured,tuple(sorted(query_refs)),tuple(refusals),_freeze(replay),claim,tuple(record_only),tuple(sorted(set(data)-set(CONSUMED[control]))),tuple(obligations),reported_original_finish_request_bound=control in ('live','alarm'))

def _held_record(record,row,protocol,rawmap,base,generations):
    _keys(record,HELD,'held_record_keys')
    _need(record['kind']=='held_writer_guard_v1' and record['clock']=='CLOCK_MONOTONIC','held_record_kind')
    for k,v in [('parent_pid',row['pid']),('writer_pid',generations['child'][0]),('parent_generation',generations['parent']),('writer_generation',generations['child']),('g_ack_ns',protocol['rows'][1]['row']['after_ns']),('exit_notice_ns',row['exit_observation']['exit_notice_ns']),('reap_observation_ns',row['terminal_ns']),('returncode',row['returncode']),('refusal_messages',row['exit_observation']['exit_refusals'])]:_same(record[k],v,'held_row:'+k)
    g=_int(record['g_ack_ns'],'held_g');notice=_int(record['exit_notice_ns'],'held_notice');end=_int(record['reap_observation_ns'],'held_reap');deadline=notice+2*NS
    _need(record['returncode']==0 and type(record['returncode']) is int and deadline<row['spawn_start_ns']+300*NS,'held_return_bound')
    for k,v in [('drain_deadline_ns',deadline),('cleanup_deadline_ns',deadline+5*NS)]:_int(record[k],'held_deadline:'+k);_need(record[k]==v,'held_deadline_value:'+k)
    action=record['cleanup_action'];_need(type(action) is dict and set(action) in ({'reason','group','monotonic_ns','call_completed'},{'reason','group','monotonic_ns','call_completed','reserved_leader_lookup_absent'}),'held_action_keys')
    _same(row['forced_actions'],[action],'held_action_row')
    _need(action['reason']==held.REASON and action['group'] is True and action['call_completed'] is True and action.get('reserved_leader_lookup_absent',True) is True,'held_action')
    at=_int(action['monotonic_ns'],'held_action_clock')
    frozen=record['pre_cleanup'];_keys(frozen,('checked_ns','parent_returncode','terminal_ns','stdout_end','stderr_end','stdout_zero_ns','stderr_zero_ns','stdout_processing_ns','stderr_processing_ns','exit_refusals'),'held_pre_cleanup')
    _need(all(v is None for k,v in frozen.items() if k not in ('checked_ns','exit_refusals')),'held_pre_cleanup_state')
    refs=frozen['exit_refusals'];_need(type(refs) is list and len(refs)==2,'held_first_refusals')
    for r in refs:_keys(r,('message','monotonic_ns'),'held_refusal_keys');_int(r['monotonic_ns'],'held_refusal_clock')
    _need([r['message'] for r in refs]==[held.DEADLINE_REFUSAL,held.TICK_REFUSAL],'held_first_refusal_messages')
    all_refs=record['refusal_messages'];_need(type(all_refs) is list and all_refs[:2]==refs and len({r['message'] for r in all_refs})==len(all_refs),'held_refusal_origin')
    for r in all_refs:
        _keys(r,('message','monotonic_ns'),'held_final_refusal_keys');_int(r['monotonic_ns'],'held_final_refusal_clock')
        _need(r['message'] in (held.DEADLINE_REFUSAL,held.TICK_REFUSAL,held.FORCED_REFUSAL,held.POLL_REFUSAL) and (r in refs or r['monotonic_ns']>=at),'held_refusal_cause')
    checked=_int(frozen['checked_ns'],'held_checked');refusal=_int(record['refusal_ns'],'held_refusal')
    _need(refusal==refs[0]['monotonic_ns'] and deadline<=refusal<=refs[1]['monotonic_ns']<=checked<=at<=deadline+held.GAP and at<=end<=deadline+5*NS and at<=g+10*NS,'held_cleanup_window')
    _pipes(record['pipes'],row,rawmap,base,forced_action=at)
    attempts=record['absence_attempts'];_need(type(attempts) is list and 1<=len(attempts)<=3,'held_absence_count')
    for n,item in enumerate(attempts):
        _keys(item,('label','scheduled_ns','state','context','bytes','sha256'),'held_absence_keys');_int(item['scheduled_ns'],'held_slot');_int(item['bytes'],'held_slot_bytes',1,identity.MAX_QUERY_BYTES)
        ctx=item['context'];_keys(ctx,CONTEXT,'held_slot_context')
        _int(ctx['outer_start_ns'],'held_slot_start');_int(ctx['outer_end_ns'],'held_slot_end')
        _need(item['label']=='held-absence-'+str(n) and item['scheduled_ns']==end+held.OFFSETS[n] and item['scheduled_ns']<=ctx['outer_start_ns']<ctx['outer_end_ns']<=min(item['scheduled_ns']+100000000,deadline+5*NS),'held_slot_window')
        _need(type(item['sha256']) is str and re.fullmatch('[0-9a-f]{64}',item['sha256']) is not None and item['state'] in ('absent','writer_zombie') and (n==len(attempts)-1 or item['state']=='writer_zombie'),'held_slot_state')
    classification='held_writer_guard_complete' if attempts[-1]['state']=='absent' else 'held_writer_guard_inconclusive_zombie'
    _need(record['classification']==classification and (classification=='held_writer_guard_complete' or len(attempts)==3),'held_classification')
    return copy.deepcopy(record)

def _refuse():
    try:raise LifecycleRefusal('I refuse my reported raw control lifecycle.') from None
    except LifecycleRefusal as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=True;raise
def verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows):
    ok=False;value=None
    try:value=_verify(control,ready_raw,run_raw,manifest_raw,inventory_raw,policy_raw,prepared_raw,control_raw,owner_raw,streams,index_rows);ok=True
    except Exception:pass
    if not ok:_refuse()
    return value
