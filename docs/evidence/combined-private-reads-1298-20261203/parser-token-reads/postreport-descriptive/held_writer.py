"""I bind my deliberate held-writer refusal, never a qualifying product capture."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import stat

BASE=Path(__file__).resolve().parent
BINDING_SHA='35b81c9abe4de8b1b94e823389dee7e3e801f78c4f2b60ad0b66f392e0c12456'
DEADLINE_REFUSAL='I refuse expired pending pipe processing'
TICK_REFUSAL="I retain a failed capture tick: ExitCaptureRefusal('I refuse my watched capture: held-parent')"
FORCED_REFUSAL='I refuse forced capture cleanup as a qualifying observation.'
POLL_REFUSAL='I lack an eligible native poll for my drain iteration.'
REASON='I exercise owned held-writer cleanup.'
OFFSETS=(0,100_000_000,500_000_000)
LIMIT=8192
NS=1_000_000_000
GAP=10_000_000
FIELDS=set('kind clock parent_pid writer_pid parent_generation writer_generation g_ack_ns exit_notice_ns drain_deadline_ns refusal_ns cleanup_deadline_ns cleanup_action reap_observation_ns returncode pre_cleanup pipes refusal_messages classification absence_attempts'.split())


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


detached=load('held_detached_queries','detached_identity.py')
identity=detached.identity
require,integer,exact=identity.require,identity.integer,identity.object_keys
status=load('held_status_binding','sample_status.py')
sha=status.sha


def verified_bytes(name):
    """I read my admitted bundle; an unbound standalone caller must refuse."""
    try:
        reader=globals().get('_bundle_data')
        body=reader.verified_bytes(name)
        require(type(body) is bytes,'a missing or invalid verified bundle-data reader')
        return body
    except Exception:
        require(False,'a missing or invalid verified bundle-data reader')


def verify_binding(base=BASE):
    def raw(name):
        require(type(base) is type(BASE) and base==BASE,'a foreign verified held contract base')
        return verified_bytes(name)
    value=raw('held-writer-contract-binding.json');require(sha(value)==BINDING_SHA,'I refuse changed held binding bytes')
    binding=json.loads(value,object_pairs_hook=status.unique)
    for name,digest in binding['files'].items():require(sha(raw(name))==digest,'I refuse changed held contract input')
    for key in ('approved_review','approved_invocation'):
        require(sha(raw(binding[key]))==binding[key+'_sha256'],'I refuse changed held design review custody')
    review=json.loads(raw(binding['approved_review']),object_pairs_hook=status.unique)['structured_output']
    invocation=json.loads(raw(binding['approved_invocation']),object_pairs_hook=status.unique)
    require(review['verdict']=='approve' and not any(f['severity']=='blocking' for f in review['findings']),'I refuse unapproved held design')
    require(invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['sources_unchanged'] is True and
        invocation['source_before_sha256']==invocation['source_after_sha256'],'I refuse failed or changed held design review')
    matches=[digest for name,digest in invocation['source_before_sha256'].items() if name.endswith('/held-writer-contract.md')]
    require(matches==[binding['files']['held-writer-contract.md']],'I refuse held contract outside its approving review')
    tick_review=json.loads(raw(binding['tick_review']),object_pairs_hook=status.unique)['structured_output']
    tick_inv=json.loads(raw(binding['tick_invocation']),object_pairs_hook=status.unique)
    require(tick_review['verdict']=='approve' and not any(f['severity']=='blocking' for f in tick_review['findings']) and
        tick_inv['exit_code']==0 and tick_inv['timed_out'] is False and tick_inv['sources_unchanged'] is True and
        tick_inv['source_before_sha256']==tick_inv['source_after_sha256'],'I refuse an unapproved held tick clarification')
    tick_matches=[digest for name,digest in tick_inv['source_before_sha256'].items() if name.endswith('/held-writer-tick-clarification.md')]
    require(tick_matches==[binding['files']['held-writer-tick-clarification.md']],'I refuse a held tick clarification outside its review')
    return dict(binding_sha256=BINDING_SHA,implementation_approved=False,native_execution_approved=False)


class HeldStream:
    def __init__(self,parent,controller,spawn_ns):
        self.parent,self.controller,self.spawn=parent,controller,spawn_ns
        self.raw=bytearray();self.pending=bytearray();self.rows=[];self.writes=[];self.failed=False;self.eof=False
        self.ready=self.started=self.exiting=None;self.result=None

    def written(self,command,before,after,count):
        require(not self.failed and not self.eof and self.ready is not None,'I refuse an unavailable held protocol')
        require(command==('g' if not self.writes else 'x') and len(self.writes)<2 and
            (not self.writes or self.started is not None),'I refuse an invalid held command sequence')
        integer(before,'held write start');integer(after,'held write end')
        require(type(count) is int and count==1 and self.rows[-1]['received_ns']<=before<=after,'I refuse a short or reversed held write')
        self.writes.append(dict(command=command,before_ns=before,after_ns=after))

    def feed(self,chunk,received):
        try:self._feed(chunk,received)
        except BaseException:self.failed=True;raise

    def _feed(self,chunk,received):
        require(not self.failed and not self.eof and type(chunk) is bytes,'I refuse invalid held protocol input')
        integer(received,'held received');require(received>=self.spawn and (not self.rows or received>=self.rows[-1]['received_ns']),
            'I refuse reversed held delivery')
        self.raw.extend(chunk);self.pending.extend(chunk);require(len(self.raw)<=LIMIT,'I refuse oversized held protocol')
        while b'\n' in self.pending:
            end=self.pending.index(b'\n');line=bytes(self.pending[:end]);del self.pending[:end+1]
            require(0<len(line)<=2048 and all(32<=c<127 for c in line),'I refuse invalid held line bytes')
            row=json.loads(line.decode('ascii'),object_pairs_hook=status.unique)
            index=len(self.rows);require(index<3,'I refuse an extra held row')
            if index==0:
                exact(row,'event clock at_ns parent controller writer pgid writer_pgid','held ready')
                for key in ('at_ns','parent','controller','writer','pgid','writer_pgid'):integer(row[key],'held ready '+key,1)
                require(row['event']=='held-ready' and row['clock']=='CLOCK_MONOTONIC' and
                    row['parent']==row['pgid']==row['writer_pgid']==self.parent and row['controller']==self.controller and
                    len({row['parent'],row['controller'],row['writer']})==3 and self.spawn<=row['at_ns']<=received,
                    'I refuse foreign held readiness')
                self.ready=copy.deepcopy(row)
            else:
                exact(row,'event clock before_ns after_ns','held command receipt')
                before=integer(row['before_ns'],'held native before');after=integer(row['after_ns'],'held native after')
                require(len(self.writes)==index and row['event']==('held-started' if index==1 else 'held-parent-exit') and
                    row['clock']=='CLOCK_MONOTONIC' and self.writes[index-1]['before_ns']<=before<after<=received and
                    self.writes[index-1]['after_ns']<=received,'I refuse unmatched or reversed held receipt')
                if index==1:self.started=copy.deepcopy(row)
                else:
                    require(self.started['after_ns']<=before,'I refuse reversed held native command order')
                    self.exiting=copy.deepcopy(row)
            self.rows.append(dict(row=copy.deepcopy(row),received_ns=received))
        require(len(self.pending)<=2048,'I refuse an oversized held partial line')

    def finish(self,received):
        require(not self.failed and not self.eof and not self.pending and len(self.rows)==3 and
            [w['command'] for w in self.writes]==['g','x'],'I refuse incomplete held protocol EOF')
        require(received>=self.rows[-1]['received_ns'],'I refuse reversed held EOF')
        self.eof=True;self.result=dict(stdout_bytes=len(self.raw),stdout_sha256=sha(bytes(self.raw)),
            rows=copy.deepcopy(self.rows),writes=copy.deepcopy(self.writes),eof_received_ns=received)
        return self.result


def record_from_row(row,*,generations,g_ack_ns,pre_cleanup,absence_attempts):
    require(row['label']=='held-parent' and all(row[k] is True for k in ('owned_session','cleanup_decided','forced_cleanup','exit_notice_required')),
        'I refuse missing held cleanup ownership')
    require(row['setup_error'] is None and row['io_errors']==[] and row['callback_errors']==[] and
        type(row['returncode']) is int and row['returncode']==0,'I refuse failed held parent capture/reap')
    notice=integer(row['exit_notice'].notice_ns,'held exit notice');deadline=notice+2*NS;end=integer(row['terminal_ns'],'held reap')
    require(deadline<row['spawn_start_ns']+300*NS,'I refuse a held drain outside my original command bound')
    exact(pre_cleanup,'checked_ns parent_returncode terminal_ns stdout_end stderr_end stdout_zero_ns stderr_zero_ns stdout_processing_ns stderr_processing_ns exit_refusals','held cleanup freeze')
    refs=pre_cleanup['exit_refusals']
    require(type(refs) is list,'I refuse a non-list held refusal history')
    for item in refs:exact(item,'message monotonic_ns','held initial refusal')
    require(type(refs) is list and len(refs)==2 and
        all(set(item)=={'message','monotonic_ns'} for item in refs) and
        [item['message'] for item in refs]==[DEADLINE_REFUSAL,TICK_REFUSAL],'I refuse a different first held refusal')
    refusal=integer(refs[0]['monotonic_ns'],'held refusal stamp')
    retained_tick=integer(refs[1]['monotonic_ns'],'held retained tick stamp')
    checked=integer(pre_cleanup['checked_ns'],'held cleanup freeze stamp')
    require(all(value is None for key,value in pre_cleanup.items() if key not in ('checked_ns','exit_refusals')),
        'I refuse early held EOF or reap')
    actions=row['forced_actions'];require(type(actions) is list and len(actions)==1,'I refuse multiple or missing held cleanup actions')
    action=actions[0];require(set(action) in ({'reason','group','monotonic_ns','call_completed'},
        {'reason','group','monotonic_ns','call_completed','reserved_leader_lookup_absent'}),'I refuse an unknown held cleanup action')
    at=integer(action['monotonic_ns'],'held cleanup action')
    require(action['reason']==REASON and action['group'] is True and action['call_completed'] is True and
        action.get('reserved_leader_lookup_absent',True) is True,'I refuse failed held group cleanup')
    g=integer(g_ack_ns,'held g acknowledgment')
    require(deadline<=refusal<=retained_tick<=checked<=at<=deadline+GAP and at<=end<=deadline+5*NS and at<=g+10*NS,
        'I refuse mistimed held cleanup')
    final_refs=row['exit_refusals'];require(final_refs[:2]==refs and len({item['message'] for item in final_refs})==len(final_refs),'I refuse rewritten held refusal origin')
    for item in final_refs:
        exact(item,'message monotonic_ns','held refusal');integer(item['monotonic_ns'],'held refusal time')
        require(item['message'] in (DEADLINE_REFUSAL,TICK_REFUSAL,FORCED_REFUSAL,POLL_REFUSAL) and
            (item in refs or item['monotonic_ns']>=at),'I refuse another held refusal cause')
    require(set(row['channels'])==set(row['buffers'])=={'stdout','stderr'},'I refuse changed held channel schema')
    pipes={}
    for name,state in row['channels'].items():
        require(state['end']=='eof' and state['retention_valid'] is True and state['limit_exceeded'] is False and
            type(state['retention_limit']) is int and state['retention_limit']==LIMIT,'I refuse incomplete held cleanup EOF')
        zero=integer(state['first_read_zero_ns'],'held zero read');done=integer(state['eof_processing_complete_ns'],'held EOF processing')
        total=integer(state['total_bytes'],'held total bytes');retained=integer(state['retained_bytes'],'held retained bytes');raw=bytes(row['buffers'][name])
        require(at<=zero<=done<=end and total==retained==len(raw)<=LIMIT and (name!='stderr' or raw==b''),'I refuse changed held pipe data')
        pipes[name]=dict(eof=True,first_read_zero_ns=zero,eof_processing_complete_ns=done,total_bytes=total,retained_bytes=retained,raw_hex=raw.hex(),sha256=sha(raw))
    require(1<=len(absence_attempts)<=3,'I refuse an invalid held absence count')
    for index,item in enumerate(absence_attempts):
        exact(item,'label scheduled_ns state context bytes sha256','held absence slot');context=item['context']
        require(item['label']=='held-absence-'+str(index) and item['scheduled_ns']==end+OFFSETS[index] and
            item['scheduled_ns']<=context['outer_start_ns']<context['outer_end_ns']<=min(item['scheduled_ns']+100_000_000,deadline+5*NS),
            'I refuse an out-of-slot held absence query')
        integer(item['bytes'],'held query bytes',1);require(type(item['sha256']) is str and re_hash(item['sha256']),'I refuse invalid held query digest')
        require(item['state'] in ('absent','writer_zombie') and (index==len(absence_attempts)-1 or item['state']=='writer_zombie'),
            'I refuse an extra or unknown held absence state')
    classification='held_writer_guard_complete' if absence_attempts[-1]['state']=='absent' else 'held_writer_guard_inconclusive_zombie'
    require(classification=='held_writer_guard_complete' or len(absence_attempts)==3,'I refuse a premature held zombie inconclusive result')
    result=dict(kind='held_writer_guard_v1',clock='CLOCK_MONOTONIC',parent_pid=row['pid'],writer_pid=generations['child'][0],
        parent_generation=generations['parent'],writer_generation=generations['child'],g_ack_ns=g,exit_notice_ns=notice,
        drain_deadline_ns=deadline,refusal_ns=refusal,cleanup_deadline_ns=deadline+5*NS,cleanup_action=copy.deepcopy(action),
        reap_observation_ns=end,returncode=0,pre_cleanup=copy.deepcopy(pre_cleanup),pipes=pipes,refusal_messages=copy.deepcopy(final_refs),
        classification=classification,absence_attempts=copy.deepcopy(absence_attempts))
    require(set(result)==FIELDS,'I refuse a changed held guard schema');return result


def re_hash(value):return len(value)==64 and all(char in '0123456789abcdef' for char in value)


def bind_lifecycle(record,*,pre_packet,pre_context,detached_packet,detached_context,absence_packets,protocol,group,iterations):
    live=identity.validate_query(pre_packet,**pre_context);generations=live['generations']
    require(tuple(record['parent_generation'])==generations['parent'] and tuple(record['writer_generation'])==generations['child'] and
        record['parent_pid']==pre_context['parent_pid'] and record['writer_pid']==pre_context['child_pid'],
        'I refuse changed held pre-query generations')
    decoded=detached.decode_detached(detached_packet,detached_context,generations)
    ready,started,exiting=protocol['rows'];gw,xw=protocol['writes'];g_received=started['received_ns'];x_received=exiting['received_ns']
    require(ready['row']['writer']==record['writer_pid'] and ready['row']['parent']==record['parent_pid'] and
        record['g_ack_ns']==started['row']['after_ns'] and g_received<=pre_context['outer_start_ns']<pre_context['outer_end_ns']<=g_received+100_000_000,
        'I refuse an out-of-window held pre-query')
    require(pre_context['outer_end_ns']<=xw['before_ns']<=xw['after_ns']<=g_received+200_000_000 and
        x_received<=g_received+300_000_000 and exiting['row']['after_ns']<=record['exit_notice_ns']<=x_received+NS,
        'I refuse late held exit/notice scheduling')
    require(detached_context['outer_start_ns']>=max(record['exit_notice_ns'],x_received) and
        detached_context['outer_end_ns']<=record['exit_notice_ns']+100_000_000,
        'I refuse an out-of-window detached query')
    for name in ('controller_pid','parent_pid','child_pid','executable'):
        require(detached_context[name]==pre_context[name],'I refuse changed detached query ownership')
    exact(group,'before_ns after_ns pid pgid','held writer group');before=integer(group['before_ns'],'writer group start');after=integer(group['after_ns'],'writer group end')
    require(detached_context['outer_end_ns']<=before<after<=record['drain_deadline_ns'] and
        group['pid']==record['writer_pid'] and group['pgid']==record['parent_pid'],'I refuse changed held writer group/timing')
    require(len(absence_packets)==len(record['absence_attempts']),'I refuse missing held absence packets')
    helpers=[pre_context['helper_pid'],detached_context['helper_pid']]
    for raw,item in zip(absence_packets,record['absence_attempts']):
        context=item['context']
        for key in ('controller_pid','parent_pid','child_pid','executable'):
            require(context[key]==pre_context[key],'I refuse changed held absence ownership')
        require(sha(raw)==item['sha256'] and len(raw)==item['bytes'],'I refuse changed held absence bytes')
        state=detached.decode_after_cleanup(identity.parse_query(raw),context,generations)['state']
        require(state==item['state'],'I refuse a relabeled held absence slot');helpers.append(context['helper_pid'])
    require(len(set(helpers))==len(helpers),'I refuse reused held query helper PIDs')
    # I qualify only the immutable pre-cleanup slice, never cleanup's missing polls.
    require(type(iterations) is list and iterations,'I refuse missing held pre-cleanup coverage')
    prior=None;prior_poll=None
    for item in iterations:
        begin=integer(item['start_ns'],'held iteration start');end=integer(item['end_ns'],'held iteration end');poll=item['poll']
        require(poll is not None and begin<=poll['before_ns']<poll['after_ns']<=end and end-begin<=GAP,
            'I refuse a failed or long held capture iteration')
        if prior is not None:require(begin-prior<=GAP and poll['after_ns']-prior_poll<=GAP,'I refuse a held coverage gap')
        prior=end;prior_poll=poll['after_ns']
    require(iterations[0]['start_ns']<=pre_context['outer_start_ns'] and iterations[-1]['end_ns']>=record['refusal_ns'],
        'I refuse incomplete held coverage horizon')
    return dict(held_refusal_and_lifecycle_bound=True,detached=decoded,classification=record['classification'],native_control_run_not_checked=True)


def bind_finalized(record,pump,manifest,*,owner_io,protocol,query_packets,argv):
    owner_io.check_owner_manifest(pump,manifest,require_published=True)
    require(pump._owner_closed is True and pump._pending_signal is None,'I refuse open/interrupted held ownership')
    rows=manifest['processes'];expected={'held-parent','held-pre','held-detached',*[a['label'] for a in record['absence_attempts']]}
    require(len(rows)==len(expected) and {r['label'] for r in rows}==expected,'I refuse a different held process set')
    parent=next(r for r in rows if r['label']=='held-parent');cached=pump.children['held-parent']
    for key,value in (('pid',record['parent_pid']),('argv',argv),('returncode',0),('terminal_ns',record['reap_observation_ns'])):
        require(type(parent[key]) is type(value) and parent[key]==value,'I refuse changed held final '+key)
    require(parent['capture_complete'] is False and parent['forced_actions']==[record['cleanup_action']] and
        parent['setup_error'] is None and parent['io_errors']==[] and parent['callback_errors']==[],'I refuse a wrong held forced classification')
    require(parent['exit_observation']==pump.exit_evidence(cached) and parent['exit_observation']['forced_cleanup'] is True and
        parent['exit_observation']['exit_notice_ns']==record['exit_notice_ns'] and
        parent['exit_observation']['exit_origin_kind']=='owned_parent_native_exit_notice' and parent['exit_observation']['queue_closed'] is True,
        'I refuse rewritten held exit origin/custody')
    evidence=parent['exit_observation'];registration=evidence['registration']
    initial=registration['initial_poll']
    require(registration['outcome']=='registered' and registration['queue_cloexec'] is True and
        registration['pid']==record['parent_pid'] and registration['result_count']==0 and
        registration['requested_filter']==-5 and registration['requested_flags']==21 and
        registration['requested_fflags']==0x80000000 and registration['requested_udata']==0 and
        initial['events']==[] and evidence['errors']==[],
        'I refuse unqualified held exit registration')
    before=integer(registration['before_ns'],'held registration before');after=integer(registration['after_ns'],'held registration after')
    require(before<=after<=initial['before_ns']<initial['after_ns']<=record['g_ack_ns'],
        'I refuse late or reversed held exit registration')
    events=[event for poll in evidence['polls'] for event in poll['events']]
    require(len(events)==1 and events[0]['ident']==record['parent_pid'] and events[0]['filter']==-5 and
        events[0]['flags']>=0 and not events[0]['flags'] & 0x4000 and events[0]['fflags'] & 0x80000000 and events[0]['udata']==0,
        'I refuse ambiguous held native exit delivery')
    require(cached['exit_refusals']==record['refusal_messages'],'I refuse changed held refusal history')
    require(record['pipes']['stdout']['sha256']==protocol['stdout_sha256'] and record['pipes']['stdout']['total_bytes']==protocol['stdout_bytes'],
        'I refuse changed held protocol bytes')
    for process in rows:
        if process['label']!='held-parent':
            allowed=(0,) if process['label']=='held-pre' else ((0,2) if process['label']=='held-detached' else (2,))
            require(type(process['returncode']) is int and process['returncode'] in allowed and process['capture_complete'] is True and
                process['forced_actions']==[] and process['setup_error'] is None and process['io_errors']==[] and process['callback_errors']==[] and
                process['exit_observation']['exit_refusals']==[],
                'I refuse a dirty held query capture')
        for channel,file in process['files'].items():
            path=pump.directory/(process['label']+'.'+channel);state=process['channels'][channel]
            require(file['path']==str(path) and type(file['bytes']) is int and file['bytes']==state['total_bytes']==state['retained_bytes'] and
                state['end']=='eof' and state['retention_valid'] is True,'I refuse inconsistent held retained streams')
            with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC),'rb') as stream:
                before=os.fstat(stream.fileno());limit=LIMIT if process['label']=='held-parent' else identity.MAX_QUERY_BYTES
                require(stat.S_ISREG(before.st_mode) and before.st_nlink==1 and before.st_size==file['bytes']<=limit,'I refuse invalid held stream files')
                raw=stream.read(limit+1);after=os.fstat(stream.fileno())
                require(all(getattr(before,k)==getattr(after,k) for k in ('st_dev','st_ino','st_mode','st_nlink','st_size','st_mtime_ns','st_ctime_ns')) and
                    len(raw)==file['bytes'] and sha(raw)==file['sha256'],'I refuse changed held retained bytes')
            if process['label']=='held-parent':
                pipe=record['pipes'][channel]
                require(file['sha256']==pipe['sha256'] and file['bytes']==pipe['retained_bytes'] and
                    state['first_read_zero_ns']==pipe['first_read_zero_ns'] and state['eof_processing_complete_ns']==pipe['eof_processing_complete_ns'],
                    'I refuse changed held final pipe custody')
            elif channel=='stdout':require(raw==query_packets[process['label']],'I refuse changed held query packet')
            else:require(raw==b'','I refuse held query stderr')
    return dict(final_owner_and_origin_checked=True,retained_protocol_and_queries_checked=True,full_artifact_readback_not_checked=True)
