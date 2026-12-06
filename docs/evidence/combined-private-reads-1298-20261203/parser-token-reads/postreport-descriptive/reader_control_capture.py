"""I bind reported control capture bytes; I authenticate no native owner."""
from dataclasses import dataclass,fields
from bisect import bisect_left,bisect_right
import hashlib,json,math,re
import reader_roots as roots
import reader_fixture_protocol as protocols

SOURCE='/Users/runner/work/nanolang/nanolang'
OUTPUT=SOURCE+'/.test_output/postreport-descriptive-native'
PREPARATION=OUTPUT+'/fixed-preparation'
QUERY=PREPARATION+'/helpers/query_identity'
FIXTURE=PREPARATION+'/helpers/owned_fixture'
HELD=PREPARATION+'/held-helper/owned_held_writer'
NS=1000000000
GAP=10000000
MAX_MANIFEST=32*1024**2
MAX_TOKENS=2000000
MAX_VALUES=1000000
MAX_TICKS=32768
MAX_ITERATIONS=16384
MAX_CALLBACKS=32768
MAX_STREAM_TOTAL=8*1024**2
ROOT_KEYS='kind clock processes ticks memory_prefix_limit callback_memory_bounded_by_pump descriptive_only acceptance controller_owner'.split()
PROCESS_KEYS='label pid argv cwd spawn_start_ns spawn_returned_ns terminal_ns returncode setup_error channels forced_actions callback_errors callback_brackets io_errors capture_complete exit_observation files'.split()
CHANNEL_KEYS='registered nonblocking end end_ns retention_valid retained_bytes total_bytes memory_truncated first_read_zero_ns eof_processing_complete_ns retention_limit limit_exceeded'.split()
OWNER_KEYS='cancellation_signals_deferred interrupted first_signal first_signal_monotonic_ns signal_clock_failure signal_count handler_restoration_errors initial_dispositions initial_mask finalization_complete native_ownership_controls_not_checked'.split()
EXIT_KEYS='exit_notice_required exit_refusals exit_iterations exit_wait_policy forced_cleanup exit_coverage_start_ns exit_coverage_index exit_origin_kind exit_notice_ns registration last_prior_poll_ns polls errors queue_closed wait_policy_kind'.split()
REG_KEYS='pid before_ns after_ns requested_filter requested_flags requested_fflags requested_udata outcome result_count errno queue_cloexec initial_poll'.split()
ORDERS={'live':('fixture','live-pre','sample','live-post','owned-zombie','owned-absent'),'wrong-parent':('parent-a','parent-a-pre','parent-b','parent-b-pre','wrong-parent-query','parent-a-post','parent-b-post'),'nonfatal':('nonfatal','nonfatal-pre','nonfatal-post'),'alarm':('fixture','alarm-pre','sample','alarm-mid','alarm-zombie','alarm-absent'),'forced':('fixture','forced-pre','sample','forced-mid','forced-post')}
HELD_REFUSALS=(protocols.held.DEADLINE_REFUSAL,protocols.held.TICK_REFUSAL,protocols.held.FORCED_REFUSAL,protocols.held.POLL_REFUSAL)
PENDING=('control_document_projection_binding_and_source_admission','actual_owner_caller_publication_and_outer_outcome','source_host_clock_signal_census_session_and_chunk_write_authentication','raw_identity_queries_generations_lifecycle_report_images_and_full_held_semantics','raw_product_full_reference_closure_trusted_launch_full_reader_main_native_platform_security_release')

class CaptureRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass
@dataclass(frozen=True,slots=True)
class Result:
    control:str
    manifest_sha256:str
    storage_projection_sha256:str|None
    protocol_projection_sha256:tuple
    references:tuple
    pending_reports:tuple
    source_publication_identity:tuple
    processes:tuple
    protocols:tuple
    callback_witnesses:tuple
    tick_count:int
    stream_count:int
    stream_bytes:int
    semantic_obligations:tuple
    reported_capture_relations_match:bool=True
    reported_exit_relations_match:bool=True
    control_document_projection_bound:bool=False
    actual_owner_custody_checked:bool=False
    caller_publication_outcome_checked:bool=False
    source_host_authenticated:bool=False
    clock_authenticated:bool=False
    signal_census_checked:bool=False
    native_session_checked:bool=False
    original_callback_chunk_identity_checked:bool=False
    raw_query_lifecycle_report_image_semantics_checked:bool=False
    full_held_semantics_checked:bool=False
    full_artifact_reference_closure_checked:bool=False
    trusted_launch_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(v):
    if not v:raise _Invalid('I refuse my reported control capture.')
def _sha(v):return hashlib.sha256(v).hexdigest()
def _int(v,low=0,high=2**127-1):
    _need(type(v) is int and low<=v<=high);return v
def _keys(v,keys):roots._keys(v,keys)
def _same(a,b):_need(roots._same(a,b))
def _encode(v):return (json.dumps(v,indent=2)+'\n').encode()
def _freeze(v):
    if type(v) is dict:return tuple((k,_freeze(x)) for k,x in sorted(v.items()))
    if type(v) is list:return tuple(_freeze(x) for x in v)
    return v

def _refuse():
    try:raise CaptureRefusal('I refuse my reported control capture.') from None
    except CaptureRefusal as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=True;raise

def _float(raw):
    _need(len(raw)<=40);v=float(raw);_need(math.isfinite(v));return v

def _owner_json(raw):
    _need(type(raw) is bytes and 0<len(raw)<=MAX_MANIFEST)
    quoted=False;escape=False;begin=0;stack=[];tokens=0
    for pos,c in enumerate(raw):
        if quoted:
            _need(pos-begin<=4096)
            if escape:escape=False
            elif c==92:escape=True
            elif c==34:quoted=False
        elif c==34:quoted=True;begin=pos+1
        elif c in (123,125,91,93,58,44):
            tokens+=1;_need(tokens<=MAX_TOKENS)
            if c in (123,91):stack.append(c);_need(len(stack)<=16)
            elif c in (125,93):_need(bool(stack) and stack.pop()==(123 if c==125 else 91))
    _need(not quoted and not stack)
    v=json.loads(raw.decode('utf-8'),object_pairs_hook=roots.source._pairs,parse_int=roots._integer,parse_float=_float,parse_constant=roots._nonnumber)
    _need(type(v) is dict);todo=[((),v)];count=0
    while todo:
        path,x=todo.pop();count+=1;_need(count<=MAX_VALUES)
        if type(x) is dict:
            for k,y in x.items():roots.source._text(k);todo.append((path+(k,),y))
        elif type(x) is list:todo.extend((path+(i,),y) for i,y in enumerate(x))
        elif type(x) is str:roots.source._text(x)
        elif type(x) is float:_need(len(path)==6 and path[0]=='processes' and type(path[1]) is int and path[2:4]==('exit_observation','exit_wait_policy') and type(path[4]) is int and path[5]=='selector_timeout_seconds' and math.isfinite(x))
        else:_need(x is None or type(x) in (int,bool))
    _need(_encode(v)==raw);return v

def _owner(v):
    _keys(v,OWNER_KEYS)
    for k in ('cancellation_signals_deferred','finalization_complete','native_ownership_controls_not_checked'):_need(v[k] is True)
    for k in ('interrupted','signal_clock_failure'):_need(v[k] is False)
    for k in ('first_signal','first_signal_monotonic_ns'):_need(v[k] is None)
    _int(v['signal_count'],0,0);_need(v['handler_restoration_errors']==[] and v['initial_mask']==[])
    d=v['initial_dispositions'];_need(type(d) is dict and 3<=len(d)<=128)
    for k,x in d.items():
        _need(re.fullmatch('[1-9][0-9]{0,2}',k) is not None and 1<=int(k)<=128 and x in ('SIG_DFL','SIG_IGN_restored_by_Popen','default_int_handler') and (x!='default_int_handler' or k=='2'))
    _need(d.get('1')==d.get('15')=='SIG_DFL' and d.get('2')=='default_int_handler')

def _poll(v,pid):
    _keys(v,('before_ns','after_ns','events'));a=_int(v['before_ns']);b=_int(v['after_ns']);_need(a<b and type(v['events']) is list and len(v['events'])<=2)
    for e in v['events']:
        _keys(e,('ident','filter','flags','fflags','data','udata'))
        for x in e.values():_int(x,-2**127)
        _need(e['ident']==pid and e['filter']==-5 and e['flags']>=0 and not e['flags']&0x4000 and e['fflags']>=0 and e['fflags']&0x80000000 and e['udata']==0)
    return a,b

def _action(row,control):
    actions=row['forced_actions'];special=(control=='forced' and row['label']=='sample') or (control=='held-writer' and row['label']=='held-parent')
    _need(type(actions) is list)
    if not special:_need(actions==[]);return None
    _need(len(actions)==1);v=actions[0];base={'reason','group','monotonic_ns','call_completed'}
    _need(type(v) is dict and (set(v)==base or set(v)==base|{'reserved_leader_lookup_absent'}))
    _need(v['reason']==('I exercise owned sampler timeout cleanup.' if control=='forced' else protocols.held.REASON) and v['group'] is True and v['call_completed'] is True and v.get('reserved_leader_lookup_absent',True) is True)
    at=_int(v['monotonic_ns']);_need(row['spawn_returned_ns']<=at<=row['terminal_ns'])
    for s in row['channels'].values():_need(at<=s['first_read_zero_ns'])
    return at

def _plain_exit(v,forced):
    _keys(v,EXIT_KEYS)
    _need(v['exit_notice_required'] is False and v['forced_cleanup'] is forced and v['exit_origin_kind']=='unavailable' and v['wait_policy_kind']=='controller_requested_timeout_attestation')
    for k in ('exit_refusals','exit_iterations','exit_wait_policy','polls','errors'):_need(v[k]==[])
    for k in ('exit_coverage_start_ns','exit_coverage_index','exit_notice_ns','registration','last_prior_poll_ns','queue_closed'):_need(v[k] is None)

def _notice(row,ticks,action,control):
    v=row['exit_observation'];_keys(v,EXIT_KEYS);forced=control=='held-writer';_need(v['exit_notice_required'] is True and v['forced_cleanup'] is forced and v['queue_closed'] is True and v['errors']==[] and v['exit_origin_kind']=='owned_parent_native_exit_notice' and v['wait_policy_kind']=='controller_requested_timeout_attestation')
    reg=v['registration'];_keys(reg,REG_KEYS)
    for k in ('pid','before_ns','after_ns','result_count','errno','requested_flags','requested_fflags','requested_udata'):_int(reg[k])
    _int(reg['requested_filter'],-5,-5)
    _need(reg['pid']==row['pid'] and reg['outcome']=='registered' and reg['queue_cloexec'] is True and reg['result_count']==reg['errno']==reg['requested_udata']==0 and reg['requested_flags']==21 and reg['requested_fflags']==0x80000000 and row['spawn_returned_ns']<=reg['before_ns']<reg['after_ns'])
    polls=v['polls'];iters=v['exit_iterations'];policies=v['exit_wait_policy'];_need(type(iters) is list and 1<=len(iters)<=MAX_ITERATIONS and type(polls) is list and 2<=len(polls)<=MAX_ITERATIONS+1 and type(policies) is list and len(policies)==len(iters))
    _same(polls[0],reg['initial_poll']);_need(polls[0]['events']==[]);prior=reg['after_ns'];found=[]
    for p in polls:
        a,b=_poll(p,row['pid']);_need(prior<=a<b<=row['terminal_ns'])
        if p['events']:found.extend((b,prior) for e in p['events'])
        prior=b
    _int(v['exit_notice_ns']);_int(v['last_prior_poll_ns']);_need(found==[(v['exit_notice_ns'],v['last_prior_poll_ns'])])
    pair_to_index={pair:i for i,pair in enumerate(ticks) if pair[0]<pair[1]}
    first=iters[0];_keys(first,('start_ns','end_ns','poll'));_need(first['poll'] is not None);_poll(first['poll'],row['pid'])
    pair=(_int(first['start_ns']),_int(first['end_ns']));_need(pair in pair_to_index);lo=pair_to_index[pair];hi=lo+len(iters);_need(hi<=len(ticks))
    _need(row['spawn_returned_ns']<=ticks[lo][0] and (lo==0 or ticks[lo-1][1]<=row['spawn_start_ns']) and ticks[hi-1][0]<=row['terminal_ns']<=ticks[hi-1][1] and (hi==len(ticks) or row['terminal_ns']<=ticks[hi][0]))
    j=1;prefix=0
    for i,(entry,policy) in enumerate(zip(iters,policies)):
        _keys(entry,('start_ns','end_ns','poll'));a=_int(entry['start_ns']);b=_int(entry['end_ns']);_need((a,b)==ticks[lo+i])
        _keys(policy,('selector_timeout_seconds','notice_poll_timeout_seconds'));x=policy['selector_timeout_seconds'];_need(type(x) in (int,float) and 0<=x<=.002 and math.copysign(1,x)>0);_int(policy['notice_poll_timeout_seconds'],0,0)
        p=entry['poll'];before_action=not forced or b<=action
        if forced:_need(b<=action or a>=action)
        if before_action:
            _need(p is not None and j<len(polls));_same(p,polls[j]);pa,pb=_poll(p,row['pid']);_need(a<=pa<pb<=b);j+=1;prefix+=1
        else:_need(p is None)
    _need(j==len(polls) and reg['initial_poll']['after_ns']<=ticks[lo][0])
    refs=v['exit_refusals'];_need(type(refs) is list)
    if forced:
        _need(2<=len(refs)<=4 and [r['message'] for r in refs[:2]]==list(HELD_REFUSALS[:2]) and len({r['message'] for r in refs})==len(refs))
        previous=0
        for i,r in enumerate(refs):
            _keys(r,('message','monotonic_ns'));at=_int(r['monotonic_ns']);_need(r['message'] in HELD_REFUSALS and previous<=at and (i<2 or at>=action));previous=at
        deadline=v['exit_notice_ns']+2*NS
        _need(deadline<row['spawn_start_ns']+300*NS and deadline<=refs[0]['monotonic_ns']<=refs[1]['monotonic_ns']<=action<=deadline+GAP and row['terminal_ns']<=v['exit_notice_ns']+7*NS)
    else:
        _need(refs==[] and prefix==len(iters) and row['terminal_ns']<=row['spawn_start_ns']+300*NS)
        for s in row['channels'].values():_need(s['eof_processing_complete_ns']<=min(row['spawn_start_ns']+300*NS,v['exit_notice_ns']+2*NS))
    armed=control not in ('wrong-parent','nonfatal')
    if armed:_int(v['exit_coverage_start_ns']);_int(v['exit_coverage_index'],0,len(iters)-1)
    else:_need(v['exit_coverage_start_ns'] is None and v['exit_coverage_index'] is None)
    return lo,hi,prefix

def _ordered_bounds(ranges):
    early=[];previous=-1
    for a,b in ranges:previous=max(a,previous+1);_need(previous<=b);early.append(previous)
    late=[0]*len(ranges);following=max((b for a,b in ranges),default=-1)+1
    for i in range(len(ranges)-1,-1,-1):a,b=ranges[i];following=min(b,following-1);_need(following>=a);late[i]=following
    return early,late

def _ordered_witness(ranges,anchor=None):
    early,late=_ordered_bounds(ranges)
    if anchor is not None:
        i,tick=anchor;_need(0<=i<len(ranges) and ranges[i][0]<=tick<=ranges[i][1] and (i==0 or early[i-1]<tick) and (i+1==len(ranges) or tick<late[i+1]))
    witness=[];previous=-1
    for i,(left,right) in enumerate(ranges):
        chosen=anchor[1] if anchor is not None and i==anchor[0] else max(left,previous+1)
        _need(left<=chosen<=right and chosen>previous);witness.append(chosen);previous=chosen
    return tuple(witness)


def _callbacks(row,ticks,window,child,first_helper,control,prefix):
    lo,hi=window;cb=row['callback_brackets'];_need(type(cb) is list and 2<=len(cb)<=MAX_CALLBACKS and len(cb)<=hi-lo)
    starts=[x[0] for x in ticks[lo:hi]]
    # I drain callbacks before the native notice poll in each source tick.
    ends=[entry['poll']['before_ns'] if entry['poll'] is not None else ticks[lo+i][1] for i,entry in enumerate(row['exit_observation']['exit_iterations'])]
    ranges=[];prior=row['spawn_returned_ns'];data=[]
    for i,v in enumerate(cb):
        _keys(v,('channel','eof','before_ns','after_ns'));a=_int(v['before_ns']);b=_int(v['after_ns']);_need(v['channel']=='stdout' and type(v['eof']) is bool and prior<=a<=b<=row['terminal_ns'] and v['eof'] is (i==len(cb)-1));prior=b
        left=bisect_left(ends,b);right=bisect_right(starts,a)-1;_need(left<=right);ranges.append((left,right))
        if v['eof']:_need(row['channels']['stdout']['end_ns']<=a<=child.eof_observation_ns<=b<=row['channels']['stdout']['eof_processing_complete_ns'])
        else:_need(b<=row['channels']['stdout']['first_read_zero_ns']);data.append((a,b))
    _need(len(data)<=child.stdout_bytes)
    early,late=_ordered_bounds(ranges)
    for _,a,b in child.writes:
        for left,right in ticks:_need(b<=left or right<=a)
    events=child.events;commands=[w[0] for w in child.writes];phases=[];g=None
    for i,event in enumerate(events):
        v=dict(event[0]);name=v['event']
        if name in ('owned-ready','held-ready'):phase=0
        elif name in ('owned-finished',):phase=len(commands)
        elif name=='owned-exit-note':phase=commands.index('z' if child.kind=='alarm' else 'x')+1
        elif name=='held-started':phase=1;g=i
        elif name=='held-parent-exit':phase=2
        else:phase=commands.index(v['command'])+1;g=i if v['command']=='g' else g
        phases.append(phase)
    _need(g is not None)
    ee=[];p=-1
    for i,event in enumerate(events):
        p=max(0,p+(1 if i and phases[i]>phases[i-1] else 0));stamp=event[1]
        while p<len(data) and not data[p][0]<=stamp<=data[p][1]:p+=1
        _need(p<len(data));ee.append(p)
    el=[0]*len(events);p=len(data)-1
    for i in range(len(events)-1,-1,-1):
        p=min(p,p-(1 if i+1<len(events) and phases[i+1]>phases[i] else 0));stamp=events[i][1]
        while p>=0 and not data[p][0]<=stamp<=data[p][1]:p-=1
        _need(p>=0);el[i]=p
    armed=first_helper is not None;g_tick=None;k=None;ex=row['exit_observation']
    if armed:
        arm=ex['exit_coverage_start_ns'];_need(child.writes[0][0]=='g' and child.writes[0][2]<=arm<=first_helper['spawn_start_ns'])
        candidates=[i for i in range(lo,lo+prefix) if ticks[i][0]<ticks[i][1] and ticks[i][1]<=arm and i+1<len(ticks) and ticks[i+1][0]>=first_helper['spawn_start_ns']];_need(len(candidates)==1);g_tick=candidates[0]-lo
        if child.kind=='held':_need(events[g][1]<=arm)
        for i,(a,b) in enumerate(data):
            left,right=ranges[i]
            if not (a<=events[g][1]<=b and left<=g_tick<=right):continue
            if i and early[i-1]>=g_tick:continue
            if i+1<len(ranges) and late[i+1]<=g_tick:continue
            if g and ee[g-1]+(phases[g]>phases[g-1])>i:continue
            if g+1<len(events) and i+(phases[g+1]>phases[g])>el[g+1]:continue
            k=i;break
        _need(k is not None)
        at_arm=ex['exit_iterations'][:g_tick+1];index=next((i for i,v in enumerate(at_arm) if v['end_ns']>=arm),len(at_arm))
        if index==len(at_arm) or at_arm[index]['start_ns']>arm:index=max(0,index-1)
        _need(ex['exit_coverage_index']==index)
        selected=ex['exit_iterations'][index:prefix];_need(bool(selected));prev_end=None;prev_poll=None
        for v in selected:
            p=v['poll'];_need(p is not None and v['end_ns']-v['start_ns']<=GAP)
            if prev_end is not None:_need(v['start_ns']-prev_end<=GAP and p['after_ns']-prev_poll<=GAP)
            prev_end=v['end_ns'];prev_poll=p['after_ns']
        _need(selected[0]['start_ns']<=arm and selected[-1]['end_ns']>=(ex['exit_refusals'][0]['monotonic_ns'] if control=='held-writer' else row['terminal_ns']))
    tick_assignment=tuple(i+lo for i in _ordered_witness(ranges,(k,g_tick) if armed else None))
    event_assignment=[];previous=0
    for i,event in enumerate(events):
        p=k if armed and i==g else max(0,previous+(1 if i and phases[i]>phases[i-1] else 0))
        while p<len(data) and not data[p][0]<=event[1]<=data[p][1]:p+=1
        _need(p<len(data));event_assignment.append(p);previous=p
    return (row['label'],tuple(tick_assignment),tuple(event_assignment),None if g_tick is None else g_tick+lo)

def _verify(control,manifest_raw,storage_raw,streams,protocol_records,index_entries,controller_pid):
    _need(type(control) is str and control in (*ORDERS,'held-writer'));_int(controller_pid,1,2**31-1)
    index=roots._index(index_entries);v=_owner_json(manifest_raw);_keys(v,ROOT_KEYS);_need(v['kind']=='owned_process_capture_only' and v['clock']=='CLOCK_MONOTONIC');_int(v['memory_prefix_limit'],4*1024**2,4*1024**2)
    _need(v['callback_memory_bounded_by_pump'] is False and v['descriptive_only'] is True and v['acceptance'] is False);_owner(v['controller_owner'])
    rows=v['processes'];_need(type(rows) is list and 1<=len(rows)<=7);order=ORDERS[control] if control!='held-writer' else ('held-parent','held-pre','held-detached',*('held-absence-'+str(i) for i in range(len(rows)-3)))
    _need((control!='held-writer' or 4<=len(rows)<=6) and all(type(r) is dict for r in rows) and tuple(r.get('label') for r in rows)==order)
    fixture_labels=('parent-a','parent-b') if control=='wrong-parent' else ('nonfatal',) if control=='nonfatal' else ('held-parent',) if control=='held-writer' else ('fixture',)
    _need(type(streams) is tuple and len(streams)==2*len(rows) and type(protocol_records) is tuple and len(protocol_records)==len(fixture_labels) and all(type(p) is tuple and len(p)==2 and type(p[0]) is str and type(p[1]) is bytes and 0<len(p[1])<=protocols.MAX_PROTOCOL for p in protocol_records))
    _need(tuple(p[0] for p in protocol_records)==fixture_labels)
    rawmap={};total=0;paths=[]
    for entry in streams:
        _need(type(entry) is tuple and len(entry)==2);path,raw=entry;roots._path(path);_need(type(raw) is bytes and path not in rawmap);total+=len(raw);_need(total<=MAX_STREAM_TOTAL);rawmap[path]=raw;paths.append(path)
    _need(paths==sorted(paths));refs=[];base='controls/'+control+'/';absolute=OUTPUT+'/'+base
    def bind(role,path,raw):
        _need(index.get(path)==(len(raw),_sha(raw)));refs.append(roots.Reference(role,path,len(raw),_sha(raw)))
    bind('manifest',base+'manifest.json',manifest_raw);bylabel={};before=0;actions={};expectedpaths=set()
    for r in rows:
        label=r['label'];fixture=label in fixture_labels;sample=label=='sample';query=not fixture and not sample
        _keys(r,PROCESS_KEYS+(['query_packet'] if query else []));_int(r['pid'],1,2**31-1);_need(r['pid']!=controller_pid and r['cwd']==SOURCE and type(r['argv']) is list and all(type(a) is str for a in r['argv']))
        for key in ('spawn_start_ns','spawn_returned_ns','terminal_ns'):_int(r[key])
        _int(r['returncode'],-255,255);_need(before<=r['spawn_start_ns']<=r['spawn_returned_ns']<=r['terminal_ns']);before=r['spawn_returned_ns']
        _need(r['setup_error'] is None and r['io_errors']==[] and r['callback_errors']==[])
        special=(control=='forced' and sample) or (control=='held-writer' and fixture);_need(r['capture_complete'] is (not special))
        _keys(r['channels'],('stdout','stderr'));_keys(r['files'],('stdout','stderr'))
        for channel in ('stdout','stderr'):
            path=base+'capture/'+label+'.'+channel;expectedpaths.add(path);_need(path in rawmap);raw=rawmap[path];cap=8192 if sample or control=='held-writer' and fixture else 1024**2 if fixture else 24576
            _need(len(raw)<=cap and (channel!='stdout' or sample or len(raw)>0) and (channel!='stderr' or sample or raw==b''))
            s=r['channels'][channel];f=r['files'][channel];_keys(s,CHANNEL_KEYS);_keys(f,('path','bytes','sha256'))
            for key in ('retained_bytes','total_bytes'):_int(s[key],0,cap)
            _int(f['bytes'],0,cap);roots._hex(f['sha256'])
            _need(s['registered'] is False and s['nonblocking'] is True and s['end']=='eof' and s['retention_valid'] is True and s['memory_truncated'] is False and s['limit_exceeded'] is False)
            if sample or control=='held-writer' and fixture:_int(s['retention_limit'],8192,8192)
            else:_need(s['retention_limit'] is None)
            for key in ('first_read_zero_ns','end_ns','eof_processing_complete_ns'):_int(s[key])
            _need(r['spawn_returned_ns']<=s['first_read_zero_ns']<=s['end_ns']<=s['eof_processing_complete_ns']<=r['terminal_ns'] and f['path']==absolute+'capture/'+label+'.'+channel and s['retained_bytes']==s['total_bytes']==f['bytes']==len(raw) and f['sha256']==_sha(raw));bind(label+':'+channel,path,raw)
        if query:
            _keys(r['query_packet'],('bytes','sha256'));_int(r['query_packet']['bytes'],1,24576);roots._hex(r['query_packet']['sha256']);_same(r['query_packet'],{k:r['files']['stdout'][k] for k in ('bytes','sha256')})
        if not fixture:_need(r['callback_brackets']==[])
        actions[label]=_action(r,control);bylabel[label]=r
    _need(set(rawmap)==expectedpaths)
    for i,a in enumerate(rows):
        for b in rows[i+1:]:_need(a['pid']!=b['pid'] or a['terminal_ns']<=b['spawn_start_ns'])
    children={};projections=[]
    for label,raw in protocol_records:
        _need(type(label) is str and type(raw) is bytes and 0<len(raw)<=protocols.MAX_PROTOCOL);r=bylabel[label];s=r['channels']['stdout'];boundary={k:r[k] for k in ('spawn_start_ns','spawn_returned_ns','terminal_ns','returncode')};boundary.update(parent_pid=r['pid'],controller_pid=controller_pid,**{k:s[k] for k in ('first_read_zero_ns','end_ns','eof_processing_complete_ns')})
        child=protocols.verify(control,label,rawmap[base+'capture/'+label+'.stdout'],raw,_encode(boundary));_need(type(child) is protocols.Result)
        for f in fields(protocols.Result):
            if f.type is bool:_need(getattr(child,f.name) is (f.name=='reported_protocol_bytes_match'))
        children[label]=child;projections.append((label,_sha(raw)))
    pairs=[(c.parent_pid,c.child_pid) for c in children.values()]
    if control=='wrong-parent':_need(len({pid for pair in pairs for pid in pair})==4)
    if control in ('forced','held-writer'):
        helpers=[r['pid'] for r in rows if r['label'] not in fixture_labels and r['label']!='sample'];_need(len(set(helpers))==len(helpers))
    lifecycle_helpers={'live':('live-pre','owned-zombie','owned-absent'),'alarm':('alarm-pre','alarm-mid','alarm-zombie','alarm-absent')}
    if control in lifecycle_helpers:_need(len({bylabel[label]['pid'] for label in lifecycle_helpers[control]})==len(lifecycle_helpers[control]))
    for r in rows:
        label=r['label'];fixture=label in children;sample=label=='sample';child=children['parent-b' if control=='wrong-parent' and label.startswith('parent-b') else fixture_labels[0]]
        if fixture:expected=[HELD] if control=='held-writer' else [FIXTURE,child.kind];codes=(0,)
        elif sample:
            expected=['/usr/bin/sample',str(child.child_pid),'1','10','-file',absolute+'sample.txt'];codes=tuple(range(256)) if control=='alarm' else (-9,) if control=='forced' else (0,);_need(r['pid']!=child.child_pid)
            out=rawmap[base+'capture/sample.stdout'];err=rawmap[base+'capture/sample.stderr']
            if control=='live':_need(out==b'' and err==protocols.held.status.expected_stderr(expected))
            elif control=='forced':
                wanted=protocols.held.status.expected_stderr(expected);first=wanted.splitlines(keepends=True)[0];_need(out==b'' and len(err)>=len(first) and wanted.startswith(err))
        else:
            target=children['parent-b'].child_pid if label=='wrong-parent-query' else child.child_pid;expected=[QUERY,str(child.parent_pid),str(target)];_need(r['pid'] not in (child.parent_pid,target))
            codes=(2,) if label in ('owned-absent','alarm-absent') or label.startswith('held-absence-') else (0,2) if label in ('owned-zombie','alarm-zombie','held-detached') else (0,)
        _same(r['argv'],expected);_need(r['returncode'] in codes)
    ticks=v['ticks'];_need(type(ticks) is list and 2<=len(ticks)<=MAX_TICKS and len(ticks)%2==0)
    for x in ticks:_int(x)
    _need(all(a<=b for a,b in zip(ticks,ticks[1:])) and rows[0]['spawn_returned_ns']<=ticks[0] and ticks[-1]>=max(r['terminal_ns'] for r in rows));ticks=list(zip(ticks[::2],ticks[1::2]));witnesses=[]
    tick_starts=[a for a,b in ticks]
    for r in rows:
        observed=bisect_right(tick_starts,r['terminal_ns'])-1;_need(observed>=0 and ticks[observed][0]<=r['terminal_ns']<=ticks[observed][1])
    first_helpers={'live':'live-pre','alarm':'alarm-pre','forced':'forced-pre','held-writer':'held-pre'}
    for r in rows:
        if r['label'] in children:
            lo,hi,prefix=_notice(r,ticks,actions[r['label']],control);witnesses.append(_callbacks(r,ticks,(lo,hi),children[r['label']],bylabel[first_helpers[control]] if control in first_helpers else None,control,prefix))
        else:_plain_exit(r['exit_observation'],control=='forced' and r['label']=='sample')
    pending=[];report=base+'sample.txt';allowed={base+'manifest.json'}|expectedpaths
    if control in ('live','alarm','forced'):
        if report in index:_int(index[report][0],1 if control=='live' else 0,64*1024**2);allowed.add(report);pending.append((report,*index[report]))
        else:_need(control!='live');pending.append((report,None,None))
    _need({p for p in index if p.startswith(base)}==allowed)
    obligations=PENDING;identity=();storage_sha=None
    if control in ('forced','held-writer'):_need(storage_raw is None);obligations+=('publication_outcome_unproved_missing_forced_held_projection_1346',)
    else:
        _need(type(storage_raw) is bytes and 0<len(storage_raw)<=4096);storage=roots._json(storage_raw);_keys(storage,('path','published','error','temporary_path','temporary_removed','nlink','bytes','sha256','device','inode'))
        _need(storage['path']==absolute+'manifest.json' and storage['published'] is True and storage['temporary_removed'] is True and storage['error'] is None);_int(storage['nlink'],1,1);_int(storage['bytes'],1,MAX_MANIFEST);roots._hex(storage['sha256']);_need(storage['bytes']==len(manifest_raw) and storage['sha256']==_sha(manifest_raw))
        _need(type(storage['temporary_path']) is str and storage['temporary_path'].startswith(absolute) and re.fullmatch(r'\.owned-capture-[A-Za-z0-9_-]{1,128}',storage['temporary_path'][len(absolute):]) is not None);identity=(_int(storage['device']),_int(storage['inode'],1));storage_sha=_sha(storage_raw)
    return Result(control,_sha(manifest_raw),storage_sha,tuple(projections),tuple(refs),tuple(pending),identity,tuple(_freeze(r) for r in rows),tuple(children.items()),tuple(witnesses),len(ticks)*2,len(streams),total,obligations)

def verify(control,manifest_raw,storage_raw,streams,protocol_records,index_entries,controller_pid):
    ok=False;value=None
    try:value=_verify(control,manifest_raw,storage_raw,streams,protocol_records,index_entries,controller_pid);ok=True
    except Exception:pass
    if not ok:_refuse()
    return value
