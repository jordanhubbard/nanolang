"""I reconstruct reported fixture bytes; I authenticate no owner or native run."""
from dataclasses import dataclass
import hashlib
import fixture_protocol as ordinary
import held_writer as held
import reader_roots as roots

MAX_PROTOCOL=2*1024**2
MAX_BOUNDARY=4096
MAX_EVENTS=32
MAX_WRITES=8
BOUNDARY=('parent_pid','controller_pid','spawn_start_ns','spawn_returned_ns','terminal_ns','returncode','first_read_zero_ns','end_ns','eof_processing_complete_ns')
FLAGS={'fixture_returncode_checked':True,'stderr_checked':True,'both_capture_EOF_and_termination_checked':True,'native_run_not_checked':True,'descriptive_raw_report_valid':False,'stdout_custody_checked':True,'owner_manifest_checked':True,'full_artifact_readback_not_checked':True}
ORDINARY_KEYS=('kind','stdout_eof_ns','events','writes','stdout_bytes','stdout_sha256',*FLAGS)
HELD_KEYS=('stdout_bytes','stdout_sha256','rows','writes','eof_received_ns')
ROUTES={('live','fixture'):('live',('g','h','x','r','q')),('wrong-parent','parent-a'):('live',('g','x','r','q')),('wrong-parent','parent-b'):('live',('g','x','r','q')),('nonfatal','nonfatal'):('nonfatal',('g','z','a','h','x','r','q')),('alarm','fixture'):('alarm',('g','z','r','q')),('forced','fixture'):('live',('g','h','x','r','q')),('held-writer','held-parent'):('held',('g','x'))}
PENDING=('raw_owner_manifest_boundary_label_PID_and_stderr_bindings','wrong_parent_cross_label_controller_PID_generation_disjointness','source_host_clock_callback_chunk_and_write_syscall_authentication','raw_identity_query_lifecycle_image_report_and_held_refusal_semantics','complete_control_product_reference_closure','trusted_outer_launch_full_reader_main_native_platform_security_release')

class ProtocolRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Result:
    control:str
    fixture_label:str
    kind:str
    parent_pid:int
    controller_pid:int
    child_pid:int
    stdout_bytes:int
    stdout_sha256:str
    protocol_sha256:str
    boundary_sha256:str
    events:tuple
    writes:tuple
    eof_observation_ns:int
    semantic_obligations:tuple
    reported_protocol_bytes_match:bool=True
    owner_manifest_bound:bool=False
    source_host_authenticated:bool=False
    clock_authenticated:bool=False
    callback_chunk_identity_checked:bool=False
    write_syscall_identity_checked:bool=False
    cross_label_ownership_checked:bool=False
    raw_control_semantics_checked:bool=False
    full_artifact_reference_closure_checked:bool=False
    trusted_launch_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(ok):
    if not ok:raise _Invalid('I refuse my reported fixture protocol.')
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _refuse():
    try:raise ProtocolRefusal('I refuse my reported fixture protocol.') from None
    except ProtocolRefusal as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=True
        raise

def _int(value,low=0,high=2**127-1):_need(type(value) is int and low<=value<=high)
def _json(raw,limit):
    _need(type(raw) is bytes and 0<len(raw)<=limit)
    return roots._json(raw)
def _scalars(row):
    _need(type(row) is dict and all(type(k) is str and type(v) in (str,int,bool) for k,v in row.items()))
def _event(row,received,offset,raw):return (tuple(sorted(row.items())),received,offset,len(raw),_sha(raw))

def _verify(control,fixture_label,stdout_raw,protocol_raw,boundary_raw):
    _need(type(control) is str and type(fixture_label) is str and (control,fixture_label) in ROUTES)
    kind,commands=ROUTES[control,fixture_label]
    _need(type(stdout_raw) is bytes and 0<len(stdout_raw)<=(held.LIMIT if kind=='held' else ordinary.MAX_BYTES))
    value=_json(protocol_raw,MAX_PROTOCOL);boundary=_json(boundary_raw,MAX_BOUNDARY);roots._keys(boundary,BOUNDARY)
    for key,v in boundary.items():_int(v,1 if key in ('parent_pid','controller_pid') else 0,2**31-1 if key in ('parent_pid','controller_pid') else 2**127-1)
    b=boundary;_need(b['parent_pid']!=b['controller_pid'] and b['returncode']==0)
    _need(b['spawn_start_ns']<=b['spawn_returned_ns']<=b['first_read_zero_ns']<=b['end_ns']<=b['eof_processing_complete_ns']<=b['terminal_ns'])
    roots._keys(value,HELD_KEYS if kind=='held' else ORDINARY_KEYS)
    _int(value['stdout_bytes']);roots._hex(value['stdout_sha256'])
    _need(value['stdout_bytes']==len(stdout_raw) and value['stdout_sha256']==_sha(stdout_raw))
    entries=value['rows' if kind=='held' else 'events'];writes=value['writes'];stamp=value['eof_received_ns' if kind=='held' else 'stdout_eof_ns']
    _need(type(entries) is list and 1<=len(entries)<=MAX_EVENTS and type(writes) is list and len(writes)<=MAX_WRITES)
    _int(stamp)
    _need(b['end_ns']<=stamp<=b['eof_processing_complete_ns'])
    for w in writes:
        roots._keys(w,('command','before_ns','after_ns'));_need(type(w['command']) is str);_int(w['before_ns']);_int(w['after_ns'])
        _need(b['spawn_returned_ns']<=w['before_ns']<=w['after_ns']<=b['first_read_zero_ns'])
    _need(tuple(w['command'] for w in writes)==commands)
    events=[];cursor=0;position=0
    def insert(command):
        nonlocal position
        _need(position<len(writes));w=writes[position];_need(w['command']==command);position+=1
        if kind=='held':decoder.written(command,w['before_ns'],w['after_ns'],1)
        else:decoder.command_written(command,before_ns=w['before_ns'],after_ns=w['after_ns'],write_result=1)
    if kind=='held':
        _need(len(entries)==3)
        lines=stdout_raw.splitlines(keepends=True);_need(len(lines)==3)
        decoder=held.HeldStream(b['parent_pid'],b['controller_pid'],b['spawn_start_ns'])
    else:decoder=ordinary.FixtureStream(parent_pid=b['parent_pid'],controller_pid=b['controller_pid'],kind=kind,spawn_start_ns=b['spawn_start_ns'])
    for number,entry in enumerate(entries):
        roots._keys(entry,('row','received_ns') if kind=='held' else ('row','received_ns','stdout_offset','stdout_bytes','line_sha256'))
        row=entry['row'];_scalars(row);_int(entry['received_ns']);received=entry['received_ns']
        _need(b['spawn_returned_ns']<=received<=b['first_read_zero_ns'])
        if kind=='held':
            chunk=lines[number];_need(0<len(chunk)<=2049)
            if number:insert('g' if number==1 else 'x')
            decoder.feed(chunk,received)
        else:
            _int(entry['stdout_offset']);_int(entry['stdout_bytes'],1,ordinary.MAX_LINE+1);roots._hex(entry['line_sha256'])
            _need(entry['stdout_offset']==cursor);end=cursor+entry['stdout_bytes'];_need(end<=len(stdout_raw));chunk=stdout_raw[cursor:end]
            _need(entry['line_sha256']==_sha(chunk))
            event=row.get('event');_need(type(event) is str)
            if event=='owned-exit-note' and kind!='alarm':insert('x')
            elif event=='owned-command' and decoder.outstanding is None:insert(row.get('command'))
            elif event=='owned-finished':insert('q')
            decoder.feed(chunk,received_ns=received)
        _need(chunk.endswith(b'\n') and chunk.count(b'\n')==1)
        events.append(_event(row,received,cursor,chunk));cursor+=len(chunk)
    _need(cursor==len(stdout_raw) and position==len(writes))
    if kind=='held':
        reconstructed=decoder.finish(stamp);child=decoder.ready['writer']
    else:
        reconstructed=decoder.finish(received_ns=stamp);reconstructed.update(FLAGS);child=decoder.ready['child']
    _need(roots._same(reconstructed,value))
    _int(child,1,2**31-1)
    return Result(control,fixture_label,kind,b['parent_pid'],b['controller_pid'],child,len(stdout_raw),_sha(stdout_raw),_sha(protocol_raw),_sha(boundary_raw),tuple(events),tuple((w['command'],w['before_ns'],w['after_ns']) for w in writes),stamp,PENDING)

def verify(control,fixture_label,stdout_raw,protocol_raw,boundary_raw):
    value=None;ok=False
    try:value=_verify(control,fixture_label,stdout_raw,protocol_raw,boundary_raw);ok=True
    except Exception:pass
    if not ok:_refuse()
    return value
