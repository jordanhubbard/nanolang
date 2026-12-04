"""I exercise fixture protocol data; I start no process or native control."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

base = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fixture_protocol_controls", base/'fixture_protocol.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
results = []


def equal(a, b):
    if a != b: raise RuntimeError(repr(a)+' != '+repr(b))


def check(name, fn, error=None):
    try: fn()
    except p.Refusal as exc:
        if error is None or error not in str(exc): raise
    else:
        if error is not None: raise RuntimeError(name+': missing refusal')
    results.append(dict(name=name, passed=True))


def event(row, received):
    return dict(op='feed', row=row, received=received)


def write(command, t):
    return dict(op='write', command=command, before_ns=t, after_ns=t+2,
                write_result=1)


def ack(command, t, *, status=0):
    return dict(event='owned-command', command=command, valid=True, reaped=command=='r',
                wait_status=status, clock='CLOCK_MONOTONIC', before_ns=t, after_ns=t+2)


def note(t):
    return dict(event='owned-exit-note', clock='CLOCK_MONOTONIC', before_ns=t, after_ns=t+2,
                last_no_event_ns=t-1, event_pid=300, event_filter=-5, child=300,
                count=1, flags=0x8010, fflags=0x80000000, valid=True)


def transcript(kind='live'):
    rows = [event(dict(event='owned-ready', parent=200, controller=100, child=300,
                       kind=kind, nonfatal_fixture=kind=='nonfatal'), 110),
            write('g',120), event(ack('g',123),130)]
    if kind != 'live':
        rows += [write('z',140),event(ack('z',143),150)]
    if kind == 'alarm':
        rows += [event(note(100000165),100000170),write('e',100000180),event(ack('e',100000183),100000190)]
        t = 100000200
    else:
        t = 160 if kind == 'nonfatal' else 140
        if kind == 'nonfatal':
            rows += [write('a',t),event(ack('a',t+3),t+10)]
            t += 20
        rows += [write('h',t),event(ack('h',t+3),t+10)]
        t += 20
        x = ack('x',t+3); x['after_ns']=t+8
        rows += [write('x',t),event(note(t+5),t+10),event(x,t+10)]
        t += 20
    rows += [write('r',t),event(ack('r',t+3,status=14 if kind=='alarm' else 0),t+10),
             write('q',t+20),event(dict(event='owned-finished',valid=True,forced_cleanup=False,
                 reaped=True,wait_status=14 if kind=='alarm' else 0),t+30)]
    return rows


def fresh(kind='live'):
    return p.FixtureStream(parent_pid=200,controller_pid=100,kind=kind,spawn_start_ns=100)


def run(rows=None, *, kind='live', bytewise=False, finish=True):
    stream = fresh(kind)
    for row in transcript(kind) if rows is None else rows:
        if row['op']=='write':
            stream.command_written(**{k:v for k,v in row.items() if k!='op'})
        else:
            raw = row.get('raw') or json.dumps(row['row'],separators=(',',':')).encode()+b'\n'
            for chunk in [bytes([v]) for v in raw] if bytewise else [raw]:
                stream.feed(chunk,received_ns=row['received'])
    if not finish:return stream,None
    result=stream.finish(received_ns=stream.last_delivery+100)
    equal(result['stdout_sha256'],hashlib.sha256(stream.raw).hexdigest())
    equal(result['stdout_bytes'],len(stream.raw))
    equal((result['native_run_not_checked'],result['descriptive_raw_report_valid']),(True,False))
    return stream,result


def mutate(event_name,key,value, *, command=None,kind='live'):
    rows=transcript(kind)
    row=next(item['row'] for item in rows if item['op']=='feed' and
             item['row']['event']==event_name and (command is None or item['row'].get('command')==command))
    row[key]=value
    return rows


def main():
    for kind in ('live','alarm','nonfatal'):
        check(kind+' complete ordered protocol',lambda:run(kind=kind))
        check(kind+' every byte fragmented',lambda:run(kind=kind,bytewise=True))
    stream,result=run()
    check('x exit note is nested inside command bracket',lambda:equal(
        next(r['row']['before_ns'] for r in result['events'] if r['row'].get('command')=='x') <
        stream.note['before_ns'] < stream.note['after_ns'] <
        next(r['row']['after_ns'] for r in result['events'] if r['row'].get('command')=='x'),True))
    check('returned transcript cannot mutate decoder state',lambda:(
        result['events'][0]['row'].__setitem__('parent',999),equal(stream.ready['parent'],200)))
    for key,value in (('parent',201),('controller',101),('child',200),('child',True)):
        check('foreign ready '+key+repr(value),lambda k=key,v=value:run(mutate('owned-ready',k,v)),
              'invalid fixture ready child' if value is True else 'readiness ownership')
    check('changed ready kind',lambda:run(mutate('owned-ready','kind','alarm')),'signal disposition')
    check('integer nonfatal flag',lambda:run(mutate('owned-ready','nonfatal_fixture',0)),'signal disposition')
    rows=transcript();rows.insert(1,copy.deepcopy(rows[0]))
    check('duplicate ready',lambda:run(rows),'duplicate or late')
    rows=transcript();rows.pop(1)
    check('unsolicited command acknowledgment',lambda:run(rows),'unsolicited')
    rows=transcript();rows[2]['row']['command']='h'
    check('foreign acknowledgment command',lambda:run(rows),'foreign fixture acknowledgment')
    for key,value,message in [('valid',1,'foreign fixture acknowledgment'),('reaped',True,'premature'),
                              ('wait_status',True,'invalid fixture command wait status'),
                              ('wait_status',14,'premature'),('after_ns',2000,'future')]:
        check('bad g acknowledgment '+key,lambda k=key,v=value:run(mutate('owned-command',k,v,command='g')),message)
    rows=transcript();rows[2]['row']['before_ns']=119
    check('ack before actual owner write',lambda:run(rows),'preceding its owner write')
    rows=transcript();rows[2]['received']=121
    check('receive before write return',lambda:run(rows),'reversed fixture receive clock')
    rows=transcript();rows[1]['write_result']=2
    check('repeated owner write',lambda:run(rows),'short or invalid unbuffered fixture write')
    rows=transcript();rows.insert(2,write('h',124))
    check('two outstanding commands',lambda:run(rows),'outstanding acknowledgment')
    rows=transcript();rows[1]['command']='z';rows[1]['write_result']=1
    check('timer before handshake',lambda:run(rows),'outside my owned fixture state')
    rows=transcript();rows[3]=write('a',140)
    check('nonfatal command in live fixture',lambda:run(rows),'outside my owned fixture state')
    rows=transcript('nonfatal');index=next(i for i,r in enumerate(rows) if r.get('command')=='h')
    rows[index]=write('a',180)
    check('duplicate nonfatal acknowledgment request',lambda:run(rows,kind='nonfatal'),'outside my owned fixture state')
    for key,value,message in [('event_pid',301,'invalid fixture exit note'),('child',301,'invalid fixture exit note'),
                              ('event_filter',-4,'invalid fixture exit note'),('flags',0x4000,'invalid fixture exit note'),
                              ('fflags',0,'invalid fixture exit note'),('count',True,'invalid fixture note count'),
                              ('last_no_event_ns',0,'invalid fixture exit note')]:
        check('bad exit note '+key,lambda k=key,v=value:run(mutate('owned-exit-note',k,v)),message)
    rows=transcript();i=next(i for i,r in enumerate(rows) if r.get('row',{}).get('event')=='owned-exit-note')
    rows.insert(i+1,copy.deepcopy(rows[i]))
    check('duplicate exit note',lambda:run(rows),'duplicate fixture exit note')
    rows=transcript();rows.pop(i)
    check('exit acknowledgment without native note',lambda:run(rows),'without its nested native note')
    check('nested note outside command interval',lambda:run(mutate('owned-command','before_ns',166,command='x')),'does not contain')
    rows=transcript();rows.pop(i-1)
    check('unexplained exit in live fixture',lambda:run(rows),'unexplained fixture exit note')
    check('bad reap status',lambda:run(mutate('owned-command','wait_status',14,command='r')),'unsuccessful fixture reap')
    check('alarm requires SIGALRM wait status',lambda:run(mutate('owned-command','wait_status',0,command='r',kind='alarm'),kind='alarm'),'unsuccessful fixture reap')
    for key,value in [('valid',False),('forced_cleanup',True),('reaped',1),('wait_status',9)]:
        check('unclean finish '+key,lambda k=key,v=value:run(mutate('owned-finished',k,v)),'unclean owned fixture finish')
    rows=transcript();rows.pop(-2)
    check('finish without owner quit',lambda:run(rows),'before explicit reap and quit')
    rows=transcript();rows.insert(-2,write('h',200))
    check('live command after reap',lambda:run(rows),'outside my owned fixture state')
    # e waits for an independently explained death; it never causes one.
    for kind in ('live','nonfatal','alarm'):
        rows=transcript('live' if kind=='alarm' else kind)
        rows[0]['row'].update(kind=kind,nonfatal_fixture=kind=='nonfatal')
        for item in rows:
            if item.get('command')=='x':item['command']='e'
            if item.get('row',{}).get('command')=='x':item['row']['command']='e'
        check('e cannot explain death in '+kind+' without armed default alarm',
              lambda rows=rows,kind=kind:run(rows,kind=kind),'unexplained fixture exit note')
    def pending_alarm_e(native_start):
        rows=transcript('alarm')[:5]
        e=ack('e',native_start);e['after_ns']=100000172
        rows += [write('e',100000160),event(note(100000165),100000175),event(e,100000175)]
        rows += transcript('alarm')[-4:]
        return rows
    check('armed alarm note nested inside e is accepted',lambda:run(pending_alarm_e(100000163),kind='alarm'))
    check('armed alarm note after owner e write but before native e is accepted',lambda:run(pending_alarm_e(100000168),kind='alarm'))
    check('partially overlapping alarm e bracket refuses',lambda:run(pending_alarm_e(100000166),kind='alarm'),'does not contain its nested exit note')
    rows=transcript('alarm');n=next(item for item in rows if item.get('row',{}).get('event')=='owned-exit-note')
    n['row']=note(165);n['received']=170
    check('default alarm cannot exit before its conservative100ms bound',lambda:run(rows,kind='alarm'),'impossibly early default alarm exit')
    for command in ('g','h','z','a','r'):
        kind='nonfatal' if command=='a' else 'live' if command=='h' else 'alarm'
        rows=transcript(kind)
        index=next(i for i,item in enumerate(rows) if item.get('command')==command)
        prefix=rows[:index+1]
        after=max([item.get('received',item.get('after_ns',0)) for item in prefix])+100000010
        prefix.append(event(note(after),after+10))
        message='early or duplicate fixture exit note' if command in ('g','r') else 'unexplained fixture exit note'
        check('exit note under outstanding '+command+' refuses',lambda rows=prefix,kind=kind:run(rows,kind=kind),message)
    rows=transcript();index=next(i for i,item in enumerate(rows) if item.get('row',{}).get('event')=='owned-exit-note')
    raw=b''.join(json.dumps(item['row'],separators=(',',':')).encode()+b'\n' for item in rows[index:index+2])
    rows[index:index+2]=[dict(op='feed',raw=raw,received=rows[index+1]['received'])]
    check('coalesced exit note and command acknowledgment preserve nesting',lambda:run(rows))
    stream,result=run(rows)
    offset=0
    for item in result['events']:
        equal(item['stdout_offset'],offset)
        line=stream.raw[offset:offset+item['stdout_bytes']]
        equal(item['line_sha256'],hashlib.sha256(line).hexdigest());offset+=len(line)
    check('per-line offsets and hashes cover exactly all raw stdout',lambda:equal(offset,len(stream.raw)))
    check('partial protocol flags keep exit stderr and termination unchecked',lambda:equal(
        (result['fixture_returncode_checked'],result['stderr_checked'],result['both_capture_EOF_and_termination_checked']),
        (False,False,False)))
    rows=transcript();rows[0]['raw']=json.dumps(rows[0]['row']).encode().replace(b'owned-ready',br'owned-\u0072eady')+b'\n'
    check('JSON whitespace and escape spelling deliberately accepted with raw custody',lambda:run(rows))
    s,_=run(transcript()[:-1],finish=False)
    check('complete rows without finished refuse at EOF',lambda:s.finish(received_ns=1000),'incomplete fixture stdout at EOF')
    s,_=run(finish=False)
    check('bytes after finished refuse even without LF',lambda:s.feed(b'{',received_ns=1000),'data after fixture finish')
    rows=transcript();rows[-1]['raw']=json.dumps(rows[-1]['row']).encode()+b'\n{'
    check('trailing partial line coalesced after finish refuses',lambda:run(rows),'data after fixture finish')
    s,_=run(finish=False)
    check('write after quit refuses',lambda:s.command_written('h',before_ns=1000,after_ns=1001,write_result=1),'write after quit or finish')
    for before,after,message in [(140,139,'stale or reversed fixture write'),(129,140,'stale or reversed fixture write')]:
        s,_=run(transcript()[:3],finish=False)
        check('bad owner write bracket '+str(before)+':'+str(after),lambda:s.command_written('h',before_ns=before,after_ns=after,write_result=1),message)
        check('bad write failure stays sticky '+str(before),lambda:s.feed(b'',received_ns=200),'failed fixture stream')
    s,_=run(transcript()[:3],finish=False);s.feed(b'{',received_ns=140)
    check('partial delivered stdout prevents a new owner write',lambda:s.command_written('h',before_ns=150,after_ns=151,write_result=1),'incomplete stdout line')
    s=fresh()
    check('feed before independent spawn refuses',lambda:s.feed(b'',received_ns=99),'reversed fixture receive clock')
    s=fresh();saved_loads=p.json.loads
    def interrupted(*a,**k):raise KeyboardInterrupt('simulated parser interruption')
    p.json.loads=interrupted
    try:
        try:s.feed(b'{}\n',received_ns=110)
        except KeyboardInterrupt:pass
        else:raise RuntimeError('missing simulated interruption')
    finally:p.json.loads=saved_loads
    check('BaseException refusal stays sticky',lambda:s.feed(b'',received_ns=120),'failed fixture stream')
    raw_cases=[(b'\n','empty or oversized'),(b'{}\n','non-object'),(b'noise\n','malformed'),
               (b'{"event":"owned-ready","event":"owned-ready"}\n','malformed'),
               (b'{"event":"owned-ready","x":NaN}\n','malformed'),
               (b'{"event":"owned-ready","x":{}}\n','nonscalar'),
               (b'{"event":"owned-ready"}\r\n','control characters'),
               (b'\xff\n','malformed'),(b'x'*4097,'oversized')]
    for index,(raw,message) in enumerate(raw_cases):
        check('raw refusal '+str(index),lambda r=raw:fresh().feed(r,received_ns=110),message)
    s=fresh();s.feed(b'{',received_ns=110)
    check('unterminated stdout EOF refuses',lambda:s.finish(received_ns=120),'incomplete fixture stdout')
    check('failure stays sticky',lambda:s.feed(b'{}\n',received_ns=130),'failed fixture stream')
    s,_=run()
    check('data after EOF refuses',lambda:s.feed(b'{}\n',received_ns=1001),'data after EOF')
    s,_=run()
    check('duplicate EOF refuses',lambda:s.finish(received_ns=1001),'duplicate EOF')
    s=fresh();s.feed(b'',received_ns=110)
    check('reversed receive refuses',lambda:s.feed(b'',received_ns=109),'reversed fixture receive clock')
    s=fresh();s.feed(b'',received_ns=110)
    check('total stdout bound refuses',lambda:s.feed(b'x'*(p.MAX_BYTES+1),received_ns=120),'oversized fixture stdout')
    # A heartbeat after a genuine handshake isolates the row-limit branch.
    s=fresh()
    for item in transcript()[:3]:
        if item['op']=='write':s.command_written(**{k:v for k,v in item.items() if k!='op'})
        else:s.feed(json.dumps(item['row']).encode()+b'\n',received_ns=item['received'])
    s.command_written('h',before_ns=140,after_ns=142,write_result=1);s.rows=[None]*p.MAX_ROWS
    check('event row bound refuses',lambda:s.feed(json.dumps(ack('h',143)).encode()+b'\n',received_ns=150),'too many fixture events')
    print(json.dumps(dict(kind='owned_fixture_protocol_data_controls',passed=len(results),
                          native_execution=False,controls=results),indent=2))


if __name__=='__main__':main()
