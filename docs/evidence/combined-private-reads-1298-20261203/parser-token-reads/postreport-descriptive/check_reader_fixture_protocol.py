"""I qualify pure fixture replay once; I run no native or artifact code."""
from pathlib import Path
import ast,copy,dataclasses,hashlib,importlib.machinery,importlib.util,io,json,os,signal,subprocess,sys,threading,time,types
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
B=Path(__file__).resolve().parent;checks=[];variants=[]
FLAGS={'fixture_returncode_checked':True,'stderr_checked':True,'both_capture_EOF_and_termination_checked':True,'native_run_not_checked':True,'descriptive_raw_report_valid':False,'stdout_custody_checked':True,'owner_manifest_checked':True,'full_artifact_readback_not_checked':True}
ROUTES=[('live','fixture','live','ghxrq'),('wrong-parent','parent-a','live','gxrq'),('wrong-parent','parent-b','live','gxrq'),('nonfatal','nonfatal','nonfatal','gzahxrq'),('alarm','fixture','alarm','gzrq'),('forced','fixture','live','ghxrq'),('held-writer','held-parent','held','gx')]

def need(label,value):
    if not value:raise AssertionError(label)
    checks.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,separators=(',',':'),sort_keys=True)+'\n').encode()
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path,loader=importlib.machinery.SourceFileLoader(name,str(path)));module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module

def refusal(label,action,target=None,primary=None):
    target=m if target is None else target
    try:action()
    except BaseException as error:
        if primary is None:need(label,type(error) is target.ProtocolRefusal and str(error)=='I refuse my reported fixture protocol.' and error.__cause__ is None and error.__context__ is None and error.__suppress_context__ is True)
        else:need(label,error is primary)
    else:raise AssertionError('I expected refusal: '+label)


def model(control,label,kind,commands,*,spaced=False,equal=False):
    operations=[]
    def event(row,received):operations.append(('feed',row,received))
    def write(command,t):operations.append(('write',command,t,t if equal else t+2))
    def ack(command,t,received=None,end=None):
        event(dict(event='owned-command',command=command,valid=True,reaped=command=='r',wait_status=14 if command=='r' and kind=='alarm' else 0,clock='CLOCK_MONOTONIC',before_ns=t,after_ns=t+2 if end is None else end),t+7 if received is None else received)
    def note(t,received):event(dict(event='owned-exit-note',clock='CLOCK_MONOTONIC',before_ns=t,after_ns=t+2,last_no_event_ns=t-1,event_pid=300,event_filter=-5,child=300,count=1,flags=0x8010,fflags=0x80000000,valid=True),received)
    if kind=='held':
        event(dict(event='held-ready',clock='CLOCK_MONOTONIC',at_ns=108,parent=200,controller=100,writer=300,pgid=200,writer_pgid=200),110)
        for index,command in enumerate(commands):
            t=110 if equal and index==0 else 120+index*20;write(command,t)
            event(dict(event='held-started' if index==0 else 'held-parent-exit',clock='CLOCK_MONOTONIC',before_ns=t+3,after_ns=t+5),t+10)
        decoder=held.HeldStream(200,100,100)
    else:
        event(dict(event='owned-ready',parent=200,controller=100,child=300,kind=kind,nonfatal_fixture=kind=='nonfatal'),110)
        t=110 if equal else 120
        for command in commands:
            write(command,t)
            if command=='q':event(dict(event='owned-finished',valid=True,forced_cleanup=False,reaped=True,wait_status=14 if kind=='alarm' else 0),t+10)
            elif command=='x':note(t+5,t+10);ack('x',t+3,t+10,end=t+8)
            else:
                ack(command,t+3,t+10)
                if kind=='alarm' and command=='z':note(t+100000020,t+100000030);t+=100000040
            t+=20
        decoder=ordinary.FixtureStream(parent_pid=200,controller_pid=100,kind=kind,spawn_start_ns=100)
    raw=b'';event_rows=[];writes=[]
    for op in operations:
        if op[0]=='write':
            w=dict(command=op[1],before_ns=op[2],after_ns=op[3]);writes.append(w)
            if kind=='held':decoder.written(op[1],op[2],op[3],1)
            else:decoder.command_written(op[1],before_ns=op[2],after_ns=op[3],write_result=1)
        else:
            chunk=(json.dumps(op[1],sort_keys=True,separators=None if spaced else (',',':'))+'\n').encode();event_rows.append((copy.deepcopy(op[1]),op[2],len(raw),chunk));raw+=chunk
            if kind=='held':decoder.feed(chunk,op[2])
            else:decoder.feed(chunk,received_ns=op[2])
    last=event_rows[-1][1];stamp=last+95
    record=decoder.finish(stamp) if kind=='held' else decoder.finish(received_ns=stamp)
    if kind!='held':record.update(FLAGS)
    boundary=dict(parent_pid=200,controller_pid=100,spawn_start_ns=100,spawn_returned_ns=105,first_read_zero_ns=last+90,end_ns=last+92,eof_processing_complete_ns=last+100,terminal_ns=last+110,returncode=0)
    return dict(control=control,label=label,kind=kind,commands=commands,raw=raw,record=record,boundary=boundary,expected_events=tuple((tuple(sorted(row.items())),stamp,offset,len(chunk),sha(chunk)) for row,stamp,offset,chunk in event_rows),expected_writes=tuple((w['command'],w['before_ns'],w['after_ns']) for w in writes))

def call(f,target=None):return (m if target is None else target).verify(f['control'],f['label'],f['raw'],encode(f['record']),encode(f['boundary']))
def valid(label,f,target=None):
    target=m if target is None else target;result=call(f,target)
    need(label+' exact type',type(result) is target.Result)
    need(label+' derived inventory',result.stdout_bytes==len(f['raw']) and result.stdout_sha256==sha(f['raw']) and result.protocol_sha256==sha(encode(f['record'])) and result.boundary_sha256==sha(encode(f['boundary'])))
    need(label+' exact immutable rows',result.events==f['expected_events'] and result.writes==f['expected_writes'] and type(result.events) is tuple and all(type(r) is tuple and type(r[0]) is tuple for r in result.events))
    need(label+' identities',result.control==f['control'] and result.fixture_label==f['label'] and result.kind==f['kind'] and (result.parent_pid,result.controller_pid,result.child_pid)==(200,100,300))
    need(label+' finite authority',result.reported_protocol_bytes_match and all(v is False for k,v in dataclasses.asdict(result).items() if type(v) is bool and k!='reported_protocol_bytes_match') and 'wrong_parent_cross_label_controller_PID_generation_disjointness' in result.semantic_obligations)
    try:result.control='other'
    except dataclasses.FrozenInstanceError:need(label+' frozen',True)
    else:raise AssertionError('I require immutable protocol results.')
    return result

@contextmanager
def fenced():
    calls=[]
    def forbidden(*args,**kwargs):calls.append(True);raise AssertionError('I forbid runtime IO/process/signal/thread/clock operations.')
    pairs=[(__import__('builtins'),['open']),(io,['open']),(os,['open','read','pread','write','pwrite','stat','lstat','fstat','listdir','scandir','readlink','close','fork','execv','execve','system','kill','killpg','pipe','getpid','getppid']),(subprocess,['Popen','run','call']),(signal,['signal','pthread_sigmask','raise_signal']),(threading.Thread,['start']),(time,['time','time_ns','monotonic','monotonic_ns','perf_counter','perf_counter_ns','clock_gettime','clock_gettime_ns','sleep'])]
    with ExitStack() as stack:
        for obj,names in pairs:
            for name in names:
                if hasattr(obj,name):stack.enter_context(patch.object(obj,name,side_effect=forbidden))
        yield calls

def bad(label,f):refusal(label,lambda:call(f))
def mutate(f,key,value):
    out=copy.deepcopy(f);out[key]=value;return out

def reraw(f,index,chunk):
    f=copy.deepcopy(f);lines=f['raw'].splitlines(keepends=True);lines[index]=chunk;f['raw']=b''.join(lines);r=f['record'];r['stdout_bytes']=len(f['raw']);r['stdout_sha256']=sha(f['raw']);offset=0
    if f['kind']!='held':
        for row,line in zip(r['events'],lines):row.update(stdout_offset=offset,stdout_bytes=len(line),line_sha256=sha(line));offset+=len(line)
    return f

def variant(name,before,after):
    raw=(B/'reader_fixture_protocol.py').read_text();need('unique variant anchor '+name,raw.count(before)==1);raw=raw.replace(before,after);ast.parse(raw)
    name='fixture_reader_bad_'+name;need('variant outside trusted names '+name,name not in trusted_names and name not in sys.modules)
    module=types.ModuleType(name);module.__file__='<'+name+'>';sys.modules[name]=module;exec(compile(raw,'<'+name+'>','exec'),module.__dict__);variants.append(dict(name=name,sha256=sha(raw.encode()),before=before,after=after));return module

def models(fixtures,seq_bad,eof_bad,typed_bad,seq_variant,eof_variant,io_variant):
    with fenced() as calls:
        for n,f in enumerate(fixtures):valid('fenced route '+str(n),f)
        baseline=fixtures[0];held_case=next(f for f in fixtures if f['kind']=='held')
        for key,value in [('control',True),('control','unknown'),('label','other'),('raw',bytearray(baseline['raw'])),('raw',b''),('raw',b'x'*(1024**2+1))]:bad('exact argument '+key+repr(type(value)),mutate(baseline,key,value))
        for key in ('record','boundary'):
            missing=copy.deepcopy(baseline);missing[key].pop(next(iter(missing[key])));bad('missing '+key+' key',missing)
            extra=copy.deepcopy(baseline);extra[key]['extra']=0;bad('extra '+key+' key',extra)
        for key in m.BOUNDARY:
            for value in [True,-1,2**127,1.0]:
                f=copy.deepcopy(baseline);f['boundary'][key]=value;bad('boundary scalar '+key+repr(value),f)
        for key,value in [('parent_pid',201),('controller_pid',101),('parent_pid',2**31),('controller_pid',200),('spawn_returned_ns',111),('first_read_zero_ns',120),('end_ns',105),('eof_processing_complete_ns',106),('terminal_ns',107),('returncode',1)]:
            f=copy.deepcopy(baseline);f['boundary'][key]=value;bad('boundary semantics '+key+str(value),f)
        for key in FLAGS:
            for value in [not FLAGS[key],int(FLAGS[key])]:
                f=copy.deepcopy(baseline);f['record'][key]=value;bad('reported flag exact '+key+repr(value),f)
        for field,value in [('stdout_bytes',True),('stdout_bytes',len(baseline['raw'])-1),('stdout_sha256','0'*64),('kind','other'),('stdout_eof_ns',0),('stdout_eof_ns',2**127)]:
            f=copy.deepcopy(baseline);f['record'][field]=value;bad('record scalar '+field+repr(value),f)
        for field,value in [('stdout_offset',1),('stdout_bytes',0),('stdout_bytes',True),('line_sha256','0'*64),('received_ns',104),('received_ns',2**127-1),('received_ns',True)]:
            f=copy.deepcopy(baseline);f['record']['events'][0][field]=value;bad('event field '+field+repr(value),f)
        for field,value in [('command','e'),('before_ns',True),('before_ns',0),('after_ns',0),('after_ns',2**127-1)]:
            f=copy.deepcopy(baseline);f['record']['writes'][0][field]=value;bad('write field '+field+repr(value),f)
        for field in ['events','writes']:
            f=copy.deepcopy(baseline);f['record'][field]=f['record'][field]*40;bad('bounded ledger '+field,f)
            f=copy.deepcopy(baseline);f['record'][field]=[];bad('empty ledger '+field,f)
        for name,chunk in [('UTF8',b'\xff\n'),('duplicate',b'{"event":"owned-ready","event":"owned-ready"}\n'),('NaN',b'{"event":NaN}\n'),('partial',b'{"event":"owned-ready"}'),('nested',b'{"event":{"nested":1}}\n'),('empty',b'\n'),('extra-line',b'{}\n{}\n'),('unknown',b'{"event":"other"}\n')]:bad('raw language '+name,reraw(baseline,0,chunk))
        f=copy.deepcopy(baseline);f['raw']+=b'x';f['record']['stdout_bytes']+=1;f['record']['stdout_sha256']=sha(f['raw']);bad('complete stdout coverage',f)
        for key in ('row','received_ns'):
            f=copy.deepcopy(held_case);f['record']['rows'][0].pop(key);bad('held row shape '+key,f)
        for name,chunk in [('held-unknown',b'{}\n'),('held-UTF8',b'\xff\n'),('held-partial',b'{}'),('held-extra-line',b'{}\n{}\n')]:bad(name,reraw(held_case,0,chunk))
        for raw,label in [(b'{"x":1,"x":2}', 'duplicate JSON'),(b'{"x":NaN}','nonfinite JSON'),(b'\xff','UTF8 JSON'),(b'{"x":"'+b'x'*4097+b'"}','string JSON'),(b'{'*17+b'0'+b'}'*17,'depth JSON')]:
            refusal(label,lambda raw=raw:m.verify('live','fixture',baseline['raw'],raw,encode(baseline['boundary'])))
        for label,f,protocol,boundary,want in [('protocol length',baseline,b'x'*(m.MAX_PROTOCOL+1),encode(baseline['boundary']),0),('protocol exact bytes',baseline,bytearray(encode(baseline['record'])),encode(baseline['boundary']),0),('boundary length',baseline,encode(baseline['record']),b'x'*(m.MAX_BOUNDARY+1),1),('held raw length',mutate(held_case,'raw',b'x'*8193),encode(held_case['record']),encode(held_case['boundary']),0)]:
            with patch.object(m.roots,'_json',wraps=m.roots._json) as parser:
                refusal('bound before parser '+label,lambda f=f,protocol=protocol,boundary=boundary:m.verify(f['control'],f['label'],f['raw'],protocol,boundary))
                need('attributed parser count '+label,parser.call_count==want)
        with patch.object(ordinary,'FixtureStream',wraps=ordinary.FixtureStream) as constructor:
            bad('EOF fails before constructor',eof_bad);need('EOF constructor count zero',constructor.call_count==0)
        offset_bad=copy.deepcopy(baseline);offset_bad['record']['events'][0]['stdout_offset']=1
        with patch.object(ordinary.FixtureStream,'feed',side_effect=AssertionError('I forbid a feed before offset admission.')) as feed:
            bad('offset before feed',offset_bad);need('offset feed count zero',feed.call_count==0)
        bad('literal route sequence',seq_bad);bad('EOF callback interval',eof_bad);bad('typed event ledger',typed_bad)
        need('sequence guard-disabled counterexample',seq_variant.verify(seq_bad['control'],seq_bad['label'],seq_bad['raw'],encode(seq_bad['record']),encode(seq_bad['boundary'])).reported_protocol_bytes_match)
        need('EOF guard-disabled counterexample',call(eof_bad,eof_variant).reported_protocol_bytes_match)
        with patch.object(m.roots,'_same',side_effect=lambda a,b:a==b):need('typed equality guard-disabled counterexample',call(typed_bad).reported_protocol_bytes_match)
        for dep,name,f in [(ordinary,'FixtureStream',baseline),(held,'HeldStream',held_case),(m.roots,'_json',baseline)]:
            try:raise ValueError('private outer /secret/path')
            except ValueError:
                with patch.object(dep,name,side_effect=ValueError('private inner /secret/path')):refusal('active exception privacy '+name,lambda:call(f))
            for primary in [KeyboardInterrupt(),SystemExit(17)]:
                with patch.object(dep,name,side_effect=primary):refusal('primary identity '+name+type(primary).__name__,lambda:call(f),primary=primary)
        need('no forbidden operation in all protocol cases',calls==[])
    with fenced() as calls:refusal('injected IO variant refuses',lambda:call(fixtures[0],io_variant),target=io_variant)
    need('fence observes injected IO outside normalized refusal',len(calls)==1)

def authority_models(authority):
    inv=dict(kind=authority.K,tools=['Read','Glob','Grep'],restricted=True,mcp_servers=[],nested_agents_allowed=False,source_edits_allowed=False,exit_code=0,timed_out=False,sources_unchanged=True,review_sha256='a'*64,prompt_sha256='b'*64,source_before_sha256={'x':'c'*64},source_after_sha256={'x':'c'*64})
    review=dict(verdict='approve',scope='raw fixture protocol reader',findings=[])
    def admit(i,r,**kwargs):authority.authorize(i,r,review_sha=kwargs.get('review_sha','a'*64),prompt_sha=kwargs.get('prompt_sha','b'*64),current=kwargs.get('current',{'x':'c'*64}))
    admit(inv,review);need('synthetic review authority positive',True)
    for severity in ['low','info','advisory']:
        r=copy.deepcopy(review);r['findings']=[{'severity':severity}];admit(inv,r);need('synthetic permitted severity '+severity,True)
    cases=[]
    for key,value in [('kind','wrong'),('tools',['Bash']),('restricted',False),('mcp_servers',['x']),('nested_agents_allowed',True),('source_edits_allowed',True),('exit_code',1),('timed_out',True),('sources_unchanged',False),('review_sha256','0'*64),('prompt_sha256','0'*64),('source_before_sha256',{}),('source_after_sha256',{})]:
        i=copy.deepcopy(inv);i[key]=value;cases.append(('invocation '+key,i,review,{}))
    for key,value in [('verdict','reject'),('scope','wrong'),('findings',[{'severity':'medium'}]),('findings',[{'severity':'blocking'}]),('findings',[{'severity':'unknown'}])]:
        r=copy.deepcopy(review);r[key]=value;cases.append(('review '+key+str(value),inv,r,{}))
    cases.append(('current pins',inv,review,{'current':{}}))
    for label,i,r,kw in cases:
        try:admit(i,r,**kw)
        except RuntimeError:need('synthetic rejected authority '+label,True)
        else:raise AssertionError('I require failed review authority to refuse.')


def main():
    global m,ordinary,held,trusted_names
    config=json.loads(Path(sys.argv[1]).read_bytes());need('isolated supported flags',sys.platform=='linux' and sys.flags.isolated==1 and sys.flags.no_site==1 and sys.flags.dont_write_bytecode==1 and sys.flags.safe_path and sys.flags.ignore_environment==1)
    for name,want in config['sources'].items():need('source pin '+name,sha((B/name).read_bytes())==want)
    authority_models(load('fixture_reader_authorization',B/'fixture-reader-supervisor.py.txt'))
    trusted_names=['reader_git_tree','reader_source','reader_roots','fixture_protocol','held_writer','reader_fixture_protocol']
    for name in trusted_names:need('fresh trusted binding '+name,name not in sys.modules);load(name,B/(name+'.py'))
    m=sys.modules['reader_fixture_protocol'];ordinary=sys.modules['fixture_protocol'];held=sys.modules['held_writer'];need('exact dependency aliases',m.ordinary is ordinary and m.held is held and m.roots is sys.modules['reader_roots'])
    pending=[m];seen={};files=set()
    while pending:
        module=pending.pop()
        if id(module) in seen:continue
        seen[id(module)]=module;path=Path(module.__file__);need('trusted instance path '+module.__name__,path.parent==B and path.name in config['dependencies']+['reader_fixture_protocol.py'] and sha(path.read_bytes())==config['sources'][path.name]);files.add(path.name)
        pending.extend(v for v in vars(module).values() if isinstance(v,types.ModuleType) and getattr(v,'__file__',None) and Path(v.__file__).parent==B)
    need('exact transitive filenames',files==set(config['dependencies'])|{'reader_fixture_protocol.py'});need('duplicate trusted instances retained',len(seen)==13)
    nodes=list(ast.walk(ast.parse((B/'reader_fixture_protocol.py').read_bytes())));need('no removable runtime assertions',not any(isinstance(n,ast.Assert) for n in nodes));need('adapter import allowlist',{n.module for n in nodes if isinstance(n,ast.ImportFrom)}|{a.name for n in nodes if isinstance(n,ast.Import) for a in n.names}=={'dataclasses','hashlib','fixture_protocol','held_writer','reader_roots'})
    fixtures=[model(*r) for r in ROUTES]+[model(*ROUTES[0],spaced=True),model(*ROUTES[0],equal=True),model(*ROUTES[-1],equal=True)]
    for n,f in enumerate(fixtures):valid('prewarm '+str(n),f)
    for f in (fixtures[0],fixtures[-1]):
        refusal('prewarm decoder failure '+f['kind'],lambda f=f:call(reraw(f,0,b'{}\n')))
        refusal('prewarm UTF8 failure '+f['kind'],lambda f=f:call(reraw(f,0,b'\xff\n')))
    refusal('prewarm JSON failure',lambda:m.verify('live','fixture',fixtures[0]['raw'],b'bad',encode(fixtures[0]['boundary'])))
    seq_bad=copy.deepcopy(fixtures[0]);seq_bad.update(control='wrong-parent',label='parent-a')
    eof_bad=copy.deepcopy(fixtures[0]);eof_bad['record']['stdout_eof_ns']+=1000
    typed_bad=copy.deepcopy(fixtures[0]);next(r['row'] for r in typed_bad['record']['events'] if r['row'].get('event')=='owned-command')['valid']=1
    seq_variant=variant('sequence',"    _need(tuple(w['command'] for w in writes)==commands)\n",'')
    eof_variant=variant('EOF',"    _need(b['end_ns']<=stamp<=b['eof_processing_complete_ns'])\n",'')
    io_variant=variant('IO',"    value=_json(protocol_raw,MAX_PROTOCOL);", "    open('/never-open', 'rb')\n    value=_json(protocol_raw,MAX_PROTOCOL);")
    models(fixtures,seq_bad,eof_bad,typed_bad,seq_variant,eof_variant,io_variant)
    need('trusted binding survives variants',sys.modules['reader_fixture_protocol'] is m and all(v['name'] not in trusted_names for v in variants))
    for name,want in config['sources'].items():need('final source pin '+name,sha((B/name).read_bytes())==want)
    return dict(complete=True,checks=checks,count=len(checks),variants=variants,project_module_instances=len(seen),unique_project_files=len(files),optimized=bool(sys.flags.optimize),version=sys.version,executable=sys.executable,native_execution=False,full_reader_checked=False)

if __name__=='__main__':
    started=time.monotonic();report=dict(complete=False,checks=checks)
    try:report=main()
    finally:report['seconds']=time.monotonic()-started;report['count']=len(checks);print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
