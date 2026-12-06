"""I qualify one reviewed owner-reader cohort with pure synthetic byte models."""
from pathlib import Path
import ast,copy,dataclasses,hashlib,io,json,os,signal,socket,subprocess,sys,threading,time,types,_thread
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
B=Path(__file__).resolve().parent;checks=[];variant_records=[]
def need(label,v):
    if not v:raise AssertionError(label)
    checks.append(label)
def sha(v):return hashlib.sha256(v).hexdigest()
def helper(name,filename):
    need('fresh helper '+name,name not in sys.modules);m=types.ModuleType(name);m.__file__=str(B/filename);sys.modules[name]=m;exec(compile(sources[filename],str(B/filename),'exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m

def call(case,target=None):return (m if target is None else target).verify(*model.arguments(case))
def refuse(label,fn,target=None,primary=None):
    target=m if target is None else target
    try:fn()
    except BaseException as e:
        if primary is None:need(label,type(e) is target.CaptureRefusal and str(e)=='I refuse my reported control capture.' and e.__cause__ is None and e.__context__ is None and e.__suppress_context__ is True)
        else:need(label,e is primary)
    else:raise AssertionError('I expected refusal: '+label)
def private_refuse(label,fn):
    try:fn()
    except m._Invalid:need(label,True)
    else:raise AssertionError('I expected private refusal: '+label)
def bad(label,case):refuse(label,lambda:call(case))
def row(case,label):return next(r for r in case['value']['processes'] if r['label']==label)
def changed(case,path,value):
    case=copy.deepcopy(case);node=case['value']
    for key in path[:-1]:node=node[key]
    node[path[-1]]=value;return model.seal(case)
def rebind(case,path,raw):
    case=copy.deepcopy(case);case['rawmap'][path]=raw
    for r in case['value']['processes']:
        for channel in ('stdout','stderr'):
            if path.endswith('/'+r['label']+'.'+channel):
                r['files'][channel].update(bytes=len(raw),sha256=sha(raw));r['channels'][channel].update(total_bytes=len(raw),retained_bytes=len(raw))
                if channel=='stdout' and 'query_packet' in r:r['query_packet']=dict(bytes=len(raw),sha256=sha(raw))
    return model.seal(case)

def valid(label,case,target=None):
    target=m if target is None else target;v=call(case,target)
    need(label+' exact frozen result',type(v) is target.Result and type(v.processes) is tuple and type(v.protocols) is tuple)
    need(label+' raw hashes',v.control==case['control'] and v.manifest_sha256==sha(case['manifest']) and v.storage_projection_sha256==(None if case['storage'] is None else sha(model.encode(case['storage']))) and v.stream_count==len(case['rawmap']) and v.stream_bytes==sum(len(x) for x in case['rawmap'].values()))
    expected={'controls/'+case['control']+'/manifest.json':case['manifest'],**case['rawmap']}
    need(label+' complete checked references',{r.path:(r.bytes,r.sha256) for r in v.references}=={p:(len(raw),sha(raw)) for p,raw in expected.items()})
    need(label+' authority boundaries',all(value is (key in ('reported_capture_relations_match','reported_exit_relations_match')) for key,value in dataclasses.asdict(v).items() if type(value) is bool))
    need(label+' projection frontier','control_document_projection_binding_and_source_admission' in v.semantic_obligations and (('publication_outcome_unproved_missing_forced_held_projection_1346' in v.semantic_obligations)==(case['storage'] is None)))
    need(label+' bound children',len(v.protocols)==(2 if case['control']=='wrong-parent' else 1) and all(type(c) is m.protocols.Result and c.reported_protocol_bytes_match and c.owner_manifest_bound is False for name,c in v.protocols))
    need(label+' concrete witness',len(v.callback_witnesses)==len(v.protocols) and all(type(w[1]) is tuple and type(w[2]) is tuple and all(a<b for a,b in zip(w[1],w[1][1:])) for w in v.callback_witnesses))
    try:v.control='changed'
    except dataclasses.FrozenInstanceError:need(label+' immutable',True)
    else:raise AssertionError('I require a frozen capture result.')
    return v

FENCE_PAIRS=[(__import__('builtins'),['open']),(io,['open']),(os,['open','read','pread','write','pwrite','stat','lstat','fstat','listdir','scandir','readlink','close','fork','execv','execve','system','kill','killpg','pipe','getpid','getppid','mkdir','unlink','remove','rename','replace','rmdir','symlink','link','truncate','chmod','chdir','getcwd','access','dup','dup2','posix_spawn','popen','waitpid']),(subprocess,['Popen','run','call']),(socket,['socket']),(signal,['signal','pthread_sigmask','raise_signal','alarm','setitimer']),(threading.Thread,['start']),(_thread,['start_new_thread']),(time,['time','time_ns','monotonic','monotonic_ns','perf_counter','perf_counter_ns','clock_gettime','clock_gettime_ns','sleep','process_time','process_time_ns','thread_time','thread_time_ns'])]
@contextmanager
def fence():
    called=[]
    def blocked(kind):
        def fail(*a,**kw):called.append(kind);raise AssertionError('I refuse a fenced operation.')
        return fail
    with ExitStack() as stack:
        for obj,names in FENCE_PAIRS:
            for name in names:
                if hasattr(obj,name):stack.enter_context(patch.object(obj,name,side_effect=blocked(name)))
        yield called

def variant(name,before,after):
    text=sources['reader_control_capture.py'].decode();need('unique variant edit '+name,text.count(before)==1);text=text.replace(before,after);ast.parse(text);name='owner_reader_bad_'+name;need('nontrusted variant name '+name,name not in initial_aliases and name not in sys.modules)
    mod=types.ModuleType(name);mod.__file__='<'+name+'>';sys.modules[name]=mod;exec(compile(text,mod.__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),mod.__dict__);variant_records.append(dict(name=name,sha256=sha(text.encode()),before=before,after=after));return mod

def authority_models(a):
    inv=dict(kind=a.K,tools=['Read','Glob','Grep'],restricted=True,mcp_servers=[],nested_agents_allowed=False,source_edits_allowed=False,exit_code=0,timed_out=False,sources_unchanged=True,review_sha256='a'*64,prompt_sha256='b'*64,source_before_sha256={'x':'c'*64},source_after_sha256={'x':'c'*64});review=dict(verdict='approve',scope='raw owner capture reader',findings=[])
    def admit(i,r,**kw):a.authorize(i,r,review_sha=kw.get('review_sha','a'*64),prompt_sha=kw.get('prompt_sha','b'*64),current=kw.get('current',{'x':'c'*64}))
    admit(inv,review);need('synthetic authority positive',True)
    for severity in ['low','info','advisory']:
        r=copy.deepcopy(review);r['findings']=[{'severity':severity}];admit(inv,r);need('synthetic allowed severity '+severity,True)
    mutations=[]
    for key,value in [('kind','wrong'),('tools',['Bash']),('restricted',False),('mcp_servers',['x']),('nested_agents_allowed',True),('source_edits_allowed',True),('exit_code',1),('timed_out',True),('sources_unchanged',False),('review_sha256','0'*64),('prompt_sha256','0'*64),('source_before_sha256',{}),('source_after_sha256',{})]:
        i=copy.deepcopy(inv);i[key]=value;mutations.append((key,i,review,{}))
    for key,value in [('verdict','reject'),('scope','wrong'),('findings',[{'severity':'medium'}]),('findings',[{'severity':'blocking'}]),('findings',[{'severity':'unknown'}])]:
        r=copy.deepcopy(review);r[key]=value;mutations.append((key+str(value),inv,r,{}))
    for key in ('review_sha','prompt_sha','current'):mutations.append(('argument '+key,inv,review,{key:{} if key=='current' else '0'*64}))
    for label,i,r,kw in mutations:
        try:admit(i,r,**kw)
        except RuntimeError:need('synthetic authority refuses '+label,True)
        else:raise AssertionError('I require failed authority to refuse.')

def readback_models(rb,config,trace):
    version=sys.version.split()[0];optimized=bool(sys.flags.optimize)
    value=dict(complete=True,count=1,checks=['synthetic retained output'],version=config['interpreters'][version]['sys_version'],executable=config['interpreters'][version]['executable'],optimized=optimized,native_execution=False,full_reader_checked=False,runtime_module_instances=14,runtime_unique_files=12,variants=[{} for _ in range(11)],flags=dict(isolated=1,no_site=1,dont_write_bytecode=1,safe_path=True,ignore_environment=1,optimize=int(optimized)),executed_source_records=copy.deepcopy(trace))
    rb.validate_mode(value,version,optimized,config);need('synthetic retained output admitted',True)
    def denied(label,fn):
        try:fn()
        except RuntimeError:need('retained readback refuses '+label,True)
        else:raise AssertionError('I require retained readback refusal: '+label)
    for key in value['flags']:
        badvalue=copy.deepcopy(value);badvalue['flags'][key]=77;denied('flag '+key,lambda:rb.validate_mode(badvalue,version,optimized,config))
    for field in ['name','file','sha256']:
        badvalue=copy.deepcopy(value);badvalue['executed_source_records'][0][field]='changed';denied('trace '+field,lambda:rb.validate_mode(badvalue,version,optimized,config))
    for label,records in [('short',trace[:-1]),('long',trace+trace[:1]),('order',list(reversed(trace)))]:
        badvalue=copy.deepcopy(value);badvalue['executed_source_records']=records;denied('trace '+label,lambda:rb.validate_mode(badvalue,version,optimized,config))
    for key,replacement in [('version','wrong'),('executable','wrong'),('count',2)]:
        badvalue=copy.deepcopy(value);badvalue[key]=replacement;denied(key,lambda:rb.validate_mode(badvalue,version,optimized,config))
    values=[copy.deepcopy(value) for _ in range(4)];rb.validate_equal(values);need('retained four-mode equality admitted',True)
    for field in ['checks','variants','executed_source_records']:
        different=copy.deepcopy(values);different[3][field]=[];denied('cross-mode '+field,lambda:rb.validate_equal(different))
    receipt=dict(input_before_sha256={'x':'a'},input_after_sha256={'x':'a'});rb.validate_inputs(receipt,['x']);need('retained input set admitted',True)
    for names in [[],['x','x'],['x','extra']]:denied('input names '+repr(names),lambda:rb.validate_inputs(receipt,names))
    for key in receipt:
        badreceipt=copy.deepcopy(receipt);badreceipt[key]={};denied('input receipt '+key,lambda:rb.validate_inputs(badreceipt,['x']))

def source_shapes():
    pump=ast.parse(sources['process_pump.py']);cls=next(n for n in pump.body if isinstance(n,ast.ClassDef) and n.name=='Pump');close=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='close');spawn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='spawn');init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    literal=next(n for n in ast.walk(close) if isinstance(n,ast.DictComp) and isinstance(n.generators[0].iter,ast.Tuple));base=ast.literal_eval(literal.generators[0].iter)
    need('actual Pump serializer row keys',set(base)|{'capture_complete','exit_observation','files'}==set(m.PROCESS_KEYS))
    channel=next(n.value for n in ast.walk(spawn) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='dict' and any(k.arg=='retention_limit' for k in n.value.keywords));need('actual Pump channel keys',{k.arg for k in channel.keywords}==set(m.CHANNEL_KEYS))
    def constant(n):
        if isinstance(n,ast.Constant) and type(n.value) is int:return n.value
        if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Mult):return constant(n.left)*constant(n.right)
        raise AssertionError('I require a literal integer multiplication.')
    need('actual control default 4MiB',constant(init.args.defaults[-1])==4194304)
    raw=sources['native_controller.py'].decode();tree=ast.parse(raw)
    for name,expect in [('live_fixture_control',True),('identity_fixture_control',True),('alarm_fixture_control',True),('forced_fixture_control',False),('held_writer_control',False)]:
        n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);text=ast.get_source_segment(raw,n);need('actual publication projection '+name,('owner_manifest_storage' in text)==expect)
    need('actual PID distinct assertion retained','len({controller_pid, parent_pid, child_pid, helper_pid}) == 4' in sources['identity.py'].decode())

def models(cases,mutants):
    base=cases['live'];forced=cases['forced'];held=cases['held1']
    with fence() as hits:
        for name,case in cases.items():valid('fenced '+name,case)
        bad('control memory rejects preparation 8MiB',changed(base,('memory_prefix_limit',),8*1024**2))
        missing=copy.deepcopy(base);missing['rawmap'].pop('controls/live/capture/fixture.stderr');model.seal(missing);bad('empty stderr entry is mandatory',missing)
        args=list(model.arguments(base));entries=list(args[3]);entries[1]=entries[0];args[3]=tuple(entries);refuse('duplicate stream path',lambda:m.verify(*args))
        queries=[r for r in base['value']['processes'] if 'query_packet' in r];path='controls/live/capture/'+queries[0]['label']+'.stdout'
        valid('query at byte cap',rebind(base,path,b'x'*24576));bad('query above byte cap',rebind(base,path,b'x'*24577))
        cap=sum(len(raw) for raw in base['rawmap'].values())
        with patch.object(m,'MAX_STREAM_TOTAL',cap):valid('stream total at cap',base)
        with patch.object(m,'MAX_STREAM_TOTAL',cap-1):bad('stream total above cap',base)
        calls=[]
        class Hostile(str):
            def __eq__(self,other):calls.append('eq');raise AssertionError('I forbid overloaded equality.')
            def __hash__(self):calls.append('hash');raise AssertionError('I forbid overloaded hashing.')
        args=list(model.arguments(base));args[4]=((Hostile('fixture'),args[4][0][1]),);refuse('exact primitive projection label',lambda:m.verify(*args));need('no projection magic methods',calls==[])
        original=call(base).protocols[0][1]
        for child in [dataclasses.replace(original,native_execution=True),types.SimpleNamespace(reported_protocol_bytes_match=True)]:
            with patch.object(m.protocols,'verify',return_value=child):bad('typed child authority refuses '+type(child).__name__,base)
        for key,value in [('acceptance',True),('descriptive_only',False),('clock','wrong'),('memory_prefix_limit',True)]:bad('root '+key,changed(base,(key,),value))
        for key,value in [('interrupted',True),('first_signal',2),('signal_count',True),('initial_mask',[2]),('finalization_complete',False),('handler_restoration_errors',['error'])]:bad('owner '+key,changed(base,('controller_owner',key),value))
        for i in range(len(base['value']['processes'])):
            for key,value in [('capture_complete',False),('setup_error','private failure'),('io_errors',[{}]),('callback_errors',[{}]),('pid',True),('cwd','/wrong'),('returncode',True)]:bad('row '+str(i)+key,changed(base,('processes',i,key),value))
        for i,case in enumerate((base,forced,held)):
            label='sample' if case is forced else 'held-parent' if case is held else 'fixture';idx=next(j for j,r in enumerate(case['value']['processes']) if r['label']==label)
            for channel in ('stdout','stderr'):
                for key,value in [('end','capture_abandoned'),('retention_valid',False),('registered',True),('memory_truncated',True),('limit_exceeded',True),('total_bytes',True),('first_read_zero_ns',0),('eof_processing_complete_ns',0)]:bad('channel '+str(i)+channel+key,changed(case,('processes',idx,'channels',channel,key),value))
            for key,value in [('path','/wrong'),('bytes',True),('sha256','0'*64)]:bad('file '+str(i)+key,changed(case,('processes',idx,'files','stdout',key),value))
        for case in (forced,held):
            idx=next(i for i,r in enumerate(case['value']['processes']) if r['forced_actions'])
            for key,value in [('group',False),('call_completed',False),('reason','wrong'),('monotonic_ns',0)]:bad('forced action '+case['control']+key,changed(case,('processes',idx,'forced_actions',0,key),value))
            bad('forced classification '+case['control'],changed(case,('processes',idx,'capture_complete'),True))
            extra=copy.deepcopy(case);extra['storage']=copy.deepcopy(base['storage']);model.seal(extra);bad('invented publication '+case['control'],extra)
        missing=copy.deepcopy(base);missing['storage']=None;bad('required publication missing',missing)
        for key,value in [('published',False),('temporary_removed',False),('nlink',2),('nlink',True),('path','/wrong'),('temporary_path','/wrong'),('device',-1),('inode',0),('error','private')]:
            f=copy.deepcopy(base);f['storage'][key]=value;bad('publication '+key,f)
        f=copy.deepcopy(base);f['storage']['sha256']='0'*64;bad('publication digest',f)
        f=copy.deepcopy(base);f['index']=tuple((p,n,'0'*64 if p.endswith('/fixture.stdout') else h) for p,n,h in f['index']);bad('indexed stream hash',f)
        need('index guard-disabled accepted counterexample',call(f,mutants['index']).reported_capture_relations_match)
        f=copy.deepcopy(base);f['value']['processes'][2]['pid']=f['value']['processes'][0]['pid'];model.seal(f);bad('overlapping PID',f)
        need('PID guard-disabled accepted counterexample',call(f,mutants['PID']).reported_capture_relations_match)
        for suffix in [b'extra',b'',b'wrong target or path\n']:
            path='controls/live/capture/sample.stderr';raw=base['rawmap'][path]+suffix if suffix==b'extra' else suffix;f=rebind(base,path,raw);bad('exact live stderr '+repr(suffix),f)
        f=rebind(base,'controls/live/capture/sample.stderr',base['rawmap']['controls/live/capture/sample.stderr'][:-1]);need('status guard-disabled accepted counterexample',call(f,mutants['status']).reported_capture_relations_match)
        for key,value in [('bytes',True),('sha256','0'*64)]:bad('query digest '+key,changed(base,('processes',1,'query_packet',key),value))
        f=copy.deepcopy(base);f['value']['processes'][1]['pid']=300;model.seal(f);bad('helper target PID reuse',f)
        bad('absent helper target PID reuse',changed(base,('processes',5,'pid'),300))
        f=copy.deepcopy(forced);row(f,'forced-post')['pid']=row(f,'forced-pre')['pid'];model.seal(f);bad('forced helper uniqueness',f)
        for case,labels in [(base,('live-pre','owned-zombie','owned-absent')),(cases['alarm255'],('alarm-pre','alarm-mid','alarm-zombie','alarm-absent'))]:
            for i,earlier in enumerate(labels):
                for later in labels[i+1:]:
                    need('lifecycle PID mutation nonoverlap '+case['control']+earlier+later,row(case,earlier)['terminal_ns']<=row(case,later)['spawn_start_ns'])
                    f=copy.deepcopy(case);row(f,later)['pid']=row(f,earlier)['pid'];model.seal(f);bad('lifecycle helper uniqueness '+case['control']+earlier+later,f)
        f=copy.deepcopy(forced);row(f,'sample')['forced_actions'][0]['reserved_leader_lookup_absent']=True;model.seal(f);valid('forced optional leader lookup absent',f)
        for value in [False,1]:
            f=copy.deepcopy(forced);row(f,'sample')['forced_actions'][0]['reserved_leader_lookup_absent']=value;model.seal(f);bad('forced leader lookup exact true '+repr(value),f)

        for case in (base,cases['alarm255'],forced,held):
            idx=next(i for i,r in enumerate(case['value']['processes']) if r['label'] in ('fixture','held-parent'));r=case['value']['processes'][idx]
            for key,value in [('exit_notice_required',False),('queue_closed',False),('exit_notice_ns',0),('last_prior_poll_ns',0),('exit_coverage_start_ns',0),('exit_coverage_index',0)]:
                if key=='exit_coverage_index' and r['exit_observation'][key]==0:continue
                bad('notice '+case['control']+key,changed(case,('processes',idx,'exit_observation',key),value))
            for key,value in [('pid',999),('queue_cloexec',False),('requested_flags',0),('errno',3)]:bad('registration '+case['control']+key,changed(case,('processes',idx,'exit_observation','registration',key),value))
            for key,value in [('selector_timeout_seconds',True),('selector_timeout_seconds',.003),('selector_timeout_seconds',-0.1),('selector_timeout_seconds',-0.0),('notice_poll_timeout_seconds',0.0)]:bad('wait policy '+case['control']+key+repr(value),changed(case,('processes',idx,'exit_observation','exit_wait_policy',0,key),value))
            f=copy.deepcopy(case);ex=f['value']['processes'][idx]['exit_observation'];ex['exit_iterations'].pop(1);ex['exit_wait_policy'].pop(1);model.seal(f);bad('omitted interior tick '+case['control'],f)
            f=copy.deepcopy(case);f['value']['processes'][idx]['callback_brackets'][0]['channel']='stderr';model.seal(f);bad('callback channel '+case['control'],f)
            f=copy.deepcopy(case);f['value']['processes'][idx]['callback_brackets'][0]['before_ns']=0;model.seal(f);bad('callback launch interval '+case['control'],f)
            f=copy.deepcopy(case);cb=f['value']['processes'][idx]['callback_brackets'][1];cb['before_ns']+=1000;cb['after_ns']+=1000;model.seal(f);bad('unbound protocol callback '+case['control'],f)
        first_helpers={'live':'live-pre','alarm':'alarm-pre','forced':'forced-pre','held-writer':'held-pre'}
        for case in (base,cases['alarm255'],forced,held):
            fixture=next(r for r in case['value']['processes'] if r['label'] in ('fixture','held-parent'));i=case['value']['processes'].index(fixture);late=row(case,first_helpers[case['control']])['spawn_start_ns']+1
            bad('late arming '+case['control'],changed(case,('processes',i,'exit_observation','exit_coverage_start_ns'),late))
        gap=copy.deepcopy(forced);pairs=list(zip(gap['value']['ticks'][::2],gap['value']['ticks'][1::2]));removed={pair for pair in pairs if 5000000<pair[0]<12000000};need('two idle gap-control ticks',len(removed)==2)
        gap['value']['ticks']=[x for pair in pairs if pair not in removed for x in pair]
        for r in gap['value']['processes']:
            ex=r['exit_observation'];deleted=[v['poll'] for v in ex['exit_iterations'] if (v['start_ns'],v['end_ns']) in removed]
            keep=[i for i,v in enumerate(ex['exit_iterations']) if (v['start_ns'],v['end_ns']) not in removed];ex['exit_iterations']=[ex['exit_iterations'][i] for i in keep];ex['exit_wait_policy']=[ex['exit_wait_policy'][i] for i in keep];ex['polls']=[v for v in ex['polls'] if v not in deleted]
        model.seal(gap);bad('actual reported coverage gap',gap);need('gap guard-disabled accepted counterexample',call(gap,mutants['gap']).reported_exit_relations_match)
        f=changed(base,('memory_prefix_limit',),float(4*1024**2))
        with patch.object(m,'_owner',wraps=m._owner) as guard:bad('float wrong path before owner',f);need('float path attribution',guard.call_count==0)
        for value in [float('nan'),float('inf')]:bad('nonfinite manifest '+str(value),changed(base,('processes',0,'exit_observation','exit_wait_policy',0,'selector_timeout_seconds'),value))
        for badraw,label in [(b'\xff','UTF8'),(b'{"x":1,"x":2}','duplicate'),(b'{"x":NaN}','NaN')]:
            args=list(model.arguments(base));args[1]=badraw;refuse('owner JSON '+label,lambda args=args:m.verify(*args))
        with patch.object(m,'MAX_MANIFEST',len(base['manifest'])-1),patch.object(m.json,'loads',wraps=m.json.loads) as loads:bad('manifest bound before parse',base);need('manifest parser attribution',loads.call_count==0)
        mini=model.encode({'x':1})
        with patch.object(m,'MAX_VALUES',2):need('private value cap at boundary',m._owner_json(mini)=={'x':1})
        with patch.object(m,'MAX_VALUES',1):private_refuse('private value cap over',lambda:m._owner_json(mini))
        with patch.object(m,'MAX_TOKENS',3):need('private token cap at boundary',m._owner_json(mini)=={'x':1})
        with patch.object(m,'MAX_TOKENS',2):private_refuse('private token cap over',lambda:m._owner_json(mini))
        need('abstract non-earliest interval witness',m._ordered_witness(((0,1),(1,2)),(0,1))==(1,2))
        private_refuse('abstract no feasible interval witness',lambda:m._ordered_witness(((0,1),(1,1)),(0,1)))
        f=copy.deepcopy(base);f['extra']['controls/live/unexpected']=b'x';model.seal(f);bad('control subtree closure',f)
        f=copy.deepcopy(base);f['extra'].pop('controls/live/sample.txt');model.seal(f);bad('required live report inventory',f)
        f=copy.deepcopy(held);f['extra']['controls/held-writer/sample.txt']=b'';model.seal(f);bad('held report forbidden',f)
        for dep,name in [(m,'_owner_json'),(m.protocols,'verify')]:
            try:raise ValueError('private outer /secret/path')
            except ValueError:
                with patch.object(dep,name,side_effect=ValueError('private inner /secret/path')):bad('active exception privacy '+name,base)
            for primary in [KeyboardInterrupt(),SystemExit(17)]:
                with patch.object(dep,name,side_effect=primary):refuse('primary identity '+name+type(primary).__name__,lambda:call(base),primary=primary)
        need('all owner models used no fenced operation',hits==[])

def main():
    global sources,m,model,initial_aliases
    config=json.loads(Path(sys.argv[1]).read_bytes());sources={n:(B/n).read_bytes() for n in config['sources']}
    need('isolated supported flags',sys.platform=='linux' and sys.flags.isolated==1 and sys.flags.no_site==1 and sys.flags.dont_write_bytecode==1 and sys.flags.safe_path and sys.flags.ignore_environment==1)
    for n,want in config['sources'].items():need('source pin '+n,sha(sources[n])==want)
    authority_models(helper('owner_authority','owner-reader-supervisor.py.txt'));readback=helper('owner_retained_readback','owner-reader-readback.py.txt');authority_models(readback)
    auth_trees=[next(n for n in ast.parse(sources[file]).body if isinstance(n,ast.FunctionDef) and n.name=='authorize') for file in ['owner-reader-supervisor.py.txt','owner-reader-readback.py.txt']];need('identical retained authorization predicate',ast.dump(auth_trees[0],include_attributes=False)==ast.dump(auth_trees[1],include_attributes=False))
    loader=helper('owner_pinned_loader','owner-reader-loader.py.txt');pinned=loader.Pinned(B,sources,config['sources']);m=pinned.load();initial_aliases={n:sys.modules[n] for n in loader.STATIC};graph=pinned.graph(m)
    need('exact runtime graph',len(graph)==14 and {n for mod,n in graph.values()}==set(config['runtime_files']) and len(config['runtime_files'])==12 and len(pinned.executed)==14)
    for name,path in [('foreign',B/'reader_control_capture.py'),('reader_control_capture',B/'process_pump.py'),('reader_control_capture',Path('/never')/'reader_control_capture.py')]:
        try:pinned.spec(name,path)
        except RuntimeError:need('unlisted load refused '+name+path.name,True)
        else:raise AssertionError('I require an exact listed source load.')
    altered=dict(sources);altered['reader_control_capture.py']=b'I must not execute this changed buffer.';other=loader.Pinned(B,altered,config['sources']);spec=other.spec('reader_control_capture',B/'reader_control_capture.py')
    try:spec.loader.exec_module(types.ModuleType('unloaded_wrong_buffer'))
    except RuntimeError:need('changed buffer refuses before compile',other.executed==[])
    else:raise AssertionError('I require a changed buffer to refuse.')
    need('distinct identity instances',m.protocols.ordinary.checks.identity is not m.protocols.held.identity and m.protocols.ordinary.checks.identity.Refusal is not m.protocols.held.identity.Refusal)
    tree=ast.parse(sources['reader_control_capture.py']);imports={a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}|{n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)};need('runtime import allowlist',imports=={'dataclasses','bisect','hashlib','json','math','re','reader_roots','reader_fixture_protocol'});need('no removable runtime assertions',not any(isinstance(n,ast.Assert) for n in ast.walk(tree)));source_shapes()
    model=helper('owner_byte_models','owner-reader-model.py.txt');cases={c:model.build(m.protocols,c) for c in ['live','wrong-parent','nonfatal','forced']};cases.update(alarm255=model.build(m.protocols,'alarm'),alarm0=model.build(m.protocols,'alarm',alarm_code=0),alarm_absent_report=model.build(m.protocols,'alarm',report=False),forced_absent_report=model.build(m.protocols,'forced',report=False),live_PID_reuse=model.build(m.protocols,'live',reuse=True))
    for n in (1,2,3):cases['held'+str(n)]=model.build(m.protocols,'held-writer',absence=n)
    for name,case in cases.items():valid('prewarm '+name,case)
    for raw,label in [(b'bad','JSON'),(b'\xff','UTF8'),(b'{\"x\":1,\"x\":2}','duplicate'),(b'{\"x\":NaN}','nonfinite')]:bad('prewarm '+label+' error',dict(cases['live'],manifest=raw))
    with patch.object(m.protocols,'verify',side_effect=ValueError('private prewarm')):bad('prewarm child error',cases['live'])
    index=variant('index',"        _need(index.get(path)==(len(raw),_sha(raw)));",'        ')
    pid=variant('PID',"    for i,a in enumerate(rows):\n        for b in rows[i+1:]:_need(a['pid']!=b['pid'] or a['terminal_ns']<=b['spawn_start_ns'])\n",'')
    status=variant('status',"_need(out==b'' and err==protocols.held.status.expected_stderr(expected))","_need(out==b'')")
    injections=[('open','__import__("builtins").open("/never-open","rb")',__import__('builtins'),'open'),('stat','__import__("os").stat("/never-stat")',os,'stat'),('process','__import__("subprocess").run(["/never-run"])',subprocess,'run'),('signal','__import__("signal").signal(2,0)',signal,'signal'),('thread','__import__("threading").Thread().start()',threading.Thread,'start'),('clock','__import__("time").monotonic_ns()',time,'monotonic_ns'),('network','__import__("socket").socket()',socket,'socket')]
    injected=[]
    for name,expr,obj,method in injections:injected.append((name,variant(name,'    index=roots._index(index_entries);', '    '+expr+'\n    index=roots._index(index_entries);'),obj,method))
    gap=variant('gap',"if prev_end is not None:_need(v['start_ns']-prev_end<=GAP and p['after_ns']-prev_poll<=GAP)",'if prev_end is not None:pass')
    models(cases,dict(index=index,PID=pid,status=status,gap=gap))
    for name,badmodule,obj,method in injected:
        # My safety fallback prevents real effects even if the primary fence is missing.
        with patch.object(obj,method,side_effect=AssertionError('I lack the primary fence.')):
            with fence() as hits:refuse('injected '+name+' refused',lambda:call(cases['live'],badmodule),target=badmodule)
        need('injected class attribution '+name,hits==[method])
    need('all static aliases preserved',all(sys.modules[n] is mod for n,mod in initial_aliases.items()) and m.roots is sys.modules['reader_roots'] and m.protocols is sys.modules['reader_fixture_protocol'] and m.protocols.ordinary is sys.modules['fixture_protocol'] and m.protocols.held is sys.modules['held_writer'])
    need('all dynamic module identities preserved',set(pinned.graph(m))==set(graph) and all(pinned.graph(m)[i][0] is graph[i][0] for i in graph))
    readback_models(readback,config,pinned.executed)
    for n,want in config['sources'].items():need('final disk pin '+n,sha((B/n).read_bytes())==want)
    return dict(complete=True,checks=checks,count=len(checks),variants=variant_records,executed_source_records=pinned.executed,runtime_module_instances=len(graph),runtime_unique_files=len({n for mod,n in graph.values()}),case_names=list(cases),flags={n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')},optimized=bool(sys.flags.optimize),version=sys.version,executable=sys.executable,native_execution=False,full_reader_checked=False)
if __name__=='__main__':
    report=dict(complete=False,checks=checks);started=time.monotonic()
    try:report=main()
    finally:report.update(seconds=time.monotonic()-started,count=len(checks));print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
