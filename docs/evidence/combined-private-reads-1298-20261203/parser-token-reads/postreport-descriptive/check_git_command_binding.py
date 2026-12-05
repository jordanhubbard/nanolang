"""I check current source bindings with in-memory command/capture models only."""
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path, PurePosixPath
import sys
import types

B=Path(__file__).resolve().parent
R=B.parents[4]
CHECKS=[]
OPEN_FINDINGS=('owner-closure-tracking','fatal-exit-contract','verified-bytes-and-archive-routing',
    'pre-import-trust','exact-return-shapes','Git-configuration-execution','outer-exit-and-publication',
    'producer-Python-policy','actual-host-FD-native-security-release')


def check(name,value):
    if not value:raise RuntimeError('I fail my Git command binding control: '+name)
    CHECKS.append(name)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def source(name):return (R/name[1:]).read_bytes() if name.startswith('@') else (B/name).read_bytes()


def node(raw,qualified):
    body=ast.parse(raw).body
    for part in qualified.split('.'):
        found=[n for n in body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==part]
        if len(found)!=1:raise ValueError('I refuse an unresolved source API.')
        item=found[0];body=item.body
    return item


def signature(item,bound=False):
    a=item.args;pos=[*a.posonlyargs,*a.args];defaults=[None]*(len(pos)-len(a.defaults))+a.defaults;params=[]
    def default(value):
        if value is None:return inspect.Parameter.empty
        try:return ast.literal_eval(value)
        except (ValueError,TypeError):return '<source-default>'
    for i,(arg,value) in enumerate(zip(pos,defaults)):
        if bound and i==0:continue
        params.append(inspect.Parameter(arg.arg,inspect.Parameter.POSITIONAL_ONLY if i<len(a.posonlyargs) else inspect.Parameter.POSITIONAL_OR_KEYWORD,default=default(value)))
    if a.vararg:params.append(inspect.Parameter(a.vararg.arg,inspect.Parameter.VAR_POSITIONAL))
    for arg,value in zip(a.kwonlyargs,a.kw_defaults):params.append(inspect.Parameter(arg.arg,inspect.Parameter.KEYWORD_ONLY,default=default(value)))
    if a.kwarg:params.append(inspect.Parameter(a.kwarg.arg,inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(params)


def result_keys(item):
    returns=[n for n in ast.walk(item) if isinstance(n,ast.Return)]
    if len(returns)!=1:raise ValueError('I refuse a multi-return command schema.')
    value=returns[0].value
    if not isinstance(value,ast.Call) or not isinstance(value.func,ast.Name) or value.func.id!='dict' or value.args or any(k.arg is None for k in value.keywords):
        raise ValueError('I refuse a nonliteral command return schema.')
    keys=tuple(k.arg for k in value.keywords)
    if len(set(keys))!=len(keys):raise ValueError('I refuse duplicate command return keys.')
    return keys


def selected(expression):
    return ('._core.' in expression or expression.startswith(('n.','self._bundle.','self._git.','self._retained.')) or
        expression in ('module.GitContext',"self._context['source'].binding.guard.admission",'deadline.verify','owned_command'))


def target(expression):
    if expression=='owned_command':return 'native_controller.py','owned_command',False
    name=expression.replace('self.context._core.','core.').replace('self._core.','core.')
    if name.startswith('n.'):name='core.'+name[2:]
    for prefix,file,cls in (('self._bundle.','observer_bootstrap.py','VerifiedBundle'),('self._git.','main_git_context.py','GitContext'),('self._retained.','native_controller.py','RestoredFiles')):
        if name.startswith(prefix):return file,cls+'.'+name[len(prefix):],True
    if name=='module.GitContext':return 'main_git_context.py','GitContext.__init__',True
    if name=="self._context['source'].binding.guard.admission":return '@scripts/ci_selfhosted_compound_audit.py','admission',False
    if name=='deadline.verify':return 'helper_command_deadline.py','verify',False
    if name=='core.RestoredFiles':return 'native_controller.py','RestoredFiles.__init__',True
    for prefix,file in (('core.files.','observer_file.py'),('core.publication.','publication.py'),('core.admission.','native_admission.py'),('core.product.','product_controller.py')):
        if name.startswith(prefix):return file,name[len(prefix):],False
    if name.startswith('core.'):return 'native_controller.py',name[5:],False
    raise ValueError('I refuse an unresolved selected API expression.')


def audit(raws):
    rows=[]
    for file in ('observer_run.py','main_git_context.py','native_controller.py'):
        for call in ast.walk(ast.parse(raws[file])):
            if not isinstance(call,ast.Call):continue
            expression=ast.unparse(call.func)
            if file=='native_controller.py' and expression!='owned_command':continue
            if not selected(expression):continue
            if any(isinstance(n,ast.Starred) for n in call.args) or any(k.arg is None for k in call.keywords):raise ValueError('I refuse a dynamic API argument list.')
            if len({k.arg for k in call.keywords})!=len(call.keywords):raise ValueError('I refuse duplicate API keywords.')
            callee,qualified,bound=target(expression);sig=signature(node(raws[callee],qualified),bound);error=None
            try:sig.bind(*[None for unused in call.args],**{k.arg:None for k in call.keywords})
            except TypeError as caught:error=str(caught)
            rows.append(dict(caller=file,line=call.lineno,column=call.col_offset,expression=expression,callee=callee,
                qualified=qualified,signature=str(sig),bind_refusal=error))
    return sorted(rows,key=lambda row:(row['caller'],row['line'],row['column']))


def refuse(name,action,kind):
    try:action()
    except kind as error:check(name,True);return error
    raise RuntimeError('I miss my Git binding refusal: '+name)


class CommandRefusal(RuntimeError):pass


def command_require(value,why):
    if not value:raise CommandRefusal('I refuse '+why+'.')


def definitions(raw,names):
    return [n for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]


def compile_definitions(raw,names,namespace):
    exec(compile(ast.Module(body=definitions(raw,names),type_ignores=[]),'source-only-git-binding','exec',dont_inherit=True,optimize=0),namespace)


def query_class(raw):
    cls=node(raw,'GitContext');wanted={'_guard','_operation','_query','_digest','_json_digest'}
    cls=copy.deepcopy(cls);cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
    return cls


def model(query_raw,capture_model,deadline,*,body=b'',mutate=None,signal=False,unclosed=False,command_error=None,helper_records=None,sync_store=False):
    events=[];slots=[];captures=[];store={};argv=('/usr/bin/git','--no-pager','config','--null','--show-origin','--show-scope','--list')
    class Interrupted(BaseException):pass
    class Unclosed(BaseException):
        def __init__(self,pump,primary):self.owner=pump;self.primary=primary
    def publish(value,path,storage):
        payload=(json.dumps(value,indent=2)+'\n').encode();storage.update(path=str(path),bytes=len(payload),sha256=sha(payload));store[str(path)]=copy.deepcopy(value)
    def readback(value,path,storage,**kwargs):
        check('model readback '+str(len(CHECKS)),store[str(path)]==value and storage['path']==str(path));events.append('readback')
    class Pump:
        def __init__(self,directory,**kwargs):
            events.append('pump');self.directory=directory;self._owner_closed=False;self._pending_signal=None;self.storage=None;self.manifest=None
        def spawn(self,label,argv,*,cwd,env,**kwargs):
            events.append('spawn')
            if command_error is not None:raise command_error
            args=capture_model['model'](body,b'',label=label,argv=tuple(argv),cwd=str(cwd),capture=str(self.directory))
            self.manifest=json.loads(args[0]);self.row=copy.deepcopy(self.manifest['processes'][0]);self.row['buffers']={'stdout':bytearray(body),'stderr':bytearray()};return self.row
        def wait_until(self,*args):return True
        def capture_complete(self,*args):return True
        @property
        def final_manifest_storage(self):return self.storage
        @property
        def final_manifest(self):return copy.deepcopy(self.manifest)
    def finish(pump,*args):
        events.append('finish');pump._owner_closed=not unclosed
        if signal:pump._pending_signal=2
        if pump.manifest is None:pump.manifest={'processes':[],'ticks':[]}
        pump.storage={};publish(pump.manifest,pump.directory.parent/'manifest.json',pump.storage);return copy.deepcopy(pump.manifest)
    native=dict(Path=PurePosixPath,require=command_require,sha=sha,NS=10**9,
        owner=types.SimpleNamespace(OwnedPump=Pump,UnclosedOwnership=Unclosed,ControllerInterrupted=lambda *a,**k:Interrupted()),
        product=types.SimpleNamespace(finish_owned=finish),capture_policy=types.SimpleNamespace(MAX_STREAM=8*1024**2,MAX_TICKS=131072,MAX_MANIFEST=32*1024**2),
        command_deadline=deadline,io=types.SimpleNamespace(check_owner_manifest=lambda *a,**k:None),publication=types.SimpleNamespace(readback=readback))
    compile_definitions(source('native_controller.py'),{'owned_command'},native)
    def command(directory,label,argv,*,cwd,environment,custody,seconds=60):
        check('fresh private slot '+str(len(CHECKS)),type(custody) is dict and not custody and all(custody is not slot for slot in slots));slots.append(custody)
        result=native['owned_command'](directory,label,argv,cwd=cwd,environment=environment,custody=custody,seconds=seconds)
        if mutate:mutate(result,custody)
        if sync_store:publish(result['manifest'],directory/'manifest.json',result['storage'])
        return result
    class Capture:
        def __init__(self,context,parent):self.path=parent/('query-'+str(len(captures)));self.seal=None;self.closes=0;captures.append(self);events.append('capture')
        def check(self):events.append('check')
        def close(self):self.closes+=1;events.append('close')
    ns=dict(_Capture=Capture,ARGV=argv,types=types,hashlib=hashlib,json=json,MAX_ROWS=4096,MAX_RAW=8*1024**2,SCOPES=(b'system',b'global',b'local',b'worktree'),MAX_PATH=4096)
    compile_definitions(query_raw,{'GitContextRefusal','require','_records'},ns)
    exec(compile(ast.Module(body=[query_class(query_raw)],type_ignores=[]),'source-only-Git-context-methods','exec',dont_inherit=True,optimize=0),ns)
    core=types.ModuleType('modeled_current_git_core');core.owned_command=command;core.command_deadline=deadline;core.publication=types.SimpleNamespace(readback=readback)
    modules=[dict(file='native_controller.py',executed=True,module=core),dict(file='helper_command_deadline.py',executed=True,module=deadline)]
    if helper_records:helper_records(modules,core)
    context=object.__new__(ns['GitContext']);context._core=core;context._bundle=types.SimpleNamespace(_modules=modules,require_active=lambda:None)
    context._root=PurePosixPath('/model-source');context._private_parent=PurePosixPath('/private-model');context._key=b'k'*32
    context._failed=False;context._failure_pair=None;context._facts=lambda:({'model':1},{'PRIVATE_TOKEN':'source-only'})
    context._origin=lambda scope,spelling,cache:dict(scope=scope,spelling=spelling)
    return types.SimpleNamespace(context=context,ns=ns,events=events,slots=slots,captures=captures,command=command,native=native,
        run=lambda:context._operation(lambda:context._query({'model':1},{'PRIVATE_TOKEN':'source-only'})))


def package(raws,scanner):
    old=json.loads(source('static-package-manifest.json'));entries={}
    for name,row in old['files'].items():
        raw=source(name);entries[name]=dict(bytes=len(raw),sha256=sha(raw))
        if name!='main_git_context.py':check('other package bytes unchanged '+name,entries[name]==row)
    sites=[]
    for name in old['python_files']:sites.extend(scanner['scan_python'](name,source(name)))
    check('same six admitted execution sites',len(sites)==6 and set(sites)==set(scanner['EXEC_NODES']))
    manifest=dict(schema=1,entry=old['entry'],python_files=old['python_files'],files=entries)
    raw=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    check('successor fixed caps',len(entries)==96 and len(old['python_files'])==31 and len(raw)<=1024**2 and sum(r['bytes'] for r in entries.values())<=128*1024**2 and all(0<r['bytes']<=16*1024**2 for r in entries.values()))
    return dict(authority='static-source-only',old_manifest_policy_unchanged_historical=True,
        open_findings=list(OPEN_FINDINGS),manifest=manifest)


def budgets_match(query):
    deadline_calls=[n for n in ast.walk(query) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='deadline']
    command_calls=[n for n in ast.walk(query) if isinstance(n,ast.Call) and ast.unparse(n.func)=='self._core.owned_command']
    return (len(deadline_calls)==len(command_calls)==1 and isinstance(deadline_calls[0].args[-1],ast.Constant) and
        type(deadline_calls[0].args[-1].value) is int and deadline_calls[0].args[-1].value==60 and
        any(k.arg=='seconds' and isinstance(k.value,ast.Constant) and type(k.value.value) is int and k.value.value==60 for k in command_calls[0].keywords))


def main():
    pins=json.loads(source('git-command-binding-source-pins.json'))
    for name,digest in pins.items():check('sealed '+name,sha(source(name))==digest)
    files=('observer_run.py','main_git_context.py','native_controller.py','observer_bootstrap.py','observer_file.py','publication.py','native_admission.py','product_controller.py','helper_command_deadline.py','@scripts/ci_selfhosted_compound_audit.py')
    raws={name:source(name) for name in files};rows=audit(raws)
    check('nonvacuous current cross-module calls',len(rows)>=40 and all(row['bind_refusal'] is None for row in rows))
    old=source('git-binding-before.main_git_context.py.txt');old_raws=dict(raws,**{'main_git_context.py':old});original=audit(old_raws)
    failed=[row for row in original if row['bind_refusal'] is not None]
    check('exact original missing custody countermodel',len(failed)==1 and failed[0]['expression']=='self._core.owned_command' and "'custody'" in failed[0]['bind_refusal'])
    for expression in ('self._core.unknown_api','unresolved.target'):
        refuse('unresolved API '+expression,lambda expression=expression:node(raws[target(expression)[0]],target(expression)[1]),(ValueError,KeyError))
    real=node(raws['native_controller.py'],'owned_command');keys=result_keys(real)
    check('current exact five return keys',set(keys)=={'stdout','stderr','manifest','storage','wait_completion'})
    query=node(raws['main_git_context.py'],'GitContext._query')
    sets=[set(n.value for n in x.elts) for x in ast.walk(query) if isinstance(x,ast.Set) and all(isinstance(n,ast.Constant) for n in x.elts)]
    check('query schema equals real return AST',set(keys) in sets)
    result_reads=[]
    for file,qualified,var in (('main_git_context.py','GitContext._query','result'),('native_controller.py','_build_helpers_for','result'),('native_controller.py','completed_command_entries','outcome'),('native_controller.py','_build_helpers_for','version'),('native_controller.py','_build_helpers_for','resources')):
        item=node(raws[file],qualified)
        reads=sorted({n.slice.value for n in ast.walk(item) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id==var and isinstance(n.slice,ast.Constant) and type(n.slice.value) is str})
        check('constant result reads subset '+qualified,bool(reads) and set(reads)<=set(keys));result_reads.append(dict(file=file,qualified=qualified,variable=var,keys=reads))
    signatures=dict(raws)
    signatures['observer_run.py']=raws['observer_run.py']+b'\ndef drift(self): self._core.prepare(archive=1, archive=2)\n'
    refuse('duplicate source API keyword',lambda:audit(signatures),ValueError)
    query_reads={n.slice.value for n in ast.walk(query) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=='result' and isinstance(n.slice,ast.Constant) and type(n.slice.value) is str}
    check('all five query reads bind real keys',query_reads==set(keys))
    check('literal sixty-second caller and helper budgets',budgets_match(query))
    for value in (59,61,None):
        mutant=copy.deepcopy(query)
        for call in ast.walk(mutant):
            if isinstance(call,ast.Call) and ast.unparse(call.func)=='self._core.owned_command':
                call.keywords=[k for k in call.keywords if k.arg!='seconds']+([] if value is None else [ast.keyword(arg='seconds',value=ast.Constant(value=value))])
        check('budget AST mutation '+str(value),not budgets_match(mutant))
    native_rows=[row for row in rows if row['caller']=='native_controller.py']
    check('actual native command caller bound',len(native_rows)==1 and native_rows[0]['expression']=='owned_command' and native_rows[0]['bind_refusal'] is None)
    historical=[]
    for call in ast.walk(ast.parse(source('check_native_controller.py'))):
        if isinstance(call,ast.Call) and ast.unparse(call.func)=='n.owned_command':
            try:signature(real).bind(*[None for unused in call.args],**{k.arg:None for k in call.keywords})
            except TypeError as error:historical.append(dict(file='check_native_controller.py',line=call.lineno,bind_refusal=str(error),passing=False))
    check('known historical missing custody callers remain unqualified',len(historical)==2 and all("'custody'" in row['bind_refusal'] for row in historical))
    runner=node(source('check_main_git_context.py'),'Runner.__call__');check('Runner exact source signature',signature(runner,True)==signature(real))
    forward=[n for n in ast.walk(runner) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='original_command']
    check('Runner forwards same private slot',len(forward)==1 and any(k.arg=='custody' and isinstance(k.value,ast.Name) and k.value.id=='custody' for k in forward[0].keywords) and runner.args.kwarg is None)
    for text in ('def f():\n return dict(x=1)\n return dict(x=2)\n','def f():\n return [1]\n'):
        refuse('nonliteral/multi-return schema '+str(len(CHECKS)),lambda text=text:result_keys(node(text,'f')),ValueError)
    sig=signature(real)
    for kwargs in ({'cwd':1,'environment':{}},{'cwd':1,'environment':{},'custody':{},'extra':1}):refuse('signature mutation '+str(len(CHECKS)),lambda kwargs=kwargs:sig.bind(1,2,3,**kwargs),TypeError)
    deadline=types.ModuleType('verified_deadline_source_model');exec(compile(raws['helper_command_deadline.py'],'source-only-deadline','exec',dont_inherit=True,optimize=0),deadline.__dict__)
    capture_model={'__file__':str(B/'command-producer-capture-model.py.txt')};exec(compile(source('command-producer-capture-model.py.txt'),capture_model['__file__'],'exec',dont_inherit=True,optimize=0),capture_model)
    direct=model(old,capture_model,deadline)
    refuse('old query actual callee signature fails',lambda:direct.context._query({'model':1},{}),TypeError)
    check('old missing custody never constructs owner',direct.events==['capture','close'])
    partial=old.replace(b'environment=environment,seconds=60)',b'environment=environment,custody={},seconds=60)',1)
    half=model(partial,capture_model,deadline);error=refuse('custody-only leaves old schema refused',lambda:half.context._query({'model':1},{}),half.ns['GitContextRefusal'])
    check('old schema precise refusal','different private Git command result' in str(error))
    raw=b'global\0file:/private-model/secret.cfg\0credential\nPRIVATE_MODEL_ONLY\0'
    for body in (b'',raw):
        m=model(raws['main_git_context.py'],capture_model,deadline,body=body)
        one=m.run();two=m.run()
        check('nominal repeated query '+str(len(CHECKS)),one[0]==two[0] and len(m.slots)==2 and m.slots[0] is not m.slots[1] and all(c.closes==1 and c.seal is not None for c in m.captures))
        check('result is fixed private projection '+str(len(CHECKS)),set(one[0])=={'facts','query','rows','origins','mapping'} and 'custody' not in one[0] and 'wait_completion' not in one[0])
    class Stage(str):pass
    class Stamp(int):pass
    class Pair(tuple):pass
    schema='a different private Git command result'
    custody_reason='unfinished private Git caller custody'
    completion_reason='an invalid private Git command completion'
    changed_reason='changed private Git command completion'
    mutations=[('missing completion',lambda v,c:v.pop('wait_completion'),schema,False),
        ('legacy extra result',lambda v,c:v.update(extra=1),schema,False),
        ('tuple list',lambda v,c:v.update(wait_completion=list(v['wait_completion'])),completion_reason,False),
        ('tuple bool',lambda v,c:v.update(wait_completion=(True,v['wait_completion'][1])),completion_reason,False),
        ('tuple short',lambda v,c:v.update(wait_completion=(v['wait_completion'][0],)),completion_reason,False),
        ('tuple long',lambda v,c:v.update(wait_completion=(*v['wait_completion'],1)),completion_reason,False),
        ('tuple float',lambda v,c:v.update(wait_completion=(float(v['wait_completion'][0]),v['wait_completion'][1])),completion_reason,False),
        ('tuple int subclass',lambda v,c:v.update(wait_completion=(Stamp(v['wait_completion'][0]),v['wait_completion'][1])),completion_reason,False),
        ('tuple subclass',lambda v,c:v.update(wait_completion=Pair(v['wait_completion'])),completion_reason,False),
        ('stale completion',lambda v,c:v.update(wait_completion=(v['wait_completion'][0],v['wait_completion'][1]+1)),changed_reason,False),
        ('stale manifest',lambda v,c:v['manifest']['processes'][0].update(terminal_ns=v['wait_completion'][1]+1),changed_reason,True),
        ('extra custody',lambda v,c:c.update(metadata_failed=True),custody_reason,False),
        ('missing stage',lambda v,c:c.pop('stage'),custody_reason,False),
        ('missing finalized',lambda v,c:c.pop('owner_finalized'),custody_reason,False),
        ('missing storage',lambda v,c:c.pop('owner_manifest_storage'),custody_reason,False),
        ('wrong stage',lambda v,c:c.update(stage='checking-capture'),custody_reason,False),
        ('stage subclass',lambda v,c:c.update(stage=Stage('returned')),custody_reason,False),
        ('unfinalized custody',lambda v,c:c.update(owner_finalized=False),custody_reason,False),
        ('truthy custody',lambda v,c:c.update(owner_finalized=1),custody_reason,False),
        ('copied storage',lambda v,c:c.update(owner_manifest_storage=copy.deepcopy(v['storage'])),custody_reason,False),
        ('owner incomplete',lambda v,c:v['manifest']['controller_owner'].update(finalization_complete=False),'unfinished private Git command ownership',True),
        ('dirty stderr',lambda v,c:v.update(stderr=b'PRIVATE_MODEL_ONLY'),'nonempty Git configuration stderr',False)]
    mutation_reports=[]
    for label,mutation,reason,sync in mutations:
        m=model(raws['main_git_context.py'],capture_model,deadline,mutate=mutation,sync_store=sync)
        refuse('query mutation '+label,m.run,m.ns['GitContextRefusal'])
        check('exact original query guard '+label,type(m.context._failure_pair[1]) is m.ns['GitContextRefusal'] and str(m.context._failure_pair[1])=='I refuse '+reason+'.')
        check('failed private context '+label,m.context._failed and m.captures[0].closes==1 and m.captures[0].seal is None)
        mutation_reports.append(dict(case=label,expected_primary='I refuse '+reason+'.',synchronized_publication=sync))
        refuse('failed context cannot continue '+label,m.run,m.ns['GitContextRefusal'])
    # I delete just the independent deadline guard in a source mutant. The
    # changed row/storage are coherent, so all retained guards then accept it.
    independent=next(n for n in query.body if isinstance(n,ast.Try)).body
    statement=next(n for n in independent if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='require' and any(isinstance(x,ast.Attribute) and isinstance(x.value,ast.Name) and x.value.id=='deadline' for x in ast.walk(n)))
    segment=ast.get_source_segment(raws['main_git_context.py'].decode(),statement)
    mutant=raws['main_git_context.py'].replace(('            '+segment+'\n').encode(),b'',1)
    check('unique independent deadline guard disabled',mutant!=raws['main_git_context.py'])
    change_row=next(item[1] for item in mutations if item[0]=='stale manifest')
    m=model(mutant,capture_model,deadline,mutate=change_row,sync_store=True);m.run()
    check('disabled independent deadline admits coherent stale-row countermodel',m.captures[0].seal is not None and not m.context._failed)
    malformed=raws['main_git_context.py'].replace(b'            custody={}\n',b'            custody=[]\n',1)
    m=model(malformed,capture_model,deadline)
    # I bypass the instrumentation's literal-dict assertion for this impossible
    # caller-source mutant; the real producer AST itself rejects the list.
    m.context._core.owned_command=m.native['owned_command']
    refuse('non-dict source-mutant custody rejected by producer',m.run,m.ns['GitContextRefusal'])
    check('non-dict source-mutant precise reason',str(m.context._failure_pair[1])=='I refuse a reused preparatory owner custody slot.' and m.events==['capture','close'])
    class DerivedModule(types.ModuleType):pass
    def derived(rows,core):
        module=DerivedModule('same-source-subclass');module.__dict__.update(deadline.__dict__);rows[-1]['module']=module;core.command_deadline=module
    def equal_source(rows,core):
        module=types.ModuleType('same-source-distinct');module.__dict__.update(deadline.__dict__);rows[-1]['module']=module
    def changed_core(rows,core):
        module=types.ModuleType('same-source-core');module.__dict__.update(deadline.__dict__);core.command_deadline=module
    for label,edit in (('missing',lambda rows,core:rows.pop()),('duplicate',lambda rows,core:rows.append(rows[-1])),('unexecuted',lambda rows,core:rows[-1].update(executed=False)),('foreign',lambda rows,core:rows[-1].update(module=types.ModuleType('foreign'))),('subclass',derived),('same-source-distinct',equal_source),('core-record-differ',changed_core)):
        m=model(raws['main_git_context.py'],capture_model,deadline,helper_records=edit)
        refuse('deadline record '+label,m.run,m.ns['GitContextRefusal'])
        check('deadline exact original guard '+label,str(m.context._failure_pair[1])=='I refuse a foreign or ambiguous private Git deadline helper.')
        check('deadline refuses before seal '+label,m.captures[0].seal is None and m.captures[0].closes==1)
    failure=OSError('PRIVATE_MODEL_ONLY');m=model(raws['main_git_context.py'],capture_model,deadline,command_error=failure)
    refuse('ordinary command refusal wrapped privately',m.run,m.ns['GitContextRefusal']);check('original private primary retained',m.context._failure_pair[1] is failure and m.captures[0].closes==1)
    for label,kwargs in (('interrupt',{'signal':True}),('unclosed',{'unclosed':True})):
        m=model(raws['main_git_context.py'],capture_model,deadline,**kwargs)
        error=refuse('strong command error '+label,m.run,BaseException)
        check('strong error not wrapped '+label,not isinstance(error,Exception) and m.context._failed and m.captures[0].closes==1)
    # I execute only the fixed method AST with fake stages, stopping at preparation.
    execute=node(raws['observer_run.py'],'FixedRun.execute');flow_ns={'require':command_require}
    exec(compile(ast.Module(body=[copy.deepcopy(execute)],type_ignores=[]),'source-only-fixed-flow','exec',dont_inherit=True,optimize=0),flow_ns)
    class PreparationReached(BaseException):pass
    flows=[]
    for label,qraw,mutation in (('original',old,None),('bad-completion',raws['main_git_context.py'],lambda v,c:v.pop('wait_completion')),('current',raws['main_git_context.py'],None)):
        m=model(qraw,capture_model,deadline,mutate=mutation);stages=[]
        class Git:
            def __init__(self,*args):m.run()
            def evidence(self):return {'modeled':True}
        def prepare(**kwargs):raise PreparationReached()
        m.context._core.prepare=prepare;m.context._core.admission=types.SimpleNamespace(ROOT=PurePosixPath('/model-source'))
        state=types.SimpleNamespace(_guard=lambda:None,_consumed=False,_preflight=lambda:None,_layout=lambda:None,
            _bundle=types.SimpleNamespace(load=lambda *a:types.SimpleNamespace(GitContext=Git)),_core=m.context._core,
            _git_projection=lambda value:value,_output=PurePosixPath('/model-output'),_root=PurePosixPath('/model-source'))
        def stage(name,action):stages.append(name);return action()
        state._stage=stage
        try:flow_ns['execute'](state,archive='synthetic',metadata={},job={})
        except PreparationReached:check('fixed flow reaches preparation '+label,label=='current')
        except m.ns['GitContextRefusal']:check('fixed flow refuses early '+label,label!='current')
        else:raise RuntimeError('I forbid a complete or native fixed run in this model.')
        expected=['manifest','layout','git-module','git-context']+(['git-evidence','prepare'] if label=='current' else [])
        check('no later fixed-flow action '+label,stages==expected);flows.append(dict(case=label,stages=stages))
    delta=json.loads(source('git-command-binding-source-delta.json'))
    for row in delta['files']:
        check('full source inverse '+row['file'],source(row['file'])==row['after'].encode() and source(row['before_archive'])==row['before'].encode() and sha(row['after'].encode())==row['after_sha256'] and sha(row['before'].encode())==row['before_sha256'])
    for row in delta['files']:
        preceding=ast.parse(row['before']);current=ast.parse(row['after'])
        if row['file']=='main_git_context.py':
            old_class=next(n for n in preceding.body if isinstance(n,ast.ClassDef) and n.name=='GitContext')
            new_class=next(n for n in current.body if isinstance(n,ast.ClassDef) and n.name=='GitContext')
            old_query=next(n for n in old_class.body if isinstance(n,ast.FunctionDef) and n.name=='_query')
            new_class.body=[copy.deepcopy(old_query) if isinstance(n,ast.FunctionDef) and n.name=='_query' else n for n in new_class.body]
        else:
            old_class=next(n for n in preceding.body if isinstance(n,ast.ClassDef) and n.name=='Runner')
            new_class=next(n for n in current.body if isinstance(n,ast.ClassDef) and n.name=='Runner')
            old_call=next(n for n in old_class.body if isinstance(n,ast.FunctionDef) and n.name=='__call__')
            new_class.body=[copy.deepcopy(old_call) if isinstance(n,ast.FunctionDef) and n.name=='__call__' else n for n in new_class.body]
        check('all other AST and assertions unchanged '+row['file'],ast.dump(preceding,include_attributes=False)==ast.dump(current,include_attributes=False))
    ns=dict(ast=ast,hashlib=hashlib,json=json)
    tree=ast.parse(raws['observer_bootstrap.py']);wanted={'require','sha','ast_pin','scan_python','BootstrapRefusal'}
    keep=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in wanted or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('STDLIB_IMPORTS','EXEC_NODES') for t in n.targets)]
    exec(compile(ast.Module(body=keep,type_ignores=[]),'source-only-current-scanner','exec',dont_inherit=True,optimize=0),ns)
    manifest=package(raws,ns)
    check('Puck unchanged',sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
    return dict(kind='current_Git_command_source_binding_controls',checks=len(CHECKS),passed=CHECKS,api_bindings=rows,original_refusals=failed,
        bound_count=len(rows),refused_count=0,per_file_counts={file:sum(row['caller']==file for row in rows) for file in ('observer_run.py','main_git_context.py','native_controller.py')},
        known_historical_refusals=historical,query_mutations=mutation_reports,open_findings=list(OPEN_FINDINGS),
        result_keys=keys,result_reads=result_reads,fixed_flow_models=flows,successor_manifest=manifest,scope='static-source-only',
        old_manifest_policy_unchanged_historical=True,observer_imported=False,native_execution=False,whole_main_approved=False,release_accepted=False)


if __name__=='__main__':print(json.dumps(main(),sort_keys=True,indent=2))
