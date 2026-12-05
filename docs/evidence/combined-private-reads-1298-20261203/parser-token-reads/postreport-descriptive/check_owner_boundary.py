"""I model owned boundaries; one disclosed tooling child checks stdlib APIs."""
import ast
import collections
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import re
import selectors
import signal
import subprocess
import sys
import threading
import types

B=Path(__file__).resolve().parent;R=B.parents[4];CHECKS=[];CASES=[]
REAL_EXEC=exec;REAL_COMPILE=compile

def check(name,value):
    if not value:raise RuntimeError('I fail my owner boundary model: '+name)
    CHECKS.append(name)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return(json.dumps(value,sort_keys=True,indent=2)+'\n').encode()
def raw(name,old=False):return(B/(('owner-boundary-before.'+name+'.txt')if old else name)).read_bytes()
def node(body,name):return next(n for n in body if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name==name)
def literal(source,name):
    n=next(n for n in ast.parse(source).body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==name for t in n.targets))
    return ast.literal_eval(n.value.args[0])if isinstance(n.value,ast.Call)else ast.literal_eval(n.value)
def definitions(source,names,ns):
    body=[n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name in names]
    check('selected exact source definitions '+','.join(sorted(names)),{n.name for n in body}==set(names))
    REAL_EXEC(REAL_COMPILE(ast.Module(body=body,type_ignores=[]),'<owned-boundary-source-model>','exec',optimize=0),ns)

class Fault(RuntimeError):pass
class DataStream:
    def __init__(self,closed=True):self.closed=closed
    def close(self):self.closed=True
class DataSelector:
    def __init__(self):self.closed=False
    def close(self):self.closed=True
    def get_map(self):return None if self.closed else {}

class Model:
    def __init__(self,old=False):
        self.old=old;self.audit_errors=[];self.max_registry=0;self.trace=[];self.events=[];self.created=[];self.fail=None;self.close_fail=False;self.exits=[];self.exit_returns=False;self.thread_count=1
        env=self;main=object()
        class Signals:
            SIGINT=signal.SIGINT;SIGTERM=signal.SIGTERM;SIGHUP=signal.SIGHUP;SIGCHLD=signal.SIGCHLD;SIGPIPE=signal.SIGPIPE;SIGUSR1=signal.SIGUSR1
            SIG_DFL=signal.SIG_DFL;SIG_IGN=signal.SIG_IGN;SIG_BLOCK=signal.SIG_BLOCK;default_int_handler=staticmethod(signal.default_int_handler)
            def __init__(self):
                self.handlers={s:self.SIG_DFL for s in(self.SIGINT,self.SIGTERM,self.SIGHUP,self.SIGCHLD,self.SIGPIPE,self.SIGUSR1)}
                self.handlers[self.SIGINT]=self.default_int_handler;self.handlers[self.SIGPIPE]=self.SIG_IGN;self.mask=set()
            def valid_signals(self):return set(self.handlers)
            def getsignal(self,n):return self.handlers[n]
            def signal(self,n,h):
                if getattr(h,'__name__',None)=='_receive':
                    env.events.append(dict(event='install-model-handler',registered=any(p is h.__self__ for p in env.owner.__dict__.get('_STAGE_OWNERS',[]))))
                self.handlers[n]=h
            def pthread_sigmask(self,operation,mask):check('mask audit never changes fake mask',operation==self.SIG_BLOCK and mask==[]);return set(self.mask)
        self.signal=Signals()
        self.owner=types.ModuleType('verified_owner_source_model')
        self.io=types.ModuleType('verified_io_source_model')
        self.io.require=lambda value,message:check(message,value)
        self.io.capture=types.SimpleNamespace(now_ns=lambda:100,CaptureIncompleteError=RuntimeError)
        class Pump:
            def __init__(self,directory,**kwargs):
                env.created.append(self);env.events.append(dict(event='base-init',registered=any(p is self for p in env.owner.__dict__.get('_STAGE_OWNERS',[]))))
                env.max_registry=max(env.max_registry,len(env.owner.__dict__.get('_STAGE_OWNERS',[])))
                for phase in('SIGCHLD-check','SIGCHLD-write','memory-limit','mkdir','selector'):
                    if env.fail==phase:raise Fault('constructor '+phase)
                self.directory=PurePosixPath(directory);self.selector=DataSelector()
                if env.fail=='assignment':raise Fault('constructor assignment')
                self.children={};self.ticks=[];self.memory_limit=kwargs.get('memory_limit',4*1024**2)
            def spawn(self,label,argv,*,cwd,env,**kwargs):
                streams={n:DataStream()for n in('stdout','stderr')};process=types.SimpleNamespace(returncode=0,stdin=None,**streams)
                channels={n:dict(end='eof',retained_bytes=0,total_bytes=0,eof_processing_complete_ns=109)for n in streams}
                row=dict(label=label,argv=list(argv),cwd=str(cwd),process=process,pid=101,spawn_start_ns=100,spawn_returned_ns=101,terminal_ns=110,returncode=0,
                    buffers={n:bytearray()for n in streams},channels=channels,outputs={n:DataStream()for n in streams},callback_errors=[],forced_actions=[],io_errors=[],setup_error=None,exit_notice=None)
                self.children[label]=row;self.ticks=[100,110];return row
            def wait_until(self,*args):return True
            def capture_complete(self,label):return True
            def done(self,label):return True
            def close(self,**kwargs):
                if env.close_fail:raise Fault('base close failure')
                self.selector.close();rows=[]
                for row in self.children.values():
                    value={k:copy.deepcopy(row[k])for k in('label','argv','cwd','pid','spawn_start_ns','spawn_returned_ns','terminal_ns','returncode','channels','callback_errors','forced_actions','io_errors','setup_error')}
                    value.update(capture_complete=True,files={n:dict(path=str(self.directory/(row['label']+'.'+n)),bytes=0,sha256=sha(b''))for n in('stdout','stderr')});rows.append(value)
                return dict(processes=rows,ticks=list(self.ticks),acceptance=False,descriptive_only=True)
        self.io.capture.Pump=Pump
        def publish(value,path,storage,**kwargs):storage.update(path=str(path),bytes=1024,sha256='a'*64,published=True,error=None,temporary_removed=True,nlink=1,device=1,inode=1,temporary_path='/model/.owned-capture-data')
        self.publication=types.SimpleNamespace(publish=publish,readback=lambda *args,**kwargs:None)
        ns=self.owner.__dict__;ns.update(contextlib=contextlib,copy=copy,hashlib=hashlib,io=self.io,publication=self.publication,signal=self.signal,Path=PurePosixPath,
            threading=types.SimpleNamespace(current_thread=lambda:main,main_thread=lambda:main,active_count=lambda:self.thread_count))
        names={'ControllerInterrupted','UnclosedOwnership','OwnedPump'}
        if not old:
            ns.update(_STAGE_OWNERS=[],MAX_STAGE_OWNERS=2);names|={'_owner_boundary_require','_register_owner','verify_owner_boundary'}
        definitions(raw('controller_owner.py',old),names,ns);self.cls=ns['OwnedPump'];self.io._OWNER_TYPE=self.cls
        self.core=types.ModuleType('verified_core_source_model');self.core.owner=self.owner
        def exit_model(code):
            self.trace.append('exit');self.exits.append(code)
            if not self.exit_returns:raise Fault('modeled exit failed')
        bs=dict(__name__='verified_bootstrap_source_model',types=types,ast=ast,json=json,hashlib=hashlib,MAX_ERRORS=256,MAX_ERROR_EDGES=1024,FATAL_EXIT=70,ENTRY='native_controller.py',os=types.SimpleNamespace(_exit=exit_model))
        names={'BootstrapRefusal','FatalBoundaryFailure','VerifiedBundle','require','fatal_match','hard_exit','call_owned_stage'}
        if not old:names.add('_ownership_boundary')
        definitions(raw('observer_bootstrap.py',old),names,bs);self.bs=bs
        self.bundle=bs['VerifiedBundle']('/model','/model/manifest','f'*64)
        self.bundle._modules.extend([self.record('controller_owner.py',self.owner),self.record('native_controller.py',self.core)])
        self.bundle.require_active=lambda:self.trace.append('active');self.bundle.verify_disk=lambda:self.trace.append('disk')
        actual_match=bs['fatal_match']
        def match(*args):self.trace.append('classify');return actual_match(*args)
        bs['fatal_match']=match
        if not old:
            actual_audit=self.bundle.owner_boundary
            def audit():
                self.trace.append('audit')
                try:return actual_audit()
                except BaseException as error:self.audit_errors.append(error);raise
            self.bundle.owner_boundary=audit
    def record(self,file,module,executed=True):return dict(file=file,module=module,alias=module.__name__,executed=executed)
    def pump(self):return self.cls(PurePosixPath('/model/capture'))
    def closed(self):
        pump=self.pump();pump.close();return pump
    def stage(self,action):
        def observed():self.trace.append('action');return action()
        return self.bs['call_owned_stage'](self.bundle,observed)
    def command(self,directory='/model/command'):
        ns=dict(__name__='source_command_model',Path=PurePosixPath,owner=self.owner,require=lambda v,m:check(m,v),NS=10**9,
            capture_policy=types.SimpleNamespace(MAX_STREAM=8*1024**2,MAX_MANIFEST=32*1024**2,MAX_TICKS=131072),
            command_deadline=types.SimpleNamespace(verify=lambda *args:(60000000100,110)),publication=self.publication,
            sha=sha,io=types.SimpleNamespace(check_owner_manifest=lambda *a,**k:None),
            product=types.SimpleNamespace(finish_owned=lambda pump,parent,packet:pump.close(manifest_path=packet['manifest_path'])) )
        definitions(raw('native_controller.py',self.old),{'owned_command'},ns)
        self.custody={};return ns['owned_command'](directory,'command',['unexecuted-model-command'],cwd=PurePosixPath('/model'),environment={},custody=self.custody)

def fatal(env,label,action,primary=None,reason=None,classification=None,reason_type=None,reason_contains=None):
    action_errors=[]
    def observed():
        try:return action()
        except BaseException as error:action_errors.append(error);raise
    try:env.stage(observed)
    except env.bs['FatalBoundaryFailure']as error:
        check(label+' one fatal exit',env.exits==[70]and env.bundle._fatal is True)
        check(label+' record identity',error.record is env.bundle._fatal_record and(primary is None or error.primary is primary))
        if env.audit_errors:
            audit=env.audit_errors[-1]
            check(label+' exact audit classification',error.record['classification']is audit)
            # The action-error audit preserves the exact exception just
            # observed. A nested FatalBoundaryFailure retains its inner audit
            # primary: the outer stage only rethrows its permanent latch.
            raised=action_errors[-1]if action_errors and not isinstance(action_errors[-1],env.bs['FatalBoundaryFailure'])else None
            expected=primary if primary is not None else(raised if raised is not None else audit)
            check(label+' exact audit/action primary',error.primary is expected)
            if raised is not None:check(label+' distinct action/audit objects',error.primary is raised and error.primary is not audit)
        if classification is not None:check(label+' supplied classification identity',error.record['classification']is classification)
        if reason is not None:check(label+' audit reason',str(error.record['classification'])==reason)
        if reason_type is not None:check(label+' audit exception type',type(error.record['classification'])is reason_type)
        if reason_contains is not None:check(label+' stable audit token',reason_contains in str(error.record['classification']))
        before=len(env.exits);ran=[]
        try:env.stage(lambda:ran.append(True))
        except env.bs['FatalBoundaryFailure']:pass
        else:raise RuntimeError('I lost my fatal latch.')
        check(label+' permanent latch',len(env.exits)==before and ran==[])
        CASES.append(dict(name=label,exit_count=len(env.exits),fatal=True,classification=(dict(type=reason_type.__name__,token=reason_contains)if reason_type is not None else(None if error.record['classification']is None else str(error.record['classification'])))))
        return error
    raise RuntimeError('I accepted unsafe owned stage '+label)

def ordinary(env,label,action,primary):
    try:env.stage(action)
    except BaseException as error:check(label+' exact primary',error is primary and not env.exits)
    else:raise RuntimeError('I missed ordinary source failure '+label)
    CASES.append(dict(name=label,exit_count=0,fatal=False))

def fail(error):raise error

def basics():
    env=Model();check('empty closed stage retains result',env.stage(lambda:42)==42)
    env=Model();check('closed stage accepts',env.stage(lambda:(env.closed(),42)[1])==42 and env.owner._STAGE_OWNERS==[])
    for kind in('ordinary','interrupt'):
        env=Model();primary=Fault('ordinary action')if kind=='ordinary'else env.owner.ControllerInterrupted(2)
        def action():env.closed();raise primary
        ordinary(env,'closed '+kind,action,primary);check('closed error prunes '+kind,env.owner._STAGE_OWNERS==[])
    for path in('pre','normal','error'):
        env=Model();primary=Fault('original action')
        if path=='pre':env.pump()
        def action():
            env.pump()
            if path=='error':raise primary
            return 42
        fatal(env,'open owner '+path,action,primary if path=='error'else None,'I refuse my standalone owner boundary: an unclosed owner.')
        expected={'pre':['audit','exit'],'normal':['audit','active','disk','action','disk','audit','exit'],'error':['audit','active','disk','action','classify','audit','exit']}[path]
        check('exact stage trace '+path,env.trace==expected)
    for returned in(False,True):
        env=Model();env.exit_returns=returned
        fatal(env,'exit returned '+str(returned),lambda:env.pump(),reason='I refuse my standalone owner boundary: an unclosed owner.')
    env=Model()
    def nested():return env.stage(lambda:env.pump())
    fatal(env,'nested latch',nested,reason='I refuse my standalone owner boundary: an unclosed owner.')
    for old in(False,True):
        env=Model(old);pump=env.pump();primary=Fault('unrelated ordinary action')
        if old:
            ordinary(env,'old ordinary leak countermodel',lambda:fail(primary),primary);check('old leak owner is open',pump._owner_closed is False)
        else:fatal(env,'new pre-existing owner',lambda:None,reason='I refuse my standalone owner boundary: an unclosed owner.')
    env=Model();env.bundle._modules=[]
    check('no owner before controller is allowed',env.stage(lambda:1)==1)
    def load_controller():env.bundle._modules.extend([env.record('controller_owner.py',env.owner),env.record('native_controller.py',env.core)]);return 2
    check('load-controller binds after action',env.stage(load_controller)==2 and env.bundle._owner_binding[0]is env.owner)
    for mode in('owner-only','core-only','partial','duplicate','missing-after-bind','registry','class','function','io-type','binding-arity'):
        env=Model();env.stage(lambda:None);primary=Fault('original module action')
        if mode=='owner-only':env.bundle._modules=[env.record('controller_owner.py',env.owner)]
        elif mode=='core-only':env.bundle._modules=[env.record('native_controller.py',env.core)]
        elif mode=='partial':env.bundle._modules[0]['executed']=False
        elif mode=='duplicate':env.bundle._modules.append(env.record('controller_owner.py',env.owner))
        elif mode=='missing-after-bind':env.bundle._modules=[]
        elif mode=='registry':env.owner._STAGE_OWNERS=[]
        elif mode=='class':env.owner.OwnedPump=type('Other',(),{})
        elif mode=='function':
            REAL_EXEC(REAL_COMPILE('def verify_owner_boundary(): pass','<replacement-model-audit>','exec'),env.owner.__dict__)
        elif mode=='io-type':env.io._OWNER_TYPE=object
        else:env.bundle._owner_binding=()
        # Binding corruption is discovered at the PRE audit; action cannot run.
        messages={**{key:'missing, partial or ambiguous owner/controller binding'for key in('owner-only','core-only','partial','duplicate','missing-after-bind')},
            **{key:'a malformed verified owner boundary'for key in('class','io-type')},**{key:'a replaced verified owner boundary'for key in('registry','function','binding-arity')}}
        fatal(env,'binding '+mode,lambda:fail(primary),reason='I refuse '+messages[mode]+'.')
        check('binding refuses before action '+mode,env.trace[-2:]==['audit','exit'])
    for mode in('none','owner-only','core-only','both-complete','both-open'):
        env=Model();env.bundle._modules=[];primary=ImportError('model import failure')
        def action():
            if mode in('owner-only','both-complete','both-open'):env.bundle._modules.append(env.record('controller_owner.py',env.owner))
            if mode in('core-only','both-complete','both-open'):env.bundle._modules.append(env.record('native_controller.py',env.core))
            if mode=='both-open':env.pump()
            raise primary
        if mode in('none','both-complete'):ordinary(env,'import '+mode,action,primary)
        else:fatal(env,'import '+mode,action,primary,('I refuse my standalone owner boundary: an unclosed owner.'if mode=='both-open'else'I refuse missing, partial or ambiguous owner/controller binding.'))

def resources():
    def row():return dict(process=types.SimpleNamespace(returncode=0,stdin=None,stdout=DataStream(),stderr=DataStream()),outputs={'stdout':DataStream(),'stderr':DataStream()},setup_error=None,exit_notice=None)
    for label in('reaped','forensic-missing-clock','abandoned-reaped','partial-setup-reaped','no-process-setup-failed'):
        env=Model();pump=env.closed();value=row()
        if label=='no-process-setup-failed':value.update(process=None,setup_error='model setup failure')
        if label=='partial-setup-reaped':value['setup_error']='partial setup model'
        if label=='abandoned-reaped':value['end']='capture_abandoned'
        pump.children['data-row']=value
        check('closed cached API row '+label,env.stage(lambda:42)==42 and not env.owner._STAGE_OWNERS)
    mutations=[
        ('reserved row',lambda e,p,r:r.update(process=None),'an ambiguous reserved child'),
        ('no-process open output',lambda e,p,r:(r.update(process=None,setup_error='failed'),setattr(r['outputs']['stdout'],'closed',False)),'an open retained output'),
        ('unreaped abandoned',lambda e,p,r:setattr(r['process'],'returncode',None),'an unreaped process'),
        ('bool returncode',lambda e,p,r:setattr(r['process'],'returncode',True),'an unreaped process'),
        ('open stdout',lambda e,p,r:setattr(r['process'].stdout,'closed',False),'an open process stream'),
        ('open stdin',lambda e,p,r:setattr(r['process'],'stdin',DataStream(False)),'an open process stream'),
        ('open output',lambda e,p,r:setattr(r['outputs']['stdout'],'closed',False),'an open retained output'),
        ('open notice',lambda e,p,r:r.update(exit_notice=types.SimpleNamespace(closed=False,queue=None)),'an open exit notice'),
        ('notice hides open queue',lambda e,p,r:r.update(exit_notice=types.SimpleNamespace(closed=True,queue=types.SimpleNamespace(closed=False))),'an open exit queue'),
        ('open selector',lambda e,p,r:setattr(p.selector,'closed',False),'an open selector'),
        ('installed handlers',lambda e,p,r:setattr(p,'_installed',[2]),'unrestored owner handlers'),
        ('mask changed',lambda e,p,r:e.signal.mask.add(e.signal.SIGINT),'a changed standalone signal mask'),
        ('default changed',lambda e,p,r:e.signal.handlers.update({e.signal.SIGTERM:e.signal.SIG_IGN}),'changed standalone cancellation defaults'),
        ('foreign handler',lambda e,p,r:e.signal.handlers.update({e.signal.SIGUSR1:lambda *a:None}),'a foreign signal disposition'),
        ('worker thread',lambda e,p,r:setattr(e,'thread_count',2),'a changed standalone thread context'),
        ('duplicate registry',lambda e,p,r:e.owner._STAGE_OWNERS.append(p),'duplicate registered owners')]
    for label,mutate,reason in mutations:
        env=Model();pump=env.closed();r=row();pump.children['row']=r;mutate(env,pump,r)
        fatal(env,'cached '+label,lambda:None,reason='I refuse my standalone owner boundary: '+reason+'.')
        check('refusal does not prune '+label,bool(env.owner._STAGE_OWNERS))
    env=Model();env.close_fail=True
    def action():
        pump=env.pump()
        try:pump.close()
        except Fault:pass
        check('misleading closed flag countermodel exists',pump._owner_closed is True and pump.selector.get_map()is not None)
    fatal(env,'misleading closed flag',action,reason='I refuse my standalone owner boundary: an open selector.')
    for label,mutate in (
        ('foreign class',lambda e,p:e.owner._STAGE_OWNERS.__setitem__(0,object())),
        ('subclass',lambda e,p:e.owner._STAGE_OWNERS.__setitem__(0,object.__new__(type('Derived',(e.cls,),{})))),
        ('missing selector',lambda e,p:delattr(p,'selector')),
        ('missing stream attribute',lambda e,p:p.children.update(row=dict(process=types.SimpleNamespace(returncode=0),outputs={}))),
        ('malformed children',lambda e,p:setattr(p,'children',[])),
        ('malformed row',lambda e,p:p.children.update(row=[])),
        ('malformed outputs',lambda e,p:p.children.update(row=dict(process=None,setup_error='failed',outputs=[])))):
        env=Model();pump=env.closed();mutate(env,pump)
        reasons={'foreign class':'I refuse my standalone owner boundary: a foreign owner class.',
            'subclass':'I refuse my standalone owner boundary: a foreign owner class.', 'missing selector':(KeyError,'selector'),
            'missing stream attribute':(AttributeError,'stdin'),
            'malformed children':'I refuse my standalone owner boundary: malformed cached children.',
            'malformed row':'I refuse my standalone owner boundary: a malformed cached row.',
            'malformed outputs':'I refuse my standalone owner boundary: a malformed cached row.'}
        expected=reasons[label]
        if type(expected)is tuple:fatal(env,'unknown resource '+label,lambda:None,reason_type=expected[0],reason_contains=expected[1])
        else:fatal(env,'unknown resource '+label,lambda:None,reason=expected)
    env=Model(True)
    check('old normal-return leak countermodel',env.stage(lambda:(env.pump(),42)[1])==42 and env.created[-1]._owner_closed is False and not env.exits)
    env=Model();env.bs['_ownership_boundary']=lambda *args:None
    check('disabling only new audit admits open normal return',env.stage(lambda:(env.pump(),42)[1])==42 and not env.exits)
    check('disabled audit retained unclosed source owner',env.created[-1]._owner_closed is False)
    env=Model();primary=Fault('original fatal owner');holder={}
    def action():
        pump=env.pump();holder['fatal']=env.owner.UnclosedOwnership(pump,primary);raise holder['fatal']
    result=fatal(env,'existing fatal graph',action)
    check('existing fatal match identity unchanged',result.record['error']is holder['fatal']and result.record['matched']is holder['fatal']and result.record['classification']is None)
    env=Model();primary=Fault('classification primary');classification=Fault('classification failed')
    env.bs['fatal_match']=lambda *args:fail(classification)
    result=fatal(env,'classification failure',lambda:fail(primary),primary,classification=classification)
    check('classification failure identity unchanged',result.record['classification']is classification and result.record['matched']is None)


def raising_audits():
    for position in('pre','normal','error'):
        for kind in('KeyboardInterrupt','ControllerInterrupted'):
            env=Model();primary=Fault('action before audit interruption')
            audit=KeyboardInterrupt('audit interrupted')if kind=='KeyboardInterrupt'else env.owner.ControllerInterrupted(2)
            original=env.bundle.owner_boundary;count=[0]
            def injected():
                count[0]+=1
                if count[0]==(1 if position=='pre'else 2):
                    env.trace.append('audit');env.audit_errors.append(audit);raise audit
                return original()
            env.bundle.owner_boundary=injected
            def action():
                if position=='error':raise primary
                return 42
            result=fatal(env,'interrupted audit '+position+' '+kind,action,primary if position=='error'else None,classification=audit)
            check('interrupted audit exact primary '+position+' '+kind,result.primary is(primary if position=='error'else audit))
    for kind in('selector','stream','notice','queue'):
        env=Model();pump=env.closed();raised=Fault('raising resource '+kind)
        class Raising:
            def get_map(self):raise raised
            @property
            def closed(self):raise raised
            @property
            def queue(self):raise raised
        row=dict(process=None,setup_error='model setup failure',outputs={},exit_notice=None)
        if kind=='selector':pump.selector=Raising()
        elif kind=='stream':row['outputs']['stdout']=Raising()
        elif kind=='notice':row['exit_notice']=Raising()
        else:
            class Notice:
                closed=True
                @property
                def queue(self):raise raised
            row['exit_notice']=Notice()
        pump.children['raising-state']=row
        fatal(env,'raising API '+kind,lambda:None,reason='raising resource '+kind,classification=raised)


def command_models():
    env=Model()
    def batch():
        for index in range(10):
            result=env.command('/model/command'+str(index))
            check('command checkpoint prunes within one stage '+str(index),env.owner._STAGE_OWNERS==[]and env.custody['stage']=='returned')
            check('current command exact result/custody '+str(index),set(result)=={'stdout','stderr','manifest','storage','wait_completion'}and env.custody['owner_manifest_storage']is result['storage'])
        return 10
    check('ten command batch returns',env.stage(batch)==10)
    check('registry visible before all modeled acquisition',all(r['registered']for r in env.events if r['event']in('install-model-handler','base-init')))
    check('ten sequential commands retain at most one registered owner',env.max_registry==1)
    for phase in('SIGCHLD-check','SIGCHLD-write','memory-limit','mkdir','selector','assignment'):
        old=Model(True);old.fail=phase
        try:old.command()
        except Fault as primary:ordinary_old=primary
        else:raise RuntimeError('I missed old constructor failure.')
        env=Model();env.fail=phase
        result=fatal(env,'registered constructor '+phase,lambda:env.command(),reason='I refuse my standalone owner boundary: an unclosed owner.')
        check('constructor primary/custody preserved '+phase,type(result.primary)is type(ordinary_old)and str(result.primary)==str(ordinary_old)and env.custody==old.custody)
        check('construction failed fields '+phase,env.custody['stage']=='constructing-owner'and env.custody['construction_failed']is True and env.custody['construction_metadata_present']is True)
    env=Model();env.closed();env.closed();before=len(env.created)
    try:env.pump()
    except RuntimeError as error:check('cap refuses before acquisition',str(error)=='I refuse my standalone owner boundary: too many unacknowledged owners.'and len(env.created)==before)
    else:raise RuntimeError('I missed owner cap.')
    check('closed cap entries prune safely',env.stage(lambda:42)==42 and env.owner._STAGE_OWNERS==[])
    env=Model();holder={}
    def capped_action():
        env.closed();env.closed()
        try:env.pump()
        except RuntimeError as error:holder['primary']=error;raise
    try:env.stage(capped_action)
    except RuntimeError as error:
        check('stage cap exact primary/no exit',error is holder['primary']and not env.exits and str(error)=='I refuse my standalone owner boundary: too many unacknowledged owners.')
        check('stage cap refusal before acquisition',len(env.created)==2 and env.owner._STAGE_OWNERS==[])
        check('stage cap ordinary trace',env.trace==['audit','active','disk','action','classify','audit'])
        CASES.append(dict(name='stage cap ordinary',exit_count=0,fatal=False))
    else:raise RuntimeError('I missed stage-level cap refusal.')
    env=Model();env.fail='mkdir'
    def action():
        try:env.command('/model/first')
        except Fault:pass
        check('caught constructor custody remains failed',env.custody['construction_failed']is True)
        env.fail=None;env.command('/model/second')
    fatal(env,'caught constructor then command',action,reason='I refuse my standalone owner boundary: an unclosed owner.')
    env=Model();pump=env.closed();other=env.cls.__new__(env.cls);other._owner_closed=False;env.owner._STAGE_OWNERS.append(other)
    try:env.owner.verify_owner_boundary()
    except RuntimeError as error:check('checkpoint refuses any other open owner',str(error)=='I refuse my standalone owner boundary: an unclosed owner.'and len(env.owner._STAGE_OWNERS)==2)
    else:raise RuntimeError('I pruned only one owner.')

def preamble_models():
    names=('live_fixture_control','identity_fixture_control','alarm_fixture_control','forced_fixture_control','held_writer_control','capture_product')
    for name in names:
        file='product_controller.py'if name=='capture_product'else'native_controller.py'
        for old in(False,True):
            env=Model(old);source=raw(file,old);fn=node(ast.parse(source).body,name)
            pump=next(n for n in fn.body if isinstance(n,ast.Assign)and isinstance(n.value,ast.Call)and ast.unparse(n.value.func)in('owner.OwnedPump','make_owner'))
            anchor=next(n for n in fn.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==('state'if name=='capture_product'else'data')for t in n.targets))
            fault=Fault('preamble allocation model '+name)
            body=[]
            for n in fn.body:
                if n is anchor:body.append(ast.Expr(ast.Call(func=ast.Name(id='inject',ctx=ast.Load()),args=[],keywords=[])))
                if n is anchor or n is pump:body.append(copy.deepcopy(n))
            ns=dict(owner=env.owner,make_owner=env.cls,output=PurePosixPath('/model'),observer=PurePosixPath('/model'),inject=lambda:fail(fault))
            code=REAL_COMPILE(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),'<exact-source-preamble-slice-model>','exec')
            ordinary(env,('old'if old else'new')+' preamble '+name,lambda:REAL_EXEC(code,ns),fault)
            check('preamble allocation before owner '+name+' '+str(old),len(env.created)==(1 if old else 0))
            if old:check('old preamble leaves owner open '+name,env.created[0]._owner_closed is False)
        # The irreducible constructor-to-try aperture must be fatal under tracking.
        env=Model();fault=Fault('after pump assignment '+name)
        def after_pump():env.pump();raise fault
        fatal(env,'after pump '+name,after_pump,fault,'I refuse my standalone owner boundary: an unclosed owner.')
    for name,report in(('live_fixture_control','ReportFile'),('alarm_fixture_control','NegativeReportFile')):
        for old in(False,True):
            env=Model(old);fn=node(ast.parse(raw('native_controller.py',old)).body,name);fault=Fault('report allocation '+name)
            def report_fault(*args):raise fault
            statements=[n for n in fn.body if isinstance(n,ast.Assign)and isinstance(n.value,ast.Call)and ast.unparse(n.value.func)in('owner.OwnedPump','files.'+report)]
            ns=dict(owner=env.owner,files=types.SimpleNamespace(**{report:report_fault}),product=types.SimpleNamespace(reports=types.SimpleNamespace(MAX_REPORT=1024)),output=PurePosixPath('/model'))
            code=REAL_COMPILE(ast.Module(body=copy.deepcopy(statements),type_ignores=[]),'<report-source-order-model>','exec')
            ordinary(env,('old'if old else'new')+' report '+name,lambda:REAL_EXEC(code,ns),fault)
            check('report order witness '+name+' '+str(old),len(env.created)==(1 if old else 0))

def stdlib_probe():
    # This is the one disclosed real tooling child; it imports no target code.
    selector=selectors.DefaultSelector();check('real selector initially open',selector.get_map()is not None);selector.close()
    check('real selector close API',selector.get_map()is None)
    argv=[sys.executable,'-I','-S','-B']+(['-O']if sys.flags.optimize else[])+['-c','import sys; sys.stdout.buffer.write(b"api\\n"); sys.stderr.buffer.write(b"err\\n")']
    process=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        try:out,err=process.communicate(input=b'',timeout=5)
        except subprocess.TimeoutExpired:
            process.kill();process.communicate(timeout=5);raise
        check('real tooling child exact closed API',process.returncode==0 and out==b'api\n'and err==b'err\n'and all(getattr(process,k).closed for k in('stdin','stdout','stderr')))
        env=Model();pump=env.closed();pump.selector=selector
        output=io.BytesIO();output.close()
        read_fd,write_fd=os.pipe();reader=None;writer=None
        try:
            reader=os.fdopen(read_fd,'rb',buffering=0);read_fd=None
            writer=os.fdopen(write_fd,'wb',buffering=0);write_fd=None
            reader.close();writer.close();check('real retained-file API reports closed',reader.closed is True and writer.closed is True)
        finally:
            if reader is not None:reader.close()
            if writer is not None:writer.close()
            if read_fd is not None:os.close(read_fd)
            if write_fd is not None:os.close(write_fd)
        pump.children['tooling-api-only']=dict(process=process,outputs={'stdout':writer},exit_notice=None,setup_error=None)
        check('source audit accepts real completed stdlib API objects',env.stage(lambda:42)==42)
    finally:
        for stream in(process.stdin,process.stdout,process.stderr):stream.close()
    return dict(argv=argv,returncode=process.returncode,stdout_bytes=len(out),stderr_bytes=len(err),selector_map_after_close=None,streams_closed=True,tooling_python_children=1,kqueue_native_verified=False,actual_target_imports=False)

def source_checks():
    delta=json.loads((B/'owner-boundary-source-delta.json').read_bytes())
    for name,row in delta['files'].items():
        for phase,body in(('before',raw(name,True)),('after',raw(name))):check('exact source delta '+name+' '+phase,body.decode()==row[phase]and sha(body)==row[phase+'_sha256'])
    before=ast.parse(raw('controller_owner.py',True));after=ast.parse(raw('controller_owner.py'))
    mutations=[]
    for fn in [n for n in after.body if isinstance(n,ast.FunctionDef)]:
        for call in ast.walk(fn):
            if isinstance(call,ast.Call)and isinstance(call.func,ast.Attribute)and isinstance(call.func.value,ast.Name)and call.func.value.id=='_STAGE_OWNERS':mutations.append((fn.name,call.func.attr))
    check('only registration and successful audit mutate owner registry',mutations==[('_register_owner','append'),('verify_owner_boundary','clear')])
    a=node(before.body,'OwnedPump');z=node(after.body,'OwnedPump')
    zctor=node(z.body,'__init__');reg=[n for n in zctor.body if isinstance(n,ast.Expr)and isinstance(n.value,ast.Call)and ast.unparse(n.value.func)=='_register_owner']
    check('one registration before resource try',len(reg)==1 and zctor.body.index(reg[0])+1==next(i for i,n in enumerate(zctor.body)if isinstance(n,ast.Try)))
    zctor.body.remove(reg[0]);check('all original owner class methods unchanged',ast.dump(a,include_attributes=False)==ast.dump(z,include_attributes=False))
    additions={'_owner_boundary_require','_register_owner','verify_owner_boundary'}
    after.body=[n for n in after.body if not(isinstance(n,ast.FunctionDef)and n.name in additions)and not(isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id in('MAX_STAGE_OWNERS','_STAGE_OWNERS')for t in n.targets))]
    check('exact owner AST inverse',ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False))
    for name in('hard_exit','fatal_match'):
        check('unchanged fatal contract '+name,ast.dump(node(ast.parse(raw('observer_bootstrap.py',True)).body,name),include_attributes=False)==ast.dump(node(ast.parse(raw('observer_bootstrap.py')).body,name),include_attributes=False))
    controls={'native_controller.py':('live_fixture_control','identity_fixture_control','alarm_fixture_control','forced_fixture_control','held_writer_control'),'product_controller.py':('capture_product',)}
    for file,names in controls.items():
        old=ast.parse(raw(file,True));new=ast.parse(raw(file))
        for name in names:
            a=node(old.body,name);z=node(new.body,name)
            def pump(fn):return next(n for n in fn.body if isinstance(n,ast.Assign)and isinstance(n.value,ast.Call)and ast.unparse(n.value.func)in('owner.OwnedPump','make_owner'))
            oldpump,newpump=pump(a),pump(z);check('same pump arguments '+name,ast.dump(oldpump,include_attributes=False)==ast.dump(newpump,include_attributes=False))
            check('pump immediately before guarded try '+name,isinstance(z.body[z.body.index(newpump)+1],ast.Try))
            # Local function bodies are deferred; decorators, defaults and
            # annotations are evaluated now and must not touch an owner.
            eager=[]
            for statement in z.body[:z.body.index(newpump)]:
                if isinstance(statement,ast.FunctionDef):
                    eager.extend(statement.decorator_list+statement.args.defaults+[v for v in statement.args.kw_defaults if v is not None])
                    eager.extend(a.annotation for a in statement.args.posonlyargs+statement.args.args+statement.args.kwonlyargs if a.annotation is not None)
                    if statement.returns is not None:eager.append(statement.returns)
                else:eager.append(statement)
            check('no eager pump access before ownership '+name,not any(isinstance(n,ast.Name)and isinstance(n.ctx,ast.Load)and n.id=='pump' for e in eager for n in ast.walk(e)))
            # All non-pump statements, including every assertion/guarded body,
            # retain their complete AST and relative order.
            a.body.remove(oldpump);z.body.remove(newpump)
            check('all other control/product AST unchanged '+name,ast.dump(a,include_attributes=False)==ast.dump(z,include_attributes=False))
        if file=='native_controller.py':
            fn=node(new.body,'owned_command');calls=[n for n in fn.body if isinstance(n,ast.Expr)and isinstance(n.value,ast.Call)and ast.unparse(n.value.func)=='owner.verify_owner_boundary']
            check('one command checkpoint before returned custody',len(calls)==1 and fn.body.index(calls[0])==len(fn.body)-3)
            fn.body.remove(calls[0])
            check('all old command code/limits unchanged',ast.dump(node(old.body,'owned_command'),include_attributes=False)==ast.dump(fn,include_attributes=False))
        # Reinsert old pump at its exact old index for a whole-file inverse.
        for name in names:
            oldfn=node(ast.parse(raw(file,True)).body,name);newfn=node(new.body,name)
            oldpump=next(n for n in oldfn.body if isinstance(n,ast.Assign)and isinstance(n.value,ast.Call)and ast.unparse(n.value.func)in('owner.OwnedPump','make_owner'))
            newfn.body.insert(oldfn.body.index(oldpump),copy.deepcopy(oldpump))
        check('whole file exact preamble/checkpoint inverse '+file,ast.dump(ast.parse(raw(file,True)),include_attributes=False)==ast.dump(new,include_attributes=False))
    reports=ast.parse((B/'observer_file.py').read_bytes())
    for name in('ReportFile','NegativeReportFile'):
        ctor=node(node(reports.body,name).body,'__init__');expressions=[ast.unparse(n.func)for n in ast.walk(ctor)if isinstance(n,ast.Call)]
        check('report constructor has no FD/IO acquisition '+name,set(expressions)<={'Path','super','super().__init__'})
    check('forced report inherits pure constructor',not any(isinstance(n,ast.FunctionDef)and n.name=='__init__'for n in node(reports.body,'ForcedReportFile').body))
    table=literal(raw('observer_bootstrap.py'),'EXEC_NODES');pin_ns=dict(ast=ast,json=json,sha=sha)
    definitions(raw('observer_bootstrap.py'),{'ast_pin'},pin_ns)
    actual={}
    for file in('native_controller.py','provider_binding.py'):
        for call in ast.walk(ast.parse(raw(file))):
            if isinstance(call,ast.Call)and isinstance(call.func,ast.Name)and call.func.id in('exec','compile','eval','__import__'):
                key=(file,call.lineno,call.func.id);check('unique actual execution key '+str(key),key not in actual);actual[key]=pin_ns['ast_pin'](call)
    check('exactly six actual unchanged source pins',len(table)==6 and actual==table==literal(raw('observer_bootstrap.py',True),'EXEC_NODES'))
    check('fixed stage cap two',literal(raw('controller_owner.py'),'MAX_STAGE_OWNERS')==2)
    constants=ast.parse((B/'helper_capture_policy.py').read_bytes())
    for name,expression in(('MAX_STREAM','8*1024**2'),('MAX_MANIFEST','32*1024**2'),('MAX_TICKS','131072')):
        value=next(n.value for n in constants.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==name for t in n.targets))
        check('exact policy arithmetic AST '+name,ast.dump(value,include_attributes=False)==ast.dump(ast.parse(expression,mode='eval').body,include_attributes=False))
    check('documentation arithmetic only - no measured heap bound',2*8*1024**2==16*1024**2 and 2*16*1024**2==32*1024**2)


def static_successor():
    raw_builder=(B/'build_observer_inventory.py').read_bytes();tree=ast.parse(raw_builder);ns=dict(ast=ast,hashlib=hashlib,json=json,Path=Path,re=re)
    body=[n for n in tree.body if isinstance(n,ast.Assign)or isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name!='main']
    REAL_EXEC(REAL_COMPILE(ast.Module(body=body,type_ignores=[]),'<unchanged-developer-static-scan>','exec',optimize=0),ns)
    prior=json.loads((B/'producer-policy-successor-policy.json').read_bytes());manifest_old=json.loads((B/'producer-policy-successor-manifest.json').read_bytes());pins=json.loads((B/'owner-boundary-static-pins.json').read_bytes())
    policy=copy.deepcopy(prior);bodies={n:(B/n).read_bytes()for n in prior['files']}
    check('all source bytes match pre-recorded successor pins',pins['files']=={n:sha(body)for n,body in bodies.items()})
    check('developer source pin',pins['developer_scanner_sha256']==sha(raw_builder))
    check('delta binds reviewed static expectation bytes',json.loads((B/'owner-boundary-source-delta.json').read_bytes())['static_pins_sha256']==sha((B/'owner-boundary-static-pins.json').read_bytes()))
    def calls(source):return[dict(line=n.lineno,column=n.col_offset,expression=ast.unparse(n.func),ast_sha256=ns['ast_sha'](n))for n in sorted((n for n in ast.walk(ast.parse(source))if isinstance(n,ast.Call)),key=lambda n:(n.lineno,n.col_offset))]
    for name,census in pins['call_censuses'].items():
        order=lambda row:(row['line'],row['column'])
        check('complete old call census '+name,sorted([r['before']for r in census['unchanged_or_moved']]+census['removed_or_changed'],key=order)==calls(raw(name,True)))
        check('complete new call census '+name,sorted([r['after']for r in census['unchanged_or_moved']]+census['new_or_changed'],key=order)==calls(raw(name)))

    for name,body in bodies.items():policy['files'][name].update(bytes=len(body),sha256=sha(body))
    names=sorted(n for n,row in policy['files'].items()if row['role']in('code','trusted-data'))
    actual=[r for n in names for r in ns['sites'](n,bodies[n])];excluded=[r for n in names for r in ns['exclusions'](n,bodies[n])]
    def key(row):return json.dumps({k:v for k,v in row.items()if k not in('line','column','domain','note','boundary')},sort_keys=True,separators=(',',':'))
    old=collections.defaultdict(collections.deque)
    for row in prior['sites']:old[key(row)].append(row)
    classified=[]
    for row in actual:
        check('no guessed new IO/load site',bool(old[key(row)]));source=old[key(row)].popleft();classified.append(dict(row,**{k:source[k]for k in('domain','note','boundary')}))
    check('no prior IO/load site lost',all(not group for group in old.values()))
    policy.update(sites=classified,excluded_sites=excluded,dispatches=ns['dispatches'](actual))
    classification=[[r['file'],r['line'],r['column'],r['domain'],r['boundary']]for r in classified]
    check('recorded classification hash',pins['classification_sha256']==sha(ns['encode'](classification)))
    check('recorded exclusion hash',pins['exclusion_sha256']==sha(ns['encode'](excluded)))
    ns['CLASSIFICATION_SHA']=pins['classification_sha256'];ns['EXCLUSION_SITES_SHA']=pins['exclusion_sha256']
    manifest,report=ns['build'](policy,bodies)
    check('current static96/31 roles',report['files']==96 and report['code_roles']==31)
    check('exact current static classified/excluded counts',report['classified_call_sites']==357 and report['excluded_call_sites']==555)
    changed=[n for n,row in json.loads(manifest)['files'].items()if row!=manifest_old['files'][n]]
    check('exact four changed runtime files',changed==['controller_owner.py','native_controller.py','observer_bootstrap.py','product_controller.py'])
    return dict(manifest=json.loads(manifest),policy=policy,report=report,changed=changed,classification_sha256=pins['classification_sha256'],exclusion_sha256=pins['exclusion_sha256'])


def main():
    sections={}
    def section(name,fn):
        start=len(CHECKS);cases=len(CASES);result=fn();sections[name]=dict(checks=len(CHECKS)-start,cases=len(CASES)-cases);return result
    section('source',source_checks);section('basics',basics);section('resources',resources);section('raising_audits',raising_audits)
    section('commands',command_models);section('preambles',preamble_models);api=section('stdlib_API',stdlib_probe);successor=section('static_successor',static_successor)
    expected_cases=dict(source=0,basics=25,resources=26,raising_audits=10,commands=8,preambles=22,stdlib_API=0,static_successor=0)
    check('exact cases by independently counted section',{n:r['cases']for n,r in sections.items()}==expected_cases)
    check('all required sections present',set(sections)==set(expected_cases))
    print(json.dumps(dict(kind='owned_boundary_source_models_and_disclosed_stdlib_API',runtime=dict(version='.'.join(map(str,sys.version_info[:3])),optimized=sys.flags.optimize,isolated=sys.flags.isolated),
        count=len(CHECKS),checks=CHECKS,cases=CASES,sections=sections,fake_base_close_transitions_verified=False,tooling_interpreter_and_stdlib_trusted_unsealed=True,stdlib_api=api,successor=successor,actual_tooling_python_children=1,actual_target_modules_imported=False,actual_signal_handlers_modified=False,
        actual_observer_native_executed=False,kqueue_native_verified=False,whole_main_approved=False,release_accepted=False),sort_keys=True,indent=2))

if __name__=='__main__':main()
