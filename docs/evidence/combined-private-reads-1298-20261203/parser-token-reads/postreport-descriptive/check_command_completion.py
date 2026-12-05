"""I test actual wait/caller ASTs with data-only clock, owner and capture models."""
import ast,contextlib,hashlib,importlib.util,io,json,os,sys,types
from pathlib import Path,PurePosixPath
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I fail command completion control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
k=load('helper_command_deadline');delta=json.loads((B/'command-completion-delta.json').read_bytes());before=(B/delta['archive']).read_bytes();current=(B/'native_controller.py').read_bytes()
check('exact source epochs',sha(before)==delta['before_sha256'] and sha(current)==delta['after_sha256'] and sha((B/'helper_command_deadline.py').read_bytes())==delta['kernel_sha256']);inverse=current.decode()
for row in reversed(delta['replacements']):check('unique inverse',inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('whole source inverse',inverse.encode()==before)
def defs(raw):return {n.name:n for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
olddefs=defs(before);newdefs=defs(current)
for name,node in olddefs.items():
 if name!='owned_command':check('other AST unchanged '+name,ast.dump(node,include_attributes=False)==ast.dump(newdefs[name],include_attributes=False))
def refuses(label,fn,kind=k.CommandDeadlineRefusal):
 caught=None
 try:fn()
 except BaseException as e:caught=e
 check(label,type(caught) is kind)
 if kind is k.CommandDeadlineRefusal:check(label+' fixed private error',caught.args==('I refuse my preparatory command completion deadline.',) and caught.__cause__ is None and caught.__context__ is None and caught.__suppress_context__ is False)
 return caught
for seconds in range(1,61):
 start=10;returned=11;end=start+seconds*10**9
 check('exact configured boundary '+str(seconds),k.verify(start,returned,end,end,end,seconds)==(end,end))
 check('independent EOF/terminal order '+str(seconds),k.verify(start,returned,returned,end,returned,seconds)==(end,end))
 for position in (2,3,4):
  values=[start,returned,end,end,end,seconds];values[position]+=1;refuses('one over completion '+str(seconds)+'/'+str(position),lambda values=values:k.verify(*values))
for position in range(6):
 for invalid in (None,True,1.5,'10',-1,1<<127):
  values=[10,11,12,13,14,60];values[position]=invalid;refuses('typed/capped field '+str(position)+'/'+repr(invalid),lambda values=values:k.verify(*values))
for values in ((10,9,12,13,14,60),(10,11,10,13,14,60),(10,11,12,10,14,60),(10,11,12,13,10,60),(10,11,12,13,14,0),(10,11,12,13,14,61)):
 refuses('invalid chronology/seconds '+repr(values),lambda values=values:k.verify(*values))
maximum=(1<<127)-1;start=maximum-60*10**9;check('signed128 exact deadline',k.verify(start,start,maximum,maximum,maximum,60)==(maximum,maximum));refuses('deadline arithmetic overflow',lambda:k.verify(start+1,start+1,maximum,maximum,maximum,60))
# I execute the actual generic wait method, not a replacement of its boundary logic.
pump_tree=ast.parse((B/'process_pump.py').read_bytes());pump_class=next(n for n in pump_tree.body if isinstance(n,ast.ClassDef) and n.name=='Pump');wait=next(n for n in pump_class.body if isinstance(n,ast.FunctionDef) and n.name=='wait_until');clock=[10*10**9];wait_ns={'now_ns':lambda:clock[0]};exec(compile(ast.Module(body=[wait],type_ignores=[]),'<actual-wait-with-data-clock>','exec'),wait_ns)
STATE={}
class Unclosed(BaseException):
 def __init__(self,pump,primary):self.primary=primary
class Interrupted(BaseException):
 def __init__(self,signal,**kwargs):self.signal=signal
class Pump:
 def __init__(self,path,**kwargs):self._owner_closed=True;self._pending_signal=None;self.final_manifest_storage={};self.final_manifest={};self.finished=False;STATE['pump']=self
 def spawn(self,*args,**kwargs):
  clock[0]=10*10**9;self.row=dict(spawn_start_ns=10*10**9,spawn_returned_ns=11*10**9,terminal_ns=STATE['times'][0],returncode=0,callback_errors=[],buffers=dict(stdout=b'',stderr=b''),channels={name:dict(total_bytes=0,eof_processing_complete_ns=t) for name,t in zip(('stdout','stderr'),STATE['times'][1:])});return self.row
 def done(self,label):return self.finished
 def tick(self,seconds):clock[0]=max(STATE['times']);self.finished=True
 wait_until=wait_ns['wait_until']
 def capture_complete(self,label):return True
def require(ok,why):
 if not ok:raise RuntimeError('I refuse '+why+'.')
def finish(pump,unused,packet):
 STATE['finalizations']+=1
 if STATE.get('unclosed'):pump._owner_closed=False
 if STATE.get('signal'):pump._pending_signal=2
 if STATE.get('cleanup_error'):raise STATE['cleanup_error']
 return dict(processes=[dict(capture_complete=True,forced_actions=[],callback_errors=[])])
def readback(*args,**kwargs):STATE['readbacks']+=1
common=dict(Path=PurePosixPath,require=require,NS=10**9,owner=types.SimpleNamespace(OwnedPump=Pump,UnclosedOwnership=Unclosed,ControllerInterrupted=Interrupted),product=types.SimpleNamespace(finish_owned=finish),publication=types.SimpleNamespace(readback=readback),io=types.SimpleNamespace(check_owner_manifest=lambda *a,**kw:None),command_deadline=k)
old=dict(common);new=dict(common);exec(compile(ast.Module(body=[olddefs['owned_command']],type_ignores=[]),'<trusted-old-caller>','exec'),old);exec(compile(ast.Module(body=[newdefs['owned_command']],type_ignores=[]),'<trusted-new-caller>','exec'),new)
def run(ns,times,**options):
 STATE.clear();STATE.update(times=times,finalizations=0,readbacks=0,**options);return ns['owned_command']('/model/command','compiler',['/compiler'],cwd='/model',environment={})
for position in range(3):
 times=[70*10**9]*3;times[position]+=1;old_result=run(old,times);check('old caller source counterexample '+str(position),old_result['stdout']==b'' and STATE['finalizations']==1 and STATE['readbacks']==1)
 error=refuses('new caller refuses same late observation '+str(position),lambda times=times:run(new,times));check('late refusal retains finalization/custody '+str(position),STATE['finalizations']==1 and STATE['readbacks']==0 and hasattr(error,'preparation_packet'))
check('new caller exact boundary success',run(new,[70*10**9]*3)['stdout']==b'' and STATE['finalizations']==1 and STATE['readbacks']==1)
for times in ([12*10**9,13*10**9,14*10**9],[14*10**9,12*10**9,13*10**9]):check('new caller admissible independent completion order',run(new,times)['stderr']==b'')
error=refuses('ordinary cleanup cannot erase primary deadline',lambda:run(new,[70*10**9+1]*3,cleanup_error=RuntimeError('private cleanup')));check('deadline primary retained after cleanup',STATE['finalizations']==1 and hasattr(error,'preparation_packet'))
for error in (KeyboardInterrupt('private'),SystemExit(23)):
 caught=refuses('cleanup interrupt priority '+type(error).__name__,lambda error=error:run(new,[70*10**9+1]*3,cleanup_error=error),type(error));check('cleanup interrupt identity '+type(error).__name__,caught is error)
refuses('unclosed ownership wins deadline',lambda:run(new,[70*10**9+1]*3,unclosed=True),Unclosed);refuses('pending controller signal wins deadline',lambda:run(new,[70*10**9+1]*3,signal=True),Interrupted)
saved_verify=k.verify
for sentinel in (KeyboardInterrupt('private guard'),SystemExit(31)):
 def interrupted(*args):raise sentinel
 k.verify=interrupted
 try:
  caught=refuses('guard interrupt propagated '+type(sentinel).__name__,lambda:run(new,[70*10**9]*3),type(sentinel))
  check('guard interrupt identity/custody '+type(sentinel).__name__,caught is sentinel and STATE['finalizations']==1 and hasattr(caught,'preparation_packet'))
 finally:k.verify=saved_verify
# I retain the current complete pure compositions; no actual command or FD is run.
load('helper_build_argv');legacy=(B/'check_resolution_caller.py').read_bytes();stream=io.StringIO()
with contextlib.redirect_stdout(stream):exec(compile(legacy,'<unchanged-trusted-composition-regression>','exec'),{'__file__':str(B/'check_resolution_caller.py')})
reg=json.loads(stream.getvalue());check('unchanged917 composition controls',reg['count']==917 and all(x['passed'] is True for x in reg['checks']) and reg['actual_pure_compositions']==2)
print(json.dumps(dict(kind='preparatory_command_completion_source_models',count=len(checks),checks=checks,unchanged_regression=reg,regression_checker_sha256=sha(legacy),actual_wait_and_owned_command_ASTs_executed_with_models=True,full_controller_import_executed=False,temporary_FD_models_created=False,native_execution=False,release_accepted=False),sort_keys=True))
