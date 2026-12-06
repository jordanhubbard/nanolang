"""I interpose effects for exact reviewed source models; I am not a sandbox."""
import _thread,builtins,functools,io,os,signal,socket,subprocess,sys,sysconfig,tempfile,threading,types
from contextlib import ExitStack
from unittest import mock
VIRTUAL='/__nanolang_clock_source_models_1349__'
class EffectRefusal(BaseException):pass
class ModelRefusal(RuntimeError):pass
def _need(ok,label):
 if not ok:raise ModelRefusal(label)
class Effects:
 def __init__(self,root):
  self.root=os.path.abspath(os.fspath(root));self.phase='setup';self.blocked=[];self.events=[];self.leases={};self.patch_sites={};self.bases=[];self.captures=[];self.clock_classes=[];self.clock_calls=0;self.clock_tags=[];self.active=None;self.serial=0;self.testing=False
  self.original={n:getattr(os,n) for n in ('open','close','pipe','dup','read','write','fstat','stat','lstat','listdir','getcwd','getpid','getpgid','kill','killpg','readlink','urandom','fsync','fchmod','ftruncate')};self.real_import=builtins.__import__
  self.std=tuple({os.path.abspath(sysconfig.get_path(n)) for n in ('stdlib','platstdlib')});self.fd_paths={};self.guards={};self.guard_objects={};self.restore=[];self.audit_tests=[];self.model_rebinds=[]
 def refuse(self,label):
  if self.testing:self.audit_tests.append(label)
  else:self.blocked.append(label)
  raise EffectRefusal('I refuse a source-model effect: '+label)
 def require(self,ok,label):
  if not ok:self.refuse(label)
 def path(self,value,dir_fd=None):
  if isinstance(value,int):
   self.require(value in self.fd_paths or value in (0,1,2),'I refuse a foreign descriptor.');return self.fd_paths.get(value,self.root)
  self.require(type(value) in (str,bytes) or isinstance(value,os.PathLike),'I refuse an untyped source-model path.')
  value=os.fsdecode(value)
  if dir_fd is not None:
   self.require(dir_fd in self.fd_paths,'I refuse a foreign directory descriptor.');value=os.path.join(self.fd_paths[dir_fd],value)
  return os.path.abspath(value)
 def private(self,path):return path==self.root or path.startswith(self.root+'/')
 def readable(self,path):return self.private(path) or any(path==p or path.startswith(p+'/') for p in self.std)
 def check_path(self,path,mutate=False,dir_fd=None,metadata=False):
  p=self.path(path,dir_fd)
  virtual=p in ('/',VIRTUAL) or p.startswith(VIRTUAL+'/')
  if mutate:
   if not self.private(p):self.refuse('write_path')
  elif not self.readable(p) and not (metadata and virtual) and not (metadata and p=='/proc/self/fd'):self.refuse('read_path')
  return p
 def deny(self,name):
  def blocked(*a,**kw):return self.refuse(name)
  return blocked
 def audit(self,event,args):
  denied={'os.kill','os.killpg','os.fork','os.forkpty','os.exec','os.system','os.posix_spawn','os.spawn','subprocess.Popen','_thread.start_new_thread','_posixsubprocess.fork_exec','signal.pthread_kill','os.putenv','os.unsetenv','sys.settrace','sys.setprofile'}
  if event=='nanolang.clockadopt.guard_probe':self.events.append('guard_registered');return
  if event in denied or event.startswith(('socket.','ctypes.')):self.refuse('audit:'+event)
  if event=='sys.addaudithook':self.refuse('audit:add_hook')
  if self.phase=='closed':return
  if event=='open':
   path,mode,flags=args;write=bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND));self.check_path(path,mutate=write)
  elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.chown','os.truncate','os.utime'):
   index={'os.mkdir':2,'os.remove':1,'os.rmdir':1,'os.chmod':2,'os.chown':3,'os.utime':3}.get(event)
   directory=args[index] if index is not None and len(args)>index and type(args[index]) is int and args[index]>=0 else None
   self.check_path(args[0],mutate=True,dir_fd=directory)
  elif event in ('os.rename','os.link'):
   a,b=args[:2];da=args[2] if len(args)>2 and type(args[2]) is int and args[2]>=0 else None;db=args[3] if len(args)>3 and type(args[3]) is int and args[3]>=0 else None
   self.check_path(a,mutate=True,dir_fd=da);self.check_path(b,mutate=True,dir_fd=db)
  elif event in ('os.listdir','os.scandir'):
   self.check_path(args[0],metadata=True)
  elif event in ('os.symlink','os.chdir','os.chroot'):self.refuse('audit:'+event)
 def import_guard(self,name,*a,**kw):
  if name.split('.')[0] in ('ctypes','_ctypes','cffi','_xxsubinterpreters','_xxinterpchannels','_posixsubprocess'):self.refuse('source_import:'+name)
  return self.real_import(name,*a,**kw)
 def put(self,obj,name,value):
  old=getattr(obj,name);self.restore.append((obj,name,old));setattr(obj,name,value)
 def fd_snapshot(self):
  result={}
  for name in self.original['listdir']('/proc/self/fd'):
   if not name.isdigit():continue
   fd=int(name)
   try:s=self.original['fstat'](fd)
   except OSError:continue
   result[fd]=(s.st_dev,s.st_ino,s.st_mode)
  return result
 def __enter__(self):
  self.before_fds=self.fd_snapshot();self.before_threads=threading.active_count();self.before_signals={s:signal.getsignal(s) for s in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM)};self.before_mask=signal.pthread_sigmask(signal.SIG_BLOCK,[])
  self.phase='source';sys.addaudithook(self.audit);sys.audit('nanolang.clockadopt.guard_probe');self.require(self.events==['guard_registered'],'I require my installed audit hook.')
  self.testing=True
  try:
   for event in ('os.kill','os.killpg','os.fork','os.exec','os.system','os.posix_spawn','subprocess.Popen','_thread.start_new_thread','signal.pthread_kill','socket.__new__','ctypes.dlopen'):
    try:sys.audit(event)
    except EffectRefusal:pass
    else:raise ModelRefusal('I require my before-effect audit refusal.')
  finally:self.testing=False
  for obj,names in ((os,('kill','killpg','fork','forkpty','execv','execve','execl','execle','execlp','execlpe','execvp','execvpe','system','posix_spawn','posix_spawnp','getpgid','getsid')),(subprocess,('Popen','run','call','check_call','check_output')),(socket,('socket','create_connection')),(threading.Thread,('start',)),(_thread,('start_new_thread','start_new','start_joinable_thread')),(signal,('raise_signal','pthread_kill','alarm','setitimer'))):
   for n in names:
    if hasattr(obj,n):
     guard=self.deny(getattr(obj,'__name__',type(obj).__name__)+'.'+n);self.put(obj,n,guard);self.guards[(id(obj),n)]=guard;self.guard_objects[(id(obj),n)]=(obj,n)
  def open_fd(path,flags,*a,**kw):
   write=bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND));p=self.check_path(path,mutate=write,dir_fd=kw.get('dir_fd'));fd=self.original['open'](path,flags,*a,**kw);self.fd_paths[fd]=p;return fd
  def pipe():
   a,b=self.original['pipe']();self.fd_paths[a]=self.root;self.fd_paths[b]=self.root;return a,b
  def dup(fd,*a,**kw):
   self.require(fd in self.fd_paths,'I refuse to duplicate a foreign source-model descriptor.');out=self.original['dup'](fd,*a,**kw);self.fd_paths[out]=self.fd_paths[fd];return out
  def close(fd):
   self.require(fd in self.fd_paths,'I refuse to close a foreign source-model descriptor.');self.fd_paths.pop(fd);return self.original['close'](fd)
  def read(fd,*a):self.require(fd in self.fd_paths,'I refuse to read a foreign source-model descriptor.');return self.original['read'](fd,*a)
  def write(fd,*a):self.require(fd in self.fd_paths or fd in (1,2),'I refuse to write a foreign source-model descriptor.');return self.original['write'](fd,*a)
  def entropy(count):
   self.require(type(count) is int and 0<=count<=256,'I refuse unbounded source-model entropy.');return self.original['urandom'](count)
  def readlink(path,*a,**kw):self.check_path(path,metadata=True,dir_fd=kw.get('dir_fd'));return self.original['readlink'](path,*a,**kw)
  def owned_fd(fd):
   if fd not in self.fd_paths:
    # File objects may open a private file through io.open without os.open.
    target=self.original['readlink']('/proc/self/fd/'+str(fd));self.require(self.private(target),'I refuse a foreign source-model file-object descriptor.');self.fd_paths[fd]=target
   return fd
  self.put(os,'urandom',entropy);self.put(os,'readlink',readlink)
  for name in ('fstat','fsync','fchmod','ftruncate'):
   original=self.original[name]
   def fd_operation(fd,*a,_fn=original,**kw):return _fn(owned_fd(fd),*a,**kw)
   self.put(os,name,fd_operation)
  self.put(os,'open',open_fd);self.put(os,'pipe',pipe);self.put(os,'dup',dup);self.put(os,'close',close);self.put(os,'read',read);self.put(os,'write',write)
  for name in ('stat','lstat'):
   original=self.original[name]
   def metadata(path,*a,_fn=original,**kw):self.check_path(path,metadata=True,dir_fd=kw.get('dir_fd'));return _fn(path,*a,**kw)
   self.put(os,name,metadata)
  self.old_patch_object=mock.patch.object;self.old_patch_enter=mock._patch.__enter__;self.old_patch_exit=mock._patch.__exit__
  def object_patch(target,attribute,*a,**kw):
   p=self.old_patch_object(target,attribute,*a,**kw);f=sys._getframe(1);p._clock_site=(f.f_code.co_filename,f.f_lineno);return p
  def enter(patcher):
   target=patcher.getter();attr=patcher.attribute;site=getattr(patcher,'_clock_site',None);before=getattr(target,attr,mock.DEFAULT);critical=(target is subprocess and attr=='Popen') or any(target is m and attr in ('signal_group','signal_pid','get_process_group') for m in self.captures)
   if (id(target),attr) in self.guards and not critical:self.refuse('guard_rebind:'+attr)
   if critical:
    self.require(site is not None and site in ((VIRTUAL+'/check_watched_pump.py',65),(VIRTUAL+'/check_watched_pump.py',74),(VIRTUAL+'/check_native_live_control.py',108),(VIRTUAL+'/check_native_alarm_control.py',143)),'I refuse an unattributed model rebind.')
    value=patcher.new
    if target is subprocess:
     base=value in self.bases;subclass=isinstance(value,type) and any(issubclass(value,c) for c in self.bases) and value.__dict__.get('__init__') is not None and value.__dict__['__init__'].__code__.co_filename in (VIRTUAL+'/check_native_live_control.py',VIRTUAL+'/check_native_alarm_control.py')
     self.require((site[0].endswith('/check_watched_pump.py') and base) or (site[0].endswith(('/check_native_live_control.py','/check_native_alarm_control.py')) and subclass),'I refuse an unreviewed simulated Popen.')
    else:self.require(isinstance(value,types.FunctionType) and value.__code__.co_filename==VIRTUAL+'/check_watched_pump.py','I refuse an unreviewed signal dispatcher.')
   result=self.old_patch_enter(patcher)
   if critical:
    after=getattr(target,attr);self.require(after is patcher.new,'I require my exact model replacement.');key=(id(target),attr);self.leases.setdefault(key,[]).append((patcher,before,after));self.patch_sites[id(patcher)]=(target,attr);self.model_rebinds.append(dict(file=site[0].split('/')[-1],line=site[1],attribute=attr,kind='enter'))
   return result
  def exit_(patcher,*args):
   record=self.patch_sites.get(id(patcher));result=self.old_patch_exit(patcher,*args)
   if record:
    target,attr=record;key=(id(target),attr);stack=self.leases[key];p,before,after=stack.pop();self.require(p is patcher and getattr(target,attr) is before,'I require LIFO model restoration.');self.patch_sites.pop(id(patcher));self.model_rebinds.append(dict(attribute=attr,kind='exit'))
   return result
  self.put(mock.patch,'object',object_patch);self.put(mock._patch,'__enter__',enter);self.put(mock._patch,'__exit__',exit_)
  return self
 def post_module(self,module,name):
  if name=='process_pump.py':
   for n in ('signal_group','signal_pid','get_process_group'):
    guard=self.deny('capture.'+n);setattr(module,n,guard);self.guards[(id(module),n)]=guard;self.guard_objects[(id(module),n)]=(module,n)
   self.captures.append(module)
  if name=='check_process_pump.py':self.bases.append(module.SimulatedPopen)
  if name=='check_watched_pump.py':
   cls=module.Clock;original=cls.now;self.clock_classes.append(cls)
   @functools.wraps(original)
   def now(clock):
    caller=sys._getframe(1);before=clock.value;value=original(clock);after=clock.value;self.clock_calls+=1
    self.require(type(value) is int and value==before and after==before+1000,'I require my original modeled clock sequence.')
    a=self.active
    if a is not None and caller.f_code is a['code'] and caller.f_lineno==a['finish_line']:
     self.clock_tags.append(dict(call=a['token'],route=a['route'],line=caller.f_lineno,value=value,file='native_controller.py',variant=a['variant']))
    del caller
    return value
   cls.now=now
 def __exit__(self,typ,value,tb):
  secondary=None
  try:
   self.require(not self.blocked and all(not s for s in self.leases.values()) and not self.patch_sites,'I refuse escaped source-model effects or leases.')
   self.require(all(getattr(self.guard_objects[k][0],self.guard_objects[k][1]) is g for k,g in self.guards.items()),'I require my final installed process and signal guards.')
   self.require(threading.active_count()==self.before_threads and {s:signal.getsignal(s) for s in self.before_signals}==self.before_signals and signal.pthread_sigmask(signal.SIG_BLOCK,[])==self.before_mask,'I require restored worker threads/signals.')
   self.require(self.fd_snapshot()==self.before_fds,'I require restored source-model descriptors.')
  except BaseException as error:secondary=error
  finally:
   self.phase='closed'
   for obj,name,old in reversed(self.restore):setattr(obj,name,old)
  if value is None and secondary is not None:raise secondary
  return False
