"""I interpose effects for exact reviewed source models; I am not a sandbox."""
import _thread,builtins,functools,io,os,selectors,signal,socket,subprocess,sys,sysconfig,tempfile,threading,types
from pathlib import Path
from unittest import mock
VIRTUAL='/__nanolang_clock_source_models_1349__'
class EffectRefusal(BaseException):pass
class ModelRefusal(RuntimeError):pass
def _need(ok,label):
 if not ok:raise ModelRefusal(label)
class Effects:
 def __init__(self,root,lease_table,models,source_sites,binding_module,source_lease_module):
  self.root=os.path.abspath(os.fspath(root));self.phase='setup';self.blocked=[];self.events=[];self.leases={};self.patch_sites={};self.bases=[];self.captures=[];self.clock_classes=[];self.clock_calls=0;self.clock_tags=[];self.active=None;self.serial=0;self.testing=False;self.test_bucket='audit';self.safe_refusals=[];self.safe_tests=[];self.open_tokens=[];self.secondary_errors=[];self.contexts={};self.lease_table=lease_table;self.models=models
  self.source_leases=source_lease_module.SourceLeases(models,source_sites,binding_module);self.source_patch_sites={};self.source_files=source_lease_module.FILES;self.models.source_leases=self.source_leases
  self.ancestors=set();parent=os.path.dirname(self.root)
  while True:
   self.ancestors.add(parent)
   if parent=='/':break
   parent=os.path.dirname(parent)
  self.original={n:getattr(os,n) for n in ('open','close','pipe','dup','read','write','fstat','stat','lstat','listdir','getcwd','getpid','getpgid','kill','killpg','readlink','urandom','fsync','fchmod','ftruncate')};self.real_import=builtins.__import__
  self.std=tuple({os.path.abspath(sysconfig.get_path(n)) for n in ('stdlib','platstdlib')});self.fd_paths={};self.guards={};self.guard_objects={};self.restore=[];self.audit_tests=[];self.model_rebinds=[]
 def refuse(self,label):
  if self.testing:(self.audit_tests if self.test_bucket=='audit' else self.safe_refusals).append(label)
  else:
   self.blocked.append(label);self.models.latch.capture(EffectRefusal('I refuse a source-model effect: '+label),'effect-guard',None if self.models.current is None else self.models.current['ordinal'])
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
  elif not self.readable(p) and not (metadata and (virtual or p in self.ancestors)) and not (metadata and p=='/proc/self/fd'):self.refuse('read_path')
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
   path,mode,flags=args;write=bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
   if self.open_tokens:
    ticket=self.open_tokens[-1];self.require((type(path) in (str,bytes) or isinstance(path,os.PathLike)) and os.fsdecode(os.fspath(path))==ticket['raw'] and flags&~os.O_CLOEXEC==ticket['flags']&~os.O_CLOEXEC,'I refuse a mismatched in-flight open event.');self.check_path(ticket['absolute'],mutate=write);ticket['audit_seen']+=1
   else:self.check_path(path,mutate=write)
  elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.chown','os.truncate','os.utime'):
   index={'os.mkdir':2,'os.remove':1,'os.rmdir':1,'os.chmod':2,'os.chown':3,'os.utime':3}.get(event)
   directory=args[index] if index is not None and len(args)>index and type(args[index]) is int and args[index]>=0 else None
   self.check_path(args[0],mutate=True,dir_fd=directory)
  elif event in ('os.rename','os.link'):
   a,b=args[:2];da=args[2] if len(args)>2 and type(args[2]) is int and args[2]>=0 else None;db=args[3] if len(args)>3 and type(args[3]) is int and args[3]>=0 else None
   self.check_path(a,mutate=True,dir_fd=da);self.check_path(b,mutate=True,dir_fd=db)
  elif event in ('os.listdir','os.scandir'):
   path=self.path(args[0]);self.check_path(path,metadata=path=='/proc/self/fd')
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
  try:return self._enter_guard()
  except BaseException as primary:
   self.phase='closed'
   for obj,name,old in reversed(self.restore):
    try:setattr(obj,name,old)
    except BaseException as error:
     self.secondary_errors.append(dict(type=type(error).__name__,message='I fail partial guard restoration.'))
     try:primary.add_note('I also fail partial guard restoration.')
     except BaseException:pass
   self.restore=[];raise
 def _enter_guard(self):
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
   write=bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND));p=self.check_path(path,mutate=write,dir_fd=kw.get('dir_fd'));ticket=dict(raw=os.fsdecode(os.fspath(path)),flags=flags,absolute=p,audit_seen=0);self.open_tokens.append(ticket)
   try:fd=self.original['open'](path,flags,*a,**kw)
   finally:self.require(self.open_tokens.pop() is ticket,'I require LIFO open authorization.')
   self.fd_paths[fd]=p;self.require(ticket['audit_seen']==1,'I require one before-effect open event for my wrapper authorization.');return fd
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
   p=self.old_patch_object(target,attribute,*a,**kw);f=sys._getframe(1)
   try:
    p._clock_site=(f.f_code,f.f_lineno)
    p._source_lease_site=(f.f_code,f.f_lineno,dict(f.f_locals),f.f_globals)
   finally:del f
   return p
  def enter(patcher):
   target=patcher.getter();attr=patcher.attribute;site=getattr(patcher,'_clock_site',None);before=getattr(target,attr,mock.DEFAULT);queue_factory=attr=='make_queue' and any(target is m.notice_module for m in self.captures);critical=queue_factory or (target is subprocess and attr=='Popen') or any(target is m and attr in ('signal_group','signal_pid','get_process_group') for m in self.captures)
   source_site=getattr(patcher,'_source_lease_site',None);source_lease=None
   claims_source=source_site is not None and source_site[0].co_filename in {VIRTUAL+'/'+name for name in self.source_files}
   if claims_source:
    source_lease=self.source_leases.prepare(patcher,target,attr,source_site)
   if (id(target),attr) in self.guards and not critical:self.refuse('guard_rebind:'+attr)
   if critical and source_lease is None:
    self.require(site is not None and id(site[0]) in self.contexts,'I refuse an unattributed model rebind.');context=self.contexts[id(site[0])];self.require(context['code'] is site[0],'I require my exact loaded function code identity.');rows=[r for r in context['rows'] if r['attribute']==attr];self.require(len(rows)==1,'I require one unique reviewed AST critical patch.');row=rows[0];value=patcher.new;module=context['module']
    if queue_factory:
     self.require(context['file']=='check_watched_pump.py','I require my source queue-factory context.');value=self.models.queue_factory(value,module,target);patcher.new=value
    elif target is subprocess:
     base=context['file']=='check_watched_pump.py' and value is module.legacy.SimulatedPopen
     subclass=context['file'] in ('check_native_live_control.py','check_native_alarm_control.py') and isinstance(value,type) and value.__bases__==(module.w.legacy.SimulatedPopen,) and isinstance(value.__dict__.get('__init__'),types.FunctionType) and value.__dict__['__init__'].__code__.co_filename==VIRTUAL+'/'+context['file']
     self.require(base or subclass,'I refuse an unreviewed simulated Popen.')
    else:self.require(target is module.p and context['file']=='check_watched_pump.py' and isinstance(value,types.FunctionType) and value.__globals__ is module.__dict__ and value.__code__.co_filename==VIRTUAL+'/check_watched_pump.py' and value.__code__.co_firstlineno==row['replacement_line'],'I refuse an unreviewed signal dispatcher.')
   try:result=self.old_patch_enter(patcher)
   except BaseException as error:
    if source_lease is not None:self.models.latch.capture(error,'source-lease-enter',source_lease['case']['ordinal'])
    raise
   if source_lease is not None:
    try:self.source_leases.entered(source_lease);self.source_patch_sites[id(patcher)]=source_lease
    except BaseException as primary:
     cleanup=None
     try:
      self.old_patch_exit(patcher,None,None,None)
      if self.source_leases.stack and self.source_leases.stack[-1] is source_lease:self.source_leases.exited(source_lease)
      else:
       self.source_leases.binding.verify_binding(source_lease['before']);source_lease['receipt']['partial_entry_restored']=True
     except BaseException as error:
      cleanup=error;self.models.latch.capture(error,'source-lease-partial-entry-restoration',source_lease['case']['ordinal'])
     finally:
      self.source_patch_sites.pop(id(patcher),None)
      if hasattr(patcher,'_source_lease_site'):del patcher._source_lease_site
     if cleanup is not None:
      if not isinstance(cleanup,Exception):self.models.latch.note(cleanup,primary);raise cleanup
      self.models.latch.note(primary,cleanup)
     raise
   if critical and source_lease is None:
    after=getattr(target,attr);self.require(after is patcher.new,'I require my exact model replacement.');key=(id(target),attr);self.leases.setdefault(key,[]).append((patcher,before,after));self.patch_sites[id(patcher)]=(target,attr);self.model_rebinds.append(dict(file=context['file'],function=context['function'],ast_call_index=row['ast_call_index'],observed_call_line=site[1],attribute=attr,kind='enter',case=None if self.models.current is None else self.models.current['ordinal'],original_factory_verified=queue_factory and value._owner1350_original is not value,installed_factory_wrapper=queue_factory and after is value))
   return result
  def exit_(patcher,*args):
   record=self.patch_sites.get(id(patcher));source_lease=self.source_patch_sites.get(id(patcher))
   try:
    try:result=self.old_patch_exit(patcher,*args)
    except BaseException as error:
     if source_lease is not None:self.models.latch.capture(error,'source-lease-exit',source_lease['case']['ordinal'])
     raise
    if source_lease is not None:
     self.source_leases.exited(source_lease);self.source_patch_sites.pop(id(patcher))
    if record:
     target,attr=record;key=(id(target),attr);stack=self.leases[key];p,before,after=stack.pop();self.require(p is patcher and getattr(target,attr) is before,'I require LIFO model restoration.');self.patch_sites.pop(id(patcher));self.model_rebinds.append(dict(attribute=attr,kind='exit',restoration_checked=True))
    return result
   finally:
    # I drop the captured caller namespace only after actual mock restoration;
    # the primitive receipt retains its source and identity verdicts.
    if hasattr(patcher,'_source_lease_site'):del patcher._source_lease_site
  self.put(mock.patch,'object',object_patch);self.put(mock._patch,'__enter__',enter);self.put(mock._patch,'__exit__',exit_)
  return self
 def safe_rehearsal(self):
  self.testing=True;self.test_bucket='safe'
  try:
   for ancestor in sorted(self.ancestors):
    self.require(self.check_path(ancestor,metadata=True)==ancestor,'I require ancestor metadata only.')
    for mutate in (False,True):
     caught=False
     try:self.check_path(ancestor,mutate=mutate)
     except EffectRefusal:caught=True
     self.require(caught,'I refuse ancestor data reads and mutation.')
    caught=False
    try:self.audit('os.listdir',(ancestor,))
    except EffectRefusal:caught=True
    self.require(caught,'I refuse ancestor directory contents.')
   self.safe_tests.append('ancestor metadata allowed; ancestor data reads/mutations/directory contents refused')
   with tempfile.TemporaryDirectory(prefix='guard-rehearsal-',dir=self.root) as root:
    nested=Path(root)/'one'/'two';nested.mkdir(parents=True);path=nested/'data';path.write_bytes(b'private');self.require(path.resolve(strict=True)==path and path.stat().st_size==7,'I require canonical private realpath and stat through metadata-only ancestors.')
    path_fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    try:self.require(os.read(path_fd,8)==b'private','I require my Path-shaped open audit event.')
    finally:os.close(path_fd)
    directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC)
    try:
     fd=os.open('one/two/data',os.O_RDONLY|os.O_CLOEXEC,dir_fd=directory)
     try:self.require(os.read(fd,8)==b'private','I require my authorized relative-dirfd read.')
     finally:os.close(fd)
    finally:os.close(directory)
    self.safe_tests.append('private resolve, io.open, stat and authorized relative-dirfd open')
   self.safe_tests.append('TemporaryDirectory nested fd-traversal cleanup')
   read,write=os.pipe()
   try:
    with selectors.DefaultSelector() as selector:
     selector.register(read,selectors.EVENT_READ);os.write(write,b'p');self.require(len(selector.select(0))==1,'I require my private selector ready read.')
     with os.fdopen(read,'rb',buffering=0) as stream:self.require(stream.read(1)==b'p','I require my owned pipe file object.')
     self.fd_paths.pop(read,None);read=None
   finally:
    if read is not None:os.close(read)
    os.close(write)
   self.safe_tests.append('owned pipe fdopen, selector and closure')
  finally:self.testing=False;self.test_bucket='audit'
 def post_module(self,module,name):
  if name in self.source_files:self.source_leases.register(module,name)
  rows=[r for r in self.lease_table if r['file']==name]
  if rows:
   function='model' if name=='check_watched_pump.py' else 'run_case';fn=module.model.__wrapped__ if function=='model' else module.run_case
   self.require(fn.__code__.co_filename==VIRTUAL+'/'+name and all(r['function']==function for r in rows),'I require my exact source function for AST dispatch.');self.contexts[id(fn.__code__)]=dict(code=fn.__code__,file=name,function=function,module=module,rows=rows)
  if name=='process_pump.py':
   for n in ('signal_group','signal_pid','get_process_group'):
    guard=self.deny('capture.'+n);self.put(module,n,guard);self.guards[(id(module),n)]=guard;self.guard_objects[(id(module),n)]=(module,n)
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
   self.put(cls,'now',now);self.models.watch_model(module)
 def __exit__(self,typ,value,tb):
  secondary=None
  try:
   self.require(not self.blocked and all(not s for s in self.leases.values()) and not self.patch_sites and not self.source_patch_sites and not self.source_leases.stack and not self.open_tokens,'I refuse escaped source-model effects or leases.')
   self.require(all(getattr(self.guard_objects[k][0],self.guard_objects[k][1]) is g for k,g in self.guards.items()),'I require my final installed process and signal guards.')
   self.require(threading.active_count()==self.before_threads and {s:signal.getsignal(s) for s in self.before_signals}==self.before_signals and signal.pthread_sigmask(signal.SIG_BLOCK,[])==self.before_mask,'I require restored worker threads/signals.')
   self.require(self.fd_snapshot()==self.before_fds,'I require restored source-model descriptors.')
  except BaseException as error:
   secondary=error;self.models.latch.capture(error,'fence-teardown');self.secondary_errors.append(dict(type=type(error).__name__,message=self.models.latch.message(error)))
  finally:
   self.phase='closed'
   for obj,name,old in reversed(self.restore):
    try:setattr(obj,name,old)
    except BaseException as error:
     self.models.latch.capture(error,'guard-restoration');self.secondary_errors.append(dict(type=type(error).__name__,message=self.models.latch.message(error)))
     if secondary is None or isinstance(secondary,Exception) and not isinstance(error,Exception):secondary=error
  if secondary is not None:
   if not isinstance(secondary,Exception):self.models.latch.note(secondary,value);raise secondary
   if value is None:raise secondary
   self.models.latch.note(value,secondary)
  return False
