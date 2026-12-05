"""I exercise actual producer ASTs with modeled commands, owner, files and publication."""
import ast,copy,hashlib,importlib.util,json,os,re,shlex,stat,sys,types
from pathlib import Path,PurePosixPath
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I fail command producer control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
words=load('helper_dependencies');argv_plan=load('helper_build_argv');deadline=load('helper_command_deadline');policy=load('helper_capture_policy')
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','reader_inputs','reader_helper_capture'):capture_reader=load(name)
model_ns={'__file__':str(B/'command-producer-capture-model.py.txt')};exec(compile(Path(model_ns['__file__']).read_bytes(),'<trusted-capture-method-data-model>','exec'),model_ns)
raw=(B/'native_controller.py').read_bytes();defs={n.name:n for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};delta=json.loads((B/'producer-hardening-delta.json').read_bytes());before=(B/delta['archive']).read_bytes();check('source epochs',sha(before)==delta['before_sha256'] and sha(raw)==delta['after_sha256'] and sha((B/'helper_capture_policy.py').read_bytes())==delta['policy_sha256']);inverse=raw.decode()
for row in reversed(delta['replacements']):check('unique producer inverse',inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('whole producer inverse',inverse.encode()==before)
changed={'command_environment_sha','command_failure_custody','helper_commands_public','_build_helpers_for','prepare'}
for n in ast.parse(before).body:
 if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name not in changed:check('other AST unchanged '+n.name,ast.dump(n,include_attributes=False)==ast.dump(defs[n.name],include_attributes=False))
class Refusal(RuntimeError):pass
def require(ok,why):
 if not ok:raise Refusal('I refuse '+why+'.')
class DataPath(PurePosixPath):
 mapping={};queries=[]
 def resolve(self,strict=False):
  require(strict is True,'a non-strict modeled resolve');type(self).queries.append(str(self));return type(self)(type(self).mapping.get(str(self),str(self)))
 def mkdir(self,**kwargs):M.directories.append(str(self))
ROOT=DataPath('/repo');OUT=ROOT/'preparation';BASE=DataPath('/observer');SDK=DataPath('/SDK');RESOURCE=DataPath('/Compiler/lib/clang/99')
class Model:
 def __init__(self,fault=None):
  self.data={};self.inodes={};self.next_inode=1;self.mtimes={};self.fds={};self.next_fd=100;self.fault=fault;self.directories=[];self.commands=[];self.events=[];self.ledgers={};self.post=False;self.current=None;self.finalizations=0;self.image_checks=[];self.close_count=0
 def inode(self,path):
  if path not in self.inodes:self.inodes[path]=self.next_inode;self.next_inode+=1
  return self.inodes[path]
 def metadata(self,path):
  path=str(path);return dict(device=7,inode=self.inode(path),size=len(self.data[path]),links=1,mode=stat.S_IFREG|0o700,mtime_ns=self.mtimes.get(path,1),ctime_ns=self.mtimes.get(path,1),path=path,sha256=sha(self.data[path]))
 def key(self):return next(reversed(self.ledgers['command_attempts'])) if self.ledgers.get('command_attempts') else self.current
 def snapshot(self,path,limit,**kwargs):
  path=str(path);require(path in self.data and 0<len(self.data[path])<=limit,'absent or oversized modeled file')
  if path==str(BASE/'native_controller.py') and self.fault==(self.key(),'post-observer') and self.post:self.mtimes[path]=2
  return self.data[path],self.metadata(path)
 def publish(self,value,path,storage,*,limit=None):
  path=str(path);kind=value.get('kind');key=value.get('key',self.current) if kind=='preparatory_command_capture' else value.get('group') if kind=='compiler_resource_resolution' else self.current
  phase='command' if kind=='preparatory_command_capture' else 'resource' if kind=='compiler_resource_resolution' else 'owner' if kind in ('owned_process_capture_only','model_failure') else 'other'
  if phase=='command':check('original command receipt registered '+key,self.ledgers['command_values'][key]['receipt'] is value and self.ledgers['command_storage'][key] is storage and 'outcome' in self.ledgers['command_values'][key])
  if phase=='resource':check('original resource receipt registered '+key,self.ledgers['resource_values'][key]['receipt'] is value and self.ledgers['resource_storage'][key] is storage)
  storage.update(path=path,published=False,error=None,temporary_path=str(DataPath(path).parent/'.owned-capture-model'),temporary_removed=False,nlink=None)
  payload=(json.dumps(value,indent=2)+'\n').encode();require(limit is None or len(payload)<=limit,'a modeled publication cap')
  storage.update(bytes=len(payload),sha256=sha(payload),device=7,inode=self.inode(path));self.events.append((phase,key,'publish'))
  if self.fault==(key,phase+'-before-link'):storage['error']='private-publication-secret';raise OSError('private-publication-secret')
  self.data[path]=payload;storage.update(published=True,nlink=2)
  if self.fault==(key,phase+'-after-link'):storage['error']='private-publication-secret';raise OSError('private-publication-secret')
  if self.fault==(key,phase+'-cleanup'):storage['temporary_cleanup_error']='private-cleanup-secret';raise OSError('private-cleanup-secret')
  storage.update(temporary_removed=True,nlink=1)
 def readback(self,value,path,storage,*,limit=None):
  path=str(path);payload=(json.dumps(value,indent=2)+'\n').encode();kind=value.get('kind');key=value.get('key',self.current) if kind=='preparatory_command_capture' else value.get('group') if kind=='compiler_resource_resolution' else self.current;phase='command' if kind=='preparatory_command_capture' else 'resource' if kind=='compiler_resource_resolution' else 'owner' if kind in ('owned_process_capture_only','model_failure') else 'other'
  if self.fault==(key,phase+'-readback'):raise OSError('private-readback-secret')
  require(storage['path']==path and storage['published'] is True and storage['error'] is None and storage['temporary_removed'] is True and storage['nlink']==1,'unclean modeled publication')
  require(storage['bytes']==len(payload) and storage['sha256']==sha(payload) and self.data[path]==payload and storage['inode']==self.inode(path),'changed modeled publication value/identity')
  require(limit is None or len(payload)<=limit,'excessive modeled readback')
 def emulate(self,label,argv,directory):
  self.current=self.key() or ('held-helper' if 'held-helper' in str(directory) else 'helpers')+':'+directory.name;key=self.current;self.commands.append((key,list(argv)));self.events.append(('command',key,'spawn'))
  if self.fault==(key,'command-fail'):raise OSError('private-command-secret')
  if label=='compiler-version':return b'model compiler\n',b''
  if label=='compiler-resources':
   group=key.split(':')[0];alias='/resource-alias/'+group+'/./99';DataPath.mapping[str(DataPath(alias))]=str(RESOURCE)
   return (b'\xff\n' if self.fault==(group,'invalid-resource-utf8') else (alias+'\n').encode()),b''
  dep=DataPath(argv[argv.index('-MF')+1]);name=dep.name.split('.')[0];source=BASE/(name+'.c');tokens=[str(source),str(SDK/'header.h'),str(RESOURCE/'resource.h')];self.data[str(dep)]=('owned-helper: '+' '.join(shlex.quote(t) for t in tokens)+'\n').encode()
  if '-o' in argv:self.data[argv[argv.index('-o')+1]]=b'modeled image bytes'
  return b'private-capture-marker',b''
 def open(self,path,flags):
  path=str(path);require(path in self.data,'an absent modeled stream');fd=self.next_fd;self.next_fd+=1;self.fds[fd]=[path,0];return fd
 def fstat(self,fd):
  path,offset=self.fds[fd];meta=self.metadata(path);return types.SimpleNamespace(st_dev=meta['device'],st_ino=meta['inode'],st_size=meta['size'],st_nlink=meta['links'],st_mode=meta['mode'],st_mtime_ns=meta['mtime_ns'],st_ctime_ns=meta['ctime_ns'])
 def read(self,fd,count):
  path,offset=self.fds[fd];raw=self.data[path][offset:offset+count];self.fds[fd][1]+=len(raw)
  if self.fault==(path,'stream-mutation'):self.mtimes[path]=2
  return raw
 def close(self,fd):
  path=self.fds.pop(fd)[0];self.close_count+=1
  if self.fault==(path,'stream-close'):raise OSError('private-close-secret')
M=None
class Source:
 root=ROOT
 def __init__(self,*args):self.binding=types.SimpleNamespace(guard=types.SimpleNamespace(admission=lambda root,out:M.data.__setitem__(str(out/'admission.json'),b'{"model":true}\n')))
 def unchanged(self):pass
 def evidence(self):return {'source':'modeled'}
 def read_provider(self,*args):return {'provider':'modeled'}
class Toolchain:
 compiler=DataPath('/Compiler/bin/clang');sdk=SDK;linker=DataPath('/Compiler/bin/ld');record={'sdk_resolved':str(SDK),'version':'model compiler\n'}
 def __init__(self,source):self.environment={'PATH':'/model','SDKROOT':'/SDK','DEVELOPER_DIR':'/Compiler','LANG':'C','LC_ALL':'C'};self.resource=None
 def verify(self):
  if M.fault==(M.key(),'post-tools') and M.post:raise OSError('private-tools-secret')
  if M.fault==(M.key(),'post-environment') and M.post:self.environment['LANG']='changed'
  M.post=False;return {'tools':'modeled','record':dict(self.record)}
class Restored:
 def __init__(self,*args):pass
 def install(self):pass
 def verify(self):return {'restored':'modeled'}
 def evidence(self):return {'restore':'modeled'}
class Unclosed(BaseException):
 def __init__(self,pump,primary):self.primary=primary
class Interrupted(BaseException):
 def __init__(self,signal,**kwargs):self.signal=signal
class Pump:
 def __init__(self,directory,**kwargs):
  self.directory=directory;self._owner_closed=False;self._pending_signal=None;self.manifest=None;self.storage=None;M.current=M.key()
  if M.fault==(M.current,'constructor'):error=OSError('private-constructor-secret');error.controller_owner_failure={};raise error
 def spawn(self,label,argv,*,cwd,env,**kwargs):
  check('explicit unchanged spawn policy '+M.current,all(kwargs[k] is v for k,v in dict(stdin_pipe=False,start_new_session=True,observe_exit=False,reap_after_finalizers=False).items()))
  stdout,stderr=M.emulate(label,argv,self.directory.parent);args=model_ns['model'](stdout,stderr,label=label,argv=tuple(argv),cwd=str(cwd),capture=str(self.directory),clock_start=100+len(M.commands)*1000);self.manifest=json.loads(args[0]);capture_reader.verify(*args)
  proc=self.manifest['processes'][0];self.row=copy.deepcopy(proc);self.row['buffers']={'stdout':bytearray(stdout),'stderr':bytearray(stderr)}
  for name,raw in (('stdout',stdout),('stderr',stderr)):M.data[proc['files'][name]['path']]=raw
  return self.row
 def wait_until(self,*args):return True
 def capture_complete(self,*args):return True
 @property
 def final_manifest_storage(self):return copy.deepcopy(self.storage)
 @property
 def final_manifest(self):return copy.deepcopy(self.manifest)
def finish(pump,*args):
 M.finalizations+=1;pump._owner_closed=True
 if pump.manifest is None:pump.manifest={'kind':'model_failure','processes':[],'ticks':[]}
 pump.storage={};M.publish(pump.manifest,pump.directory.parent/'manifest.json',pump.storage);M.post=True;return copy.deepcopy(pump.manifest)
ns=dict(Path=DataPath,BASE=BASE,require=require,sha=sha,copy=copy,json=json,re=re,stat=stat,sys=sys,NS=10**9,MAX_FILE=1024**3,MAX_HELPER_DEPENDENCIES=512,MAX_RESOLUTION_RECEIPT=32*1024**2,
 dependency_words=words,build_argv=argv_plan,command_deadline=deadline,capture_policy=policy,
 Toolchain=Toolchain,RestoredFiles=Restored,provider_entries=lambda p:[],local_path=lambda *a:None,
 admission=types.SimpleNamespace(SourceAdmission=Source,ROOT=ROOT),owner=types.SimpleNamespace(OwnedPump=Pump,UnclosedOwnership=Unclosed,ControllerInterrupted=Interrupted),
 io=types.SimpleNamespace(check_owner_manifest=lambda *a,**k:None),observer_paths=lambda:[BASE/'native_controller.py'])
functions=['dependency_resolution','dep_paths','helper_resolution_value','publish_helper_resolution','snapshots','command_environment','command_environment_digest','command_environment_sha','stream_snapshot','publication_failure_metadata','construction_failure_metadata','bounded_command_failure_text','command_failure_custody','safe_command_failure_custody','completed_capture_reference','completed_command_entries','helper_commands_public','owned_command','_build_helpers_for','build_helpers','build_held_writer','prepare','prepared_unchanged']
exec(compile(ast.Module(body=[defs[n] for n in functions],type_ignores=[]),'<trusted-producer-with-data-models>','exec'),ns)
observer_defs={n.name:n for n in ast.parse((B/'observer_file.py').read_bytes()).body if isinstance(n,ast.FunctionDef)}
def retain(source,toolchain,payload,helpers,observer,output,*,resource_raw):return dict(files=Restored(),documents={},storage={},root=str(output))
ns['retain_inputs']=retain
real_build={name:ns[name] for name in ('build_helpers','build_held_writer')}
def wrapped(name):
 def call(*a,**kw):M.ledgers={k:v for k,v in kw.items() if type(v) is dict};return real_build[name](*a,**kw)
 return call
for name in real_build:ns[name]=wrapped(name)
def reset(fault=None):
 global M
 M=Model(fault);DataPath.mapping={};DataPath.queries=[];M.data[str(BASE/'native_controller.py')]=raw
 for name in ('query_identity','owned_fixture','owned_held_writer'):M.data[str(BASE/(name+'.c'))]=b'modeled C source'
 M.data[str(SDK/'header.h')]=b'SDK';M.data[str(RESOURCE/'resource.h')]=b'resource'
 fake_os=types.SimpleNamespace(environ={},path=types.SimpleNamespace(lexists=lambda p:str(p) in M.data),open=M.open,fstat=M.fstat,read=M.read,close=M.close,**{k:getattr(os,k) for k in ('O_RDONLY','O_NOFOLLOW','O_NONBLOCK','O_CLOEXEC')})
 fns={'os':fake_os,'sys':sys};exec(compile(ast.Module(body=[observer_defs['identity'],observer_defs['close_descriptor']],type_ignores=[]),'<trusted-file-methods-with-modeled-descriptors>','exec'),fns)
 ns['os']=fake_os;ns['files']=types.SimpleNamespace(snapshot=M.snapshot,identity=fns['identity'],close_descriptor=fns['close_descriptor']);ns['publication']=types.SimpleNamespace(publish=M.publish,readback=M.readback)
 ns['product']=types.SimpleNamespace(reports=types.SimpleNamespace(_contract=lambda:None,macho=types.SimpleNamespace(image_metadata=lambda body:M.image_checks.append(len(body)))),exit_binding=types.SimpleNamespace(verify=lambda:None),status=types.SimpleNamespace(verify_binding=lambda:None),phase=types.SimpleNamespace(unique_object=lambda pairs:dict(pairs)),finish_owned=finish)
def prepare(fault=None):reset(fault);return ns['prepare'](archive='model',metadata='model',job='model',output=OUT)
def refuses(label,fn):
 caught=None
 try:fn()
 except Exception as e:caught=e
 check(label,caught is not None);return caught
context=prepare();public=ns['prepared_unchanged'](context);check('complete producer/public reference counts',len(context['command_values'])==len(context['command_storage'])==len(context['command_attempts'])==10 and len(context['resource_values'])==len(context['resource_storage'])==len(context['resource_attempts'])==2 and len(M.commands)==10)
check('public block copied and no private raw capture',public['helper_commands']==context['helper_commands'] and public['helper_commands'] is not context['helper_commands'] and 'private-capture-marker' not in json.dumps(public) and 'command_values' not in public)
check('all modeled stream descriptors closed',not M.fds)
check('raw resource spelling retained before normalization',all('/./' in e['receipt']['raw_decoded'] for e in context['resource_values'].values()))
check('one strict resource resolve per group',sum(path.startswith('/resource-alias/') for path in DataPath.queries)==2)
check('same required maps cross both groups',all(context[name] is M.ledgers[name] for name in ('command_values','command_storage','command_attempts','resource_values','resource_storage','resource_attempts')))
for key,entry in context['command_values'].items():
 value=entry['receipt'];check('original outcome and pub refs '+key,value['owner_manifest']==entry['outcome']['storage'] and value['caller_returned'] is True and value['environment_sha256']==context['helper_commands']['environment_sha256'])
 check('no private bytes in command receipt '+key,'private-capture-marker' not in json.dumps(value))
for key in policy.COMMAND_KEYS:
 for phase in ('owner-before-link','owner-after-link','owner-cleanup','owner-readback','command-before-link','command-after-link','command-cleanup','command-readback','post-observer','post-tools','post-environment','constructor','command-fail'):
  error=refuses('failure '+key+'/'+phase,lambda key=key,phase=phase:prepare((key,phase)));custody=error.native_preparation_custody['command_capture']
  check('attempt retained '+key+'/'+phase,key in custody['command_attempted_keys'] and custody['commands'][key]['stage']!='complete')
  check('private failures and streams not exported '+key+'/'+phase,all(word not in json.dumps(error.native_preparation_custody) for word in ('private-capture-marker','private-publication-secret','private-cleanup-secret','private-tools-secret','private-readback-secret','private-constructor-secret','private-command-secret')))
  if phase.startswith('command-') and phase!='command-fail':check('original outcome before command publication '+key, 'outcome' in M.ledgers['command_values'][key])
  if phase in ('post-observer','post-tools','post-environment'):check('original return preserved before postcheck '+key,'outcome' in M.ledgers['command_values'][key] and key not in M.ledgers['command_storage'])
for group,_ in policy.GROUPS:
 for phase in ('resource-before-link','resource-after-link','resource-cleanup','resource-readback','invalid-resource-utf8'):
  error=refuses('resource failure '+group+'/'+phase,lambda group=group,phase=phase:prepare((group,phase)));c=error.native_preparation_custody['command_capture'];check('resource attempt retained '+group+'/'+phase,group in c['resource_attempted_keys'] and c['resources'][group]['stage']!='complete')
# Current readback uses original caller values and refuses byte/metadata/key/reference changes.
for mode in ('stream','stream-mutation','stream-close','command-value','owner-value','command-ref','resource-value','missing-ledger','environment'):
 c=prepare();key=policy.COMMAND_KEYS[0];entry=c['command_values'][key];path=entry['receipt']['stdout']['path']
 if mode=='stream':M.data[path]=b'changed'
 elif mode in ('stream-mutation','stream-close'):M.fault=(path,mode)
 elif mode=='command-value':entry['receipt']['caller_returned']=False
 elif mode=='owner-value':entry['outcome']['manifest']['processes'][0]['pid']+=1
 elif mode=='command-ref':c['helper_commands']['commands'][key]['inode']+=1
 elif mode=='resource-value':c['resource_values']['helpers']['receipt']['canonical_resource']='/foreign'
 elif mode=='missing-ledger':c['command_values'].pop(key)
 else:c['toolchain'].environment['LANG']='changed'
 refuses('prepared readback mutation '+mode,lambda c=c:ns['prepared_unchanged'](c));check('readback descriptors closed '+mode,not M.fds)
# I inspect required-ledger propagation and refusal before modeled side effects.
ledger_names=('resolution_values','resolution_storage','command_values','command_storage','command_attempts','resource_values','resource_storage','resource_attempts')
for name in ('build_helpers','build_held_writer'):
 for missing in ledger_names:
  reset();kwargs={n:{} for n in ledger_names if n!=missing};kwargs['observer']={'model':{}}
  error=refuses('required keyword '+name+'/'+missing,lambda name=name,kwargs=kwargs:real_build[name](Source(),Toolchain(None),OUT,**kwargs))
  check('missing ledger refuses before side effects '+name+'/'+missing,type(error) is TypeError and not M.commands and not M.directories)
for i,left in enumerate(ledger_names):
 for right in ledger_names[i+1:]:
  reset();kwargs={n:{} for n in ledger_names};kwargs[right]=kwargs[left];kwargs['observer']={'model':{}}
  refuses('aliased ledgers '+left+'/'+right,lambda kwargs=kwargs:real_build['build_helpers'](Source(),Toolchain(None),OUT,**kwargs))
  check('ledger alias refuses before effects '+left+'/'+right,not M.commands and not M.directories)
# I model descriptor reads at zero/exact stream cap, overflow and error frontiers.
for size,accepted in ((0,True),(1,True),(policy.MAX_STREAM,True),(policy.MAX_STREAM+1,False)):
 reset();path=DataPath('/capture/stdout');M.data[str(path)]=b'x'*size
 if accepted:
  data,meta=ns['stream_snapshot'](path);check('stream byte boundary '+str(size),data==M.data[str(path)] and meta['size']==size and meta['sha256']==sha(data))
 else:refuses('stream one over',lambda:ns['stream_snapshot'](path))
 check('boundary descriptor closed '+str(size),not M.fds and M.close_count==1)
for fault in ('late-growth','read-error','nonregular','negative-size'):
 reset();path=DataPath('/capture/stdout');M.data[str(path)]=b'bytes';original_read=M.read;original_stat=M.fstat
 def read(fd,count):
  if fault=='read-error':raise OSError('private-stream-read')
  if fault=='late-growth':M.data[str(path)]+=b'x'
  return original_read(fd,count)
 def fstat(fd):
  row=original_stat(fd)
  if fault=='nonregular':row.st_mode=stat.S_IFIFO|0o600
  if fault=='negative-size':row.st_size=-1
  return row
 ns['os'].read=read;ns['os'].fstat=fstat;refuses('stream frontier '+fault,lambda:ns['stream_snapshot'](path));check('stream frontier closed '+fault,not M.fds and M.close_count==1)
# These direct owner caps use modeled publication metadata, not actual FD files or parser maxima.
for fault,accepted in (('ticks-max',True),('ticks-over',False),('ticks-odd',False),('manifest-max',True),('manifest-over',False),('stream-hash',False),('stream-size',False),('identity',False),('completion',False)):
 reset();M.current='helpers:compiler-version';original_finish=ns['product'].finish_owned;original_readback=ns['publication'].readback
 def cap_finish(pump,*args):
  value=original_finish(pump,*args)
  if fault.startswith('ticks-'):value['ticks']=[value['ticks'][-1]]*(policy.MAX_TICKS+(2 if fault=='ticks-over' else -1 if fault=='ticks-odd' else 0))
  elif fault.startswith('manifest-'):pump.storage['bytes']=policy.MAX_MANIFEST+(fault=='manifest-over')
  elif fault=='stream-hash':value['processes'][0]['files']['stdout']['sha256']='0'*64
  elif fault=='stream-size':value['processes'][0]['files']['stdout']['bytes']+=1
  elif fault=='identity':value['processes'][0]['cwd']='/foreign'
  else:value['processes'][0]['terminal_ns']+=1
  return value
 ns['product'].finish_owned=cap_finish
 def metadata_readback(value,path,storage,*,limit=None):
  check('modeled owner byte cap supplied '+fault,limit==policy.MAX_MANIFEST)
 ns['publication'].readback=metadata_readback;slot={}
 action=lambda:ns['owned_command'](OUT/'compiler-version','compiler-version',['/Compiler/bin/clang','--version'],cwd=ROOT,environment={},custody=slot,seconds=60)
 if accepted:check('modeled capture cap '+fault,action()['wait_completion'] is not None)
 else:refuses('modeled capture cap refusal '+fault,action)
 check('cap check finalized '+fault,slot['owner_finalized'] is True)
# I preserve original constructor metadata privately and export bounded, message-free facts.
reset();provided=dict(cancellation_signals_deferred=True,interrupted=False,first_signal=None,first_signal_monotonic_ns=None,signal_clock_failure=False,signal_count=0,handler_restoration_errors=['private-restoration-secret'],initial_dispositions={'1':'SIG_DFL','2':'default_int_handler','15':'SIG_DFL'},initial_mask=[],finalization_complete=False,native_ownership_controls_not_checked=True)
class FailedConstructor:
 def __init__(self,*a,**kw):
  error=OSError('private-owner-constructor');error.controller_owner_failure=provided;raise error
ns['owner'].OwnedPump=FailedConstructor;slot={};error=refuses('constructor metadata retained',lambda:ns['owned_command'](OUT,'model',[],cwd=ROOT,environment={},custody=slot));check('original constructor value identity',slot['construction_metadata'] is provided and error.controller_owner_failure is provided)
projected=ns['command_failure_custody']({policy.COMMAND_KEYS[0]:dict(stage='owned-command',directory=str(OUT),owner=slot)},{},{},{})
check('bounded constructor facts exported',projected['commands'][policy.COMMAND_KEYS[0]]['construction_metadata']['restoration_error_count']==1 and 'private-restoration-secret' not in json.dumps(projected))
ns['owner'].OwnedPump=Pump
for bad in ({'bytes':2**128,'path':'x'*8193},{'bytes':object(),'error':'private-error'}):
 value=ns['publication_failure_metadata'](bad);check('bounded publication failure projection',value['metadata_fields_omitted'] is True and 'private-error' not in json.dumps(value))
# I verify both image snapshots use the same policy argument before the modeled image parser.
reset();context=ns['prepare'](archive='model',metadata='model',job='model',output=OUT);original_snapshot=M.snapshot;image_paths={row['path'] for row in context['helpers'].values()};image_limits=[]
def image_snapshot(path,limit,**kw):
 if str(path) in image_paths:image_limits.append(limit)
 return original_snapshot(path,limit,**kw)
ns['files'].snapshot=image_snapshot;ns['prepared_unchanged'](context);check('three readback image caps',image_limits==[policy.MAX_HELPER_IMAGE]*3)
check('build image cap precedes image metadata call',"files.snapshot(target,capture_policy.MAX_HELPER_IMAGE,executable=True)" in raw.decode() and len(M.image_checks)==3)

check('shared image bounds and parser bounds',policy.MAX_HELPER_IMAGE==64*1024**2 and policy.MAX_STREAM==capture_reader.MAX_STREAM and policy.MAX_MANIFEST==capture_reader.MAX_MANIFEST and policy.MAX_TICKS==capture_reader.MAX_TICKS)
check('Puck unchanged',sha((B.parents[4]/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
# I establish the old projection replacement and current original-error preservation with actual prepare ASTs.
old_defs={node.name:node for node in ast.parse(before).body if isinstance(node,(ast.FunctionDef,ast.ClassDef))};old_prepare_ns=dict(ns);exec(compile(ast.Module(body=[old_defs['prepare']],type_ignores=[]),'<trusted-old-prepare-projection-countermodel>','exec'),old_prepare_ns)
def throw(error):
 def call(*a,**kw):raise error
 return call
primary=RuntimeError('private-primary');secondary=OSError('private-secondary');reset();old_prepare_ns.update(ns);exec(compile(ast.Module(body=[old_defs['prepare']],type_ignores=[]),'<trusted-old-prepare-projection-countermodel>','exec'),old_prepare_ns);old_prepare_ns['admission']=types.SimpleNamespace(SourceAdmission=throw(primary),ROOT=ROOT);old_prepare_ns['command_failure_custody']=throw(secondary);caught=None
try:old_prepare_ns['prepare'](archive='model',metadata='model',job='model',output=OUT)
except BaseException as error:caught=error
check('old actual prepare replaces primary on projection failure',caught is secondary)
for original in (RuntimeError('private-primary'),KeyboardInterrupt('private-primary'),SystemExit(37)):
 for projection in (RuntimeError('private-projection'),KeyboardInterrupt('private-projection'),SystemExit(41),MemoryError('private-projection')):
  reset();original_admission=ns['admission'];original_projection=ns['command_failure_custody'];ns['admission']=types.SimpleNamespace(SourceAdmission=throw(original),ROOT=ROOT);ns['command_failure_custody']=throw(projection);caught=None
  try:ns['prepare'](archive='model',metadata='model',job='model',output=OUT)
  except BaseException as error:caught=error
  finally:ns['admission']=original_admission;ns['command_failure_custody']=original_projection
  check('current prepare keeps exact primary '+type(original).__name__+'/'+type(projection).__name__,caught is original and caught.native_preparation_custody['command_capture']=={'projection_failed':True})
  check('projection payload absent '+type(original).__name__+'/'+type(projection).__name__,all(word not in json.dumps(caught.native_preparation_custody) for word in ('private-primary','private-projection')))
reset();value=ns['safe_command_failure_custody']({},{},{},{});check('normal projection flag and empty frontier',value['projection_failed'] is False and value['command_attempted_keys']==[])
for text,accepted in (('',True),('x'*8192,True),('x'*8193,False),(None,False),(23,False),(True,False),(b'bytes',False)):
 actual=ns['bounded_command_failure_text'](text);check('bounded failure text '+str(type(text))+'/'+str(len(text) if type(text) in (str,bytes) else text),actual==text if accepted else actual is None)
key=policy.COMMAND_KEYS[0]
for directory in ('x'*8192,'private-directory-secret'+'x'*8193,23):
 value=ns['command_failure_custody']({key:dict(stage='known',directory=directory,owner={'stage':'returned'})},{},{},{})['commands'][key]
 check('directory projection edge '+str(type(directory)),value['directory']==directory if type(directory) is str and len(directory)<=8192 else value['directory'] is None and value['directory_metadata_omitted'] is True)
 check('no omitted directory payload','private-directory-secret' not in json.dumps(value))
# The actual passed dictionary, not just Toolchain.environment, is checked at both endpoints.
original_spawn=Pump.spawn
for mode in ('after-capture','before-next','transient-restored'):
 reset();held=[];real_snapshot=ns['files'].snapshot
 def spawn(self,label,argv,*,cwd,env,**kwargs):
  if not held:held.append(env)
  if mode=='transient-restored':
   saved=env.get('LANG');env['LANG']='private-transient';env['LANG']=saved
  result=original_spawn(self,label,argv,cwd=cwd,env=env,**kwargs)
  if mode=='after-capture':env['LANG']='private-passed-environment'
  return result
 def snapshot(path,limit,**kwargs):
  if mode=='before-next' and held and len(M.commands)==1 and M.key()==policy.COMMAND_KEYS[1]:held[0]['LANG']='private-before-next'
  return real_snapshot(path,limit,**kwargs)
 Pump.spawn=spawn;ns['files'].snapshot=snapshot
 try:
  if mode=='transient-restored':
   context=ns['prepare'](archive='model',metadata='model',job='model',output=OUT);check('restored intermediate mutation is explicitly unclaimed',len(M.commands)==10 and context['native_execution_approved'] is False)
  else:
   error=refuses('passed environment endpoint '+mode,lambda:ns['prepare'](archive='model',metadata='model',job='model',output=OUT));check('no later native command after passed env refusal '+mode,len(M.commands)==1 and M.finalizations==1 and not M.fds)
   if mode=='after-capture':check('original outcome retained before passed env refusal','outcome' in M.ledgers['command_values'][key] and key not in M.ledgers['command_storage'])
   check('passed environment not exported '+mode,'private-' not in json.dumps(error.native_preparation_custody))
 finally:Pump.spawn=original_spawn
# Exact private key sets and original-object correspondence refuse before public projection.
base_context=prepare()
def project(context):return ns['helper_commands_public'](context['toolchain'],*(context[name] for name in ('command_values','command_storage','command_attempts','resource_values','resource_storage','resource_attempts')))
check('new completed private projection positive',project(base_context)==base_context['helper_commands'])
selectors={
 'entry':lambda c:c['command_values'][key],
 'outcome':lambda c:c['command_values'][key]['outcome'],
 'attempt':lambda c:c['command_attempts'][key],
 'owner':lambda c:c['command_attempts'][key]['owner'],
 'command-storage':lambda c:c['command_storage'][key],
 'owner-storage':lambda c:c['command_values'][key]['outcome']['storage'],
 'resource-value':lambda c:c['resource_values']['helpers'],
 'resource-attempt':lambda c:c['resource_attempts']['helpers'],
 'resource-storage':lambda c:c['resource_storage']['helpers']}
for label,select in selectors.items():
 for field in tuple(select(base_context)):
  c=copy.deepcopy(base_context);select(c).pop(field);refuses('completed missing private key '+label+'/'+field,lambda c=c:project(c))
 c=copy.deepcopy(base_context);select(c)['private-extra']=None;refuses('completed unknown private key '+label,lambda c=c:project(c))
for field in ('observer_before','observer_after','tools_before','tools_after'):
 c=copy.deepcopy(base_context);c['command_values'][key][field]=copy.deepcopy(c['command_values'][key][field]);refuses('original observation object replaced '+field,lambda c=c:project(c))
for mode in ('owner-storage-object','wait','owner-finalized','owner-stage','attempt-stage','published-int','published-false','nlink-bool','bytes-zero','sha-noncanonical'):
 c=copy.deepcopy(base_context);entry=c['command_values'][key];attempt=c['command_attempts'][key]
 if mode=='owner-storage-object':entry['outcome']['storage']=dict(entry['outcome']['storage'])
 elif mode=='wait':entry['outcome']['wait_completion']=(0,0)
 elif mode=='owner-finalized':attempt['owner']['owner_finalized']=1
 elif mode=='owner-stage':attempt['owner']['stage']='checking-capture'
 elif mode=='attempt-stage':attempt['stage']='publishing-receipt'
 elif mode=='published-int':c['command_storage'][key]['published']=1
 elif mode=='published-false':c['resource_storage']['helpers']['published']=False
 elif mode=='nlink-bool':c['command_storage'][key]['nlink']=True
 elif mode=='bytes-zero':c['resource_storage']['helpers']['bytes']=0
 else:c['command_storage'][key]['sha256']='A'*64
 refuses('completed private relation '+mode,lambda c=c:project(c))
# A valid zero-byte raw stream is still admitted; only JSON publications stay positive.
check('empty stream behavior preserved',base_context['command_values'][key]['outcome']['stderr']==b'' and project(base_context)['commands'][key]['bytes']>0)
for env in ({'LANG':'C'},{},{'PATH':'/model','LC_ALL':'C'}):check('shared environment digest encoding',ns['command_environment_digest'](env)==sha(json.dumps(env,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()))
for env in ({'UNKNOWN':'x'},{'LANG':True},{'LANG':'x\0secret'},[],None):refuses('invalid passed environment shape '+str(type(env)),lambda env=env:ns['command_environment_digest'](env))

print(json.dumps(dict(kind='helper_producer_hardening_source_models',count=len(checks),checks=checks,public_helper_commands=public['helper_commands'],source_sha256=sha(raw),actual_producer_ASTs_with_modeled_IO=True,full_controller_import_executed=False,actual_owner_or_Popen_constructed=False,actual_descriptors_created=False,temporary_FD_models_created=False,strict_reader_successor_integrated=False,ten_command_reader_integrated=False,native_execution=False,release_accepted=False),sort_keys=True))
