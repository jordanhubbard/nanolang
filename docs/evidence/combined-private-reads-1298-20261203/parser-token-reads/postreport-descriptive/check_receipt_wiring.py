"""I exercise trusted producer ASTs with data-only commands, paths and publication."""
import ast,copy,hashlib,importlib.util,json,os,re,shlex,sys,types
from pathlib import Path,PurePosixPath
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,value):
 if not value:raise RuntimeError('I fail my receipt wiring control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
words=load('helper_dependencies');reader=load('reader_dependency_resolution')
raw=(B/'native_controller.py').read_bytes();defs={n.name:n for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
delta=json.loads((B/'receipt-wiring-delta.json').read_bytes());before=(B/delta['archive']).read_bytes()
check('exact producer epochs',sha(raw)==delta['after_sha256'] and sha(before)==delta['before_sha256'])
inverse=raw.decode()
for i,row in enumerate(reversed(delta['replacements'])):
 check('unique byte inverse '+str(i),inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('complete producer byte inverse',inverse.encode()==before)
changed={'_build_helpers_for','build_helpers','build_held_writer','prepare','prepared_unchanged'}
for node in ast.parse(before).body:
 if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name not in changed and node.name!='dep_paths':
  check('unchanged AST '+node.name,ast.dump(node,include_attributes=False)==ast.dump(defs[node.name],include_attributes=False))
old_wrapper=next(n for n in ast.parse(before).body if isinstance(n,ast.FunctionDef) and n.name=='dep_paths')
check('legacy wrapper changes only its stale docstring',ast.dump(ast.Module(body=old_wrapper.body[1:],type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=defs['dep_paths'].body[1:],type_ignores=[]),include_attributes=False))
for name in ('_build_helpers_for','build_helpers','build_held_writer'):
 n=defs[name];kw=dict(zip((a.arg for a in n.args.kwonlyargs),n.args.kw_defaults))
 check('required ledgers '+name,kw['resolution_values'] is None and kw['resolution_storage'] is None)
check('builder uses core twice without wrapper',sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='dependency_resolution' for n in ast.walk(defs['_build_helpers_for']))==2 and not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='dep_paths' for n in ast.walk(defs['_build_helpers_for'])))
class Refusal(RuntimeError):pass
def require(ok,reason):
 if not ok:raise Refusal('I refuse '+reason+'.')
class DataPath(PurePosixPath):
 mapping={};queries=[];directories=[]
 def resolve(self,strict=False):
  require(strict is True,'a non-strict modeled resolution');type(self).queries.append(str(self))
  answer=type(self).mapping.get(str(self),str(self))
  if type(answer) is list:answer=answer.pop(0)
  if isinstance(answer,BaseException):raise answer
  return type(self)(answer)
 def mkdir(self,**kwargs):type(self).directories.append((str(self),kwargs))
ROOT=DataPath('/repo');OUT=ROOT/'preparation';SDK=DataPath('/SDK');RESOURCE=DataPath('/Compiler/lib/clang/99');BASE=DataPath('/observer')
NAMES=('query_identity','owned_fixture','owned_held_writer');STAGES=('preprocess','compile')
class Model:
 def __init__(self,fail=None):
  self.data={};self.events=[];self.commands=[];self.publications={};self.next_inode=1;self.fail=fail;self.ledger_pairs=[];self.originals={};self.snapshots=[]
 def metadata(self,path,body):
  # I use stable descriptive identities for modeled bytes only.
  return dict(path=str(path),sha256=sha(body),bytes=len(body),device=7,inode=int(sha(str(path).encode())[:12],16),links=1,mode=0o100700)
 def snapshot(self,path,limit,**kwargs):
  path=str(path);self.snapshots.append((path,limit,kwargs))
  require(path in self.data,'an absent modeled file');body=self.data[path];require(len(body)<=limit,'a modeled snapshot overflow')
  return body,self.metadata(path,body)
 def publish(self,value,path,storage,*,limit=None):
  path=str(path);receipt=type(value) is dict and value.get('kind')=='helper_dependency_resolution';key=value['helper']+':'+value['stage'] if receipt else path
  body=(json.dumps(value,indent=2)+'\n').encode()
  if receipt:
   values,slots=self.ledger_pairs[-1];check('registered original value before publish '+key,values[key] is value and slots[key] is storage)
   self.originals[key]=value
  storage.update(path=path,published=False,error=None,temporary_path=str(DataPath(path).parent/'.owned-capture-model'),temporary_removed=False,nlink=None)
  self.events.append(('publish',key))
  if self.fail==(key,'interrupt'):raise self.interrupt
  if self.fail==(key,'before-link'):storage['error']='modeled before-link';raise OSError('private modeled link error')
  require(limit is None or len(body)<=limit,'a modeled publication bound')
  storage.update(bytes=len(body),sha256=sha(body),device=7,inode=self.next_inode);self.next_inode+=1
  storage.update(published=True,nlink=2);self.data[path]=body;self.publications[path]=(value,storage)
  if self.fail==(key,'after-link'):storage['error']='modeled after-link';raise OSError('private modeled post-link error')
  if self.fail==(key,'cleanup'):storage['temporary_cleanup_error']='modeled cleanup';raise OSError('private modeled cleanup error')
  storage.update(temporary_removed=True,nlink=1)
 def readback(self,value,path,storage,*,limit=None):
  path=str(path);key=value.get('helper','')+':'+value.get('stage','') if type(value) is dict else ''
  self.events.append(('readback',key))
  if self.fail==(key,'readback'):raise OSError('private modeled readback error')
  body=(json.dumps(value,indent=2)+'\n').encode()
  require(storage['path']==path and storage['published'] is True and storage['error'] is None and storage['temporary_removed'] is True and storage['nlink']==1,'unclean modeled publication')
  require(storage['sha256']==sha(body) and storage['bytes']==len(body) and self.data[path]==body,'changed modeled publication bytes')
  require(limit is None or len(body)<=limit,'a modeled readback bound')
  self.publications[path]=(value,storage)
 def command(self,directory,label,argv,**kwargs):
  self.commands.append((label,tuple(argv)));self.events.append(('command',label))
  if self.fail==(label,'command'):raise OSError('private modeled command error')
  if self.fail==(label,'interrupt'):raise self.interrupt
  if label=='compiler-version':return dict(stdout=b'model compiler\n')
  if label=='compiler-resources':return dict(stdout=(str(RESOURCE)+'\n').encode())
  dep=DataPath(argv[argv.index('-MF')+1]);name=dep.name.split('.')[0];source=BASE/(name+'.c')
  # I retain differing raw alias spellings with the same canonical closure.
  aliases=[str(BASE/(name+'-alias.c')),str(SDK/'./alias.h'),str(RESOURCE/'other.h')]
  if '-MD' in argv:aliases[1]=str(SDK/'different-alias.h')
  body=('owned-helper: '+' '.join(shlex.quote(x) for x in aliases)+'\n').encode()
  if self.fail==(label,'dependency-refusal'):body=b'owned-helper: relative\n'
  self.data[str(dep)]=body;DataPath.mapping[aliases[0]]=str(source);DataPath.mapping[aliases[1]]=str(SDK/'canonical.h')
  if '-o' in argv:self.data[argv[argv.index('-o')+1]]=b'modeled Mach-O bytes, never executed'
  return dict(stdout=b'')
class Source:
 root=ROOT
 def __init__(self,*args):
  self.binding=types.SimpleNamespace(guard=types.SimpleNamespace(admission=lambda root,out:M.data.__setitem__(str(out/'admission.json'),b'{"modeled":true}\n')))
 def unchanged(self):return None
 def evidence(self):return dict(source='modeled')
 def read_provider(self,*args):return dict(provider='modeled')
class Toolchain:
 compiler=DataPath('/Compiler/bin/clang');sdk=SDK;linker=DataPath('/Compiler/bin/ld');environment={'PATH':'/model'};record={'version':'model compiler\n','sdk_resolved':str(SDK)}
 def __init__(self,source):self.resource=None
 def verify(self):return dict(tools='modeled')
class Restored:
 def __init__(self,*args):pass
 def install(self):return None
 def verify(self):return dict(restored='modeled')
 def evidence(self):return dict(intent='modeled')
M=None
ns=dict(Path=DataPath,BASE=BASE,require=require,sha=sha,copy=copy,json=json,re=re,
 dependency_words=words,MAX_HELPER_DEPENDENCIES=512,MAX_RESOLUTION_RECEIPT=32*1024*1024,MAX_FILE=1024**3,
 os=types.SimpleNamespace(fsdecode=os.fsdecode,environ={},path=types.SimpleNamespace(lexists=lambda p:False)),
 Toolchain=Toolchain,RestoredFiles=Restored,provider_entries=lambda p:[],local_path=lambda *a:None,
 admission=types.SimpleNamespace(SourceAdmission=Source,ROOT=ROOT),
 product=types.SimpleNamespace(reports=types.SimpleNamespace(_contract=lambda:None,macho=types.SimpleNamespace(image_metadata=lambda raw:None)),exit_binding=types.SimpleNamespace(verify=lambda:None),status=types.SimpleNamespace(verify_binding=lambda:None),phase=types.SimpleNamespace(unique_object=lambda pairs:dict(pairs))),
 observer_paths=lambda:[BASE/'native_controller.py'])
functions=['dependency_resolution','dep_paths','helper_resolution_value','publish_helper_resolution','snapshots','_build_helpers_for','build_helpers','build_held_writer','prepare','prepared_unchanged']
exec(compile(ast.Module(body=[defs[n] for n in functions],type_ignores=[]),'<trusted-producer-receipt-wiring-with-data-models>','exec'),ns)
def retain(source,toolchain,payload,helpers,observer,output,*,resource_raw):
 return dict(files=Restored(),roles={},documents={},storage={},root=str(output))
ns['retain_inputs']=retain
# I wrap only the top-level build calls to observe required ledger identity. The actual builders run unchanged.
real_build={name:ns[name] for name in ('build_helpers','build_held_writer')}
def wrapped(name):
 def call(*args,**kwargs):
  M.ledger_pairs.append((kwargs['resolution_values'],kwargs['resolution_storage']))
  return real_build[name](*args,**kwargs)
 return call
for name in real_build:ns[name]=wrapped(name)
def reset(fail=None):
 global M
 M=Model(fail);DataPath.mapping={};DataPath.queries=[];DataPath.directories=[]
 M.data[str(BASE/'native_controller.py')]=raw
 M.data[str(SDK/'canonical.h')]=b'modeled SDK header';M.data[str(RESOURCE/'other.h')]=b'modeled resource header'
 for name in NAMES:M.data[str(BASE/(name+'.c'))]=('trusted modeled '+name).encode()
 ns['files']=types.SimpleNamespace(snapshot=M.snapshot);ns['publication']=types.SimpleNamespace(publish=M.publish,readback=M.readback);ns['owned_command']=M.command
 return M
def prepare(fail=None):
 reset(fail);return ns['prepare'](archive='model',metadata='model',job='model',output=OUT)
def refuses(name,action,kind=Exception):
 try:action()
 except kind as e:check(name,True);return e
 raise RuntimeError('I accepted '+name)
context=prepare();values=context['helper_resolution_values'];storage=context['helper_resolution_storage'];helpers=context['helpers']
check('six exact ledger slots',set(values)==set(storage)=={name+':'+stage for name in NAMES for stage in STAGES})
check('same maps passed to both builder groups',len(M.ledger_pairs)==2 and all(a is values and b is storage for a,b in M.ledger_pairs))
check('original values retained',all(values[k] is M.originals[k] for k in values))
check('unchanged ten preparatory commands',len(M.commands)==10 and [label for label,argv in M.commands].count('compiler-version')==2 and [label for label,argv in M.commands].count('compiler-resources')==2)
for name in NAMES:
 row=helpers[name];folder='held-helper' if name=='owned_held_writer' else 'helpers'
 check('public row keys '+name,set(row)=={'path','image','source','dependencies','preprocess_dep_sha256','compile_dep_sha256','argv','compiler_resource_root','dependency_resolution'})
 check('compiler resource root '+name,row['compiler_resource_root']==str(RESOURCE))
 for stage,suffix in [('preprocess','before'),('compile','after')]:
  key=name+':'+stage;ref=row['dependency_resolution'][stage];value=values[key];path=OUT/folder/(name+'.'+suffix+'.resolution.json');dep=M.data[str(OUT/folder/(name+'.'+suffix+'.d'))]
  check('fixed path '+key,ref['path']==str(path))
  check('reference deep copy '+key,ref==storage[key] and ref is not storage[key])
  check('exact successful storage keys '+key,set(ref)=={'path','published','error','temporary_path','temporary_removed','nlink','bytes','sha256','device','inode'})
  check('same strict observation rows '+key,value['tokens']==[dict(raw=word,resolved=str(DataPath.mapping.get(str(DataPath(word)),str(DataPath(word))))) for word in words.tokenize(dep)])
  result=reader.verify(dep,M.data[str(path)],name,stage,row['source']['path'],str(SDK),str(RESOURCE),tuple(sorted(row['dependencies'])))
  check('actual pure body reader '+key,result.reported_token_path_relations_match and not result.prepared_caller_binding_checked and not result.publication_caller_outcome_checked and not result.source_host_authenticated and not result.native_execution)
check('one resolve per raw token plus fixed source/resource queries',len(DataPath.queries)==23 and sum(p==str(RESOURCE) for p in DataPath.queries)==2)
queries_before_readback=list(DataPath.queries)
readback=ns['prepared_unchanged'](context)
check('prepared readback never resolves again',DataPath.queries==queries_before_readback)
check('prepared success public helpers only',readback['helpers']==helpers and readback['helpers'] is not helpers and 'helper_resolution_values' not in readback and 'helper_resolution_storage' not in readback)
check('before/after raw spellings may differ',all(values[n+':preprocess']['tokens']!=values[n+':compile']['tokens'] for n in NAMES))
check('all raw files rehashed at original cap',len([p for p,limit,kw in M.snapshots if p.endswith('.d') and limit==8*1024*1024])==12)
check('all receipt reads retain original values',all(M.publications[slot['path']][0] is values[k] for k,slot in storage.items()))
# Every stage and every publication failure frontier keeps the attempted slot, even without returned helper rows.
for i,key in enumerate(name+':'+stage for name in NAMES for stage in STAGES):
 for phase in ('before-link','after-link','cleanup','readback'):
  error=refuses('publication refusal '+key+'/'+phase,lambda key=key,phase=phase:prepare((key,phase)))
  custody=error.native_preparation_custody;slots=custody['helper_resolution_storage'];attempted=custody['helper_resolution_attempted_keys'];published=custody['helper_resolution_published_keys']
  check('attempted slot retained '+key+'/'+phase,len(slots)==i+1 and key in slots and set(attempted)==set(slots))
  check('published set exact '+key+'/'+phase,set(published)=={k for k,s in slots.items() if s.get('published') is True} and (key in published)==(phase!='before-link'))
  check('failure never returns private values '+key+'/'+phase,'helper_resolution_values' not in custody and custody['full_entry_point_must_not_continue'] is True and custody['product_attempted'] is False)
  check('no continuation after refusal '+key+'/'+phase,M.events[-1]==(('readback',key) if phase=='readback' else ('publish',key)))
# Later command failure retains all earlier publications.
for label,expected in [('owned-fixture-dependencies',2),('owned-held-writer-build',5)]:
 error=refuses('later helper command refusal '+label,lambda label=label:prepare((label,'command')))
 check('earlier receipts retained '+label,len(error.native_preparation_custody['helper_resolution_storage'])==expected)
# Actual new core error subtype crosses preparation unchanged and gets failure custody.
error=refuses('dependency refusal at caller',lambda:prepare(('query-identity-dependencies','dependency-refusal')),words.DependencyRefusal)
check('dependency refusal is RuntimeError with no success',isinstance(error,RuntimeError) and error.native_preparation_custody['helper_resolution_attempted_keys']==[])
for error_type in (KeyboardInterrupt,SystemExit):
 reset(('owned-fixture-build','interrupt'));sentinel=error_type('private interrupt');M.interrupt=sentinel
 raised=refuses('interrupt propagated '+error_type.__name__,lambda:ns['prepare'](archive='m',metadata='m',job='m',output=OUT),error_type)
 check('interrupt identity and ledger custody '+error_type.__name__,raised is sentinel and len(raised.native_preparation_custody['helper_resolution_storage'])==3)
for error_type in (KeyboardInterrupt,SystemExit):
 reset(('owned_held_writer:compile','interrupt'));sentinel=error_type('private publication interrupt');M.interrupt=sentinel
 raised=refuses('publication interrupt '+error_type.__name__,lambda:ns['prepare'](archive='m',metadata='m',job='m',output=OUT),error_type)
 custody=raised.native_preparation_custody
 check('publication interrupt identity and attempted slot '+error_type.__name__,raised is sentinel and len(custody['helper_resolution_attempted_keys'])==6 and len(custody['helper_resolution_published_keys'])==5)
# New keyword arguments cannot silently skip custody.
for function in ('build_helpers','build_held_writer'):
 reset();refuses('missing required ledgers '+function,lambda function=function:real_build[function](Source(),Toolchain(None),OUT,observer={'model':{}}),TypeError)
# Missing/duplicate/crossed maps and tampering all refuse with fresh contexts.
for field in ('helper_resolution_values','helper_resolution_storage'):
 for mode in ('missing','extra'):
  c=prepare();d=c[field];d.pop(next(iter(d))) if mode=='missing' else d.__setitem__('foreign:compile',{})
  refuses('ledger '+field+'/'+mode,lambda:ns['prepared_unchanged'](c))
for name in NAMES:
 for stage,suffix in [('preprocess','before'),('compile','after')]:
  key=name+':'+stage
  for mode in ('raw','reference','value','resource','argv','image','dependency','missing-ref'):
   c=prepare();r=c['helpers'][name];folder='held-helper' if name=='owned_held_writer' else 'helpers'
   if mode=='raw':p=str(OUT/folder/(name+'.'+suffix+'.d'));M.data[p]=M.data[p].replace(b'owned-helper',b'other-target')
   if mode=='reference':r['dependency_resolution'][stage]['inode']+=1
   if mode=='value':c['helper_resolution_values'][key]['tokens'][0]['raw']+='/changed'
   if mode=='resource':r['compiler_resource_root']='/Foreign/lib/clang/99'
   if mode=='argv':r['argv'].extend(['-isysroot',str(SDK)])
   if mode=='image':M.data[r['path']]+=b'changed'
   if mode=='dependency':M.data[str(SDK/'canonical.h')]=b'changed'
   if mode=='missing-ref':r['dependency_resolution'].pop(stage)
   refuses('prepared mutation '+key+'/'+mode,lambda:ns['prepared_unchanged'](c))
# Duplicate refusal precedes any new publication; a failed storage-only slot also blocks reuse.
for field in ('value','storage'):
 c=prepare();values=c['helper_resolution_values'];slots=c['helper_resolution_storage'];key='query_identity:preprocess'
 if field=='value':slots.pop(key)
 else:values.pop(key)
 count=len(M.events)
 refuses('duplicate '+field+' ledger',lambda:ns['publish_helper_resolution'](b'owned-helper: /observer/query_identity.c\n',(('/observer/query_identity.c','/observer/query_identity.c'),),helper='query_identity',stage='preprocess',source='/observer/query_identity.c',allowed_roots=(str(SDK),str(RESOURCE)),dependencies=('/observer/query_identity.c',),output=OUT/'helpers',resolution_values=values,resolution_storage=slots))
 check('no publish on duplicate '+field,len(M.events)==count)
# I preserve the concrete C ownership pin without executing it.
check('Puck module builder unchanged',sha((B.parents[4]/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
print(json.dumps(dict(kind='producer_receipt_wiring_data_models',count=len(checks),checks=checks,source_sha256=sha(raw),source_host_resolution_modeled=True,publication_modeled=True,full_controller_import_executed=False,temporary_FD_models_created=False,composition_optimized_modes_accepted=False,strict_prepared_reader_schema_integrated=False,full_reader_caller_integrated=False,native_execution=False,release_accepted=False),sort_keys=True))
