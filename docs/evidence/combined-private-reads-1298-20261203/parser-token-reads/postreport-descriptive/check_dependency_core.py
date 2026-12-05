"""I exercise the actual producer core AST with modeled resolution, never a host."""
import ast,copy,hashlib,importlib.util,json,os,shlex,sys
from pathlib import Path,PurePosixPath
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,value):
 if not value:raise RuntimeError('I fail dependency core control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
w=load('helper_dependencies');reader=load('reader_dependency_resolution');raw=(B/'native_controller.py').read_bytes();tree=ast.parse(raw);defs={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};delta=json.loads((B/'dependency-core-delta.json').read_bytes());before=(B/delta['archive']).read_bytes()
check('source epochs match',sha(raw)==delta['after_sha256'] and sha(before)==delta['before_sha256'])
inverse=raw.decode()
for row in reversed(delta['replacements']):check('unique whole-file inverse region',inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('exact whole-file inverse',inverse.encode()==before)
old_defs={n.name:n for n in ast.parse(before).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
for name,node in old_defs.items():
 if name!='dep_paths':check('unchanged other function/class '+name,ast.dump(node,include_attributes=False)==ast.dump(defs[name],include_attributes=False))
assigns={n.targets[0].id:n.value for n in tree.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
cap=ast.literal_eval(assigns['MAX_HELPER_DEPENDENCIES']);inventory=ast.literal_eval(assigns['RUNTIME_FILES'])
check('producer/reader dependency bound agrees',cap==reader.MAX_DEPENDENCIES==512)
check('shared tokenizer in explicit observer inventory',inventory.count('helper_dependencies.py')==1)
load_call=assigns['dependency_words'];check('fixed shared module loader',isinstance(load_call,ast.Call) and isinstance(load_call.func,ast.Name) and load_call.func.id=='load' and [ast.literal_eval(x) for x in load_call.args]==['native_dependency_words','helper_dependencies.py'])
check('publication builder still uses legacy list API only',sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='dep_paths' for n in ast.walk(defs['_build_helpers_for']))==2 and not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='dependency_resolution' for n in ast.walk(defs['_build_helpers_for'])))
class ModelRefusal(RuntimeError):pass
def require(value,reason):
 if not value:raise ModelRefusal(reason)
class ModelPath(PurePosixPath):
 mapping={};queries=[]
 def resolve(self,strict=False):
  type(self).queries.append((str(self),strict));value=type(self).mapping.get(str(self),str(self))
  if type(value) is list:value=value.pop(0)
  if isinstance(value,BaseException):raise value
  if strict is not True:raise ModelRefusal('strict required')
  return type(self)(value)
ns=dict(Path=ModelPath,dependency_words=w,require=require,MAX_HELPER_DEPENDENCIES=cap)
exec(compile(ast.Module(body=[defs['dependency_resolution'],defs['dep_paths']],type_ignores=[]),'<trusted-producer-core-with-modeled-resolution>','exec'),ns)
oracle=json.loads((B/'reader-helper-resolution-oracle.json').read_bytes());old_raw=(B/oracle['oracle_file']).read_bytes();check('frozen oracle byte identity',sha(old_raw)==oracle['oracle_source_sha256'])
old=dict(Path=ModelPath,require=require,shlex=shlex);exec(compile(old_raw,'<trusted-frozen-core-oracle>','exec'),old)
SOURCE='/observer/query_identity.c';SDK='/SDK';RESOURCE='/Compiler/lib/clang/99'
def reset(mapping):ModelPath.mapping={str(PurePosixPath(a)):(list(b) if type(b) is list else b) for a,b in mapping.items()};ModelPath.queries=[]
def invoke(body,mapping,which='core',roots=None):
 reset(mapping);roots=roots() if roots else [ModelPath(SDK),ModelPath(RESOURCE)];ok=False;value=None;error=None
 try:value=(old['dep_paths'] if which=='old' else ns['dep_paths'] if which=='wrapper' else ns['dependency_resolution'])(body,source=ModelPath(SOURCE),allowed_roots=roots);ok=True
 except BaseException as raised:error=raised
 return ok,value,error,tuple(ModelPath.queries)
def body(tokens,continued=False):return ('owned-helper: '+(' \\\n ' if continued else ' ').join(shlex.quote(x) for x in tokens)+'\n').encode()
def check_success(label,tokens,resolved,continued=False):
 packet=body(tokens,continued);mapping=dict(zip(tokens,resolved));a=invoke(packet,mapping,'old');b=invoke(packet,mapping);c=invoke(packet,mapping,'wrapper')
 check('successful original/core/wrapper '+label,a[0] and b[0] and c[0] and a[1]==b[1][0]==c[1] and type(b[1][0]) is list)
 check('same single strict observations '+label,a[3]==b[3]==c[3] and b[3]==tuple((str(ModelPath(token)),True) for token in tokens))
 check('raw spelling and exact resolved rows '+label,b[1][1]==tuple(zip(tokens,resolved)))
 receipt=dict(kind='helper_dependency_resolution',version=1,stage='preprocess',helper='query_identity',raw_bytes=len(packet),raw_sha256=sha(packet),source=SOURCE,allowed_roots=[SDK,RESOURCE],tokens=[dict(raw=x,resolved=y) for x,y in b[1][1]])
 result=reader.verify(packet,(json.dumps(receipt,indent=2)+'\n').encode(),'query_identity','preprocess',SOURCE,SDK,RESOURCE,tuple(sorted(map(str,b[1][0]))))
 check('actual pure reader consumes core rows '+label,result.reported_token_path_relations_match and not result.source_host_authenticated and not result.publication_caller_outcome_checked and not result.native_execution)
 return b
for i in range(128):
 tokens=[SOURCE,*[SDK+'/raw-'+str(i)+'-'+str(j)+'.h' for j in range(i%7+1)]];resolved=[SOURCE,*[SDK+'/canonical-'+str(j%3)+'.h' for j in range(i%7+1)]];check_success('generated '+str(i),tokens,resolved,bool(i%2))
for token in [SDK+'/./a.h',SDK+'/a/../b.h','//SDK/repeated//path.h',SDK+'/é.h',SDK+'/with space.h',SDK+'/quote".h',SDK+"/single'.h",SDK+'/back\\slash.h']:
 check_success('raw alias '+repr(token),['/observer/alias.c',token,SDK+'/other-alias.h'],[SOURCE,SDK+'/a.h',SDK+'/a.h'])
a=check_success('Path ordering edge',[SOURCE,SDK+'/a-b.h',SDK+'/a/b.h'],[SOURCE,SDK+'/a-b.h',SDK+'/a/b.h'])
check('producer Path ordering remains distinct',tuple(map(str,a[1][0]))!=tuple(sorted(map(str,a[1][0]))))
# A changing modeled target must be recorded from each original resolve, without re-querying.
tokens=[SOURCE,SDK+'/./alias.h',SDK+'//alias.h'];packet=body(tokens);mapping={SDK+'/alias.h':[SDK+'/one.h',SDK+'/two.h']}
a=invoke(packet,mapping,'old');b=invoke(packet,mapping);c=invoke(packet,mapping,'wrapper')
check('changing modeled alias preserves original observations',a[0] and b[0] and c[0] and a[1]==b[1][0]==c[1] and a[3]==b[3]==c[3] and len(b[3])==3)
check('changing modeled alias rows are same-call values',b[1][1]==((SOURCE,SOURCE),(tokens[1],SDK+'/one.h'),(tokens[2],SDK+'/two.h')))
# Concrete lists/tuples, strings and one-use iterators preserve original membership behavior.
packet=body([SOURCE,SDK+'/a.h',SDK+'/b.h'])
for label,roots in [('tuple',lambda:(ModelPath(SDK),)),('iterator',lambda:iter([ModelPath(SDK)])),('string-root',lambda:[SDK])]:
 a=invoke(packet,{},'old',roots);b=invoke(packet,{},'core',roots);check('root iterable behavior '+label,a[0]==b[0] and a[3]==b[3] and (not a[0] or a[1]==b[1][0]))
for packet in [b'',b'owned-helper:\n',b'other: /a\n',b'owned-helper: ""\n',b'owned-helper: relative.h\n',b'owned-helper: /missing.c\n',b'owned-helper: /a /a\n',b'owned-helper: /a#b\n',b'owned-helper: /a$b\n',b'owned-helper: /a:b\n',b'owned-helper: "/unclosed\n',b'owned-helper: /a\0\n',b'owned-helper: /a\xff\n']:
 a=invoke(packet,{},'old');b=invoke(packet,{});check('old refusal never becomes success',not a[0] and not b[0])
for label,error in [('missing-file',FileNotFoundError('secret source path')),('loop',RuntimeError('secret symlink loop')),('OS-error',OSError('secret too long path')),('memory',MemoryError('private'))]:
 for token in (SOURCE,SDK+'/a.h'):
  ok,value,caught,queries=invoke(body([SOURCE,SDK+'/a.h']),{token:error})
  check('private ordinary resolve error '+label+' '+token,not ok and value is None and type(caught) is w.DependencyRefusal and caught.args==('I refuse my helper dependency words.',) and caught.__cause__ is None and caught.__context__ is None and caught.__suppress_context__ is False)
  check('no later resolution after error '+label+' '+token,len(queries)==(1 if token==SOURCE else 2))
for error in (KeyboardInterrupt('private'),SystemExit(29)):
 ok,value,caught,queries=invoke(body([SOURCE,SDK+'/a.h']),{SOURCE:error});check('interrupt identity '+type(error).__name__,not ok and value is None and caught is error and len(queries)==1)
for token in [SDK+'/é.h',SDK+'/control\t.h']:
 packet=body([SOURCE,token]);a=invoke(packet,{},'old');b=invoke(packet,{})
 check('explicit readability narrowing '+repr(token),a[0] and not b[0])
# Boundary success can retain many raw aliases for few canonical paths.
tokens=[SOURCE,*[SDK+'/alias'+str(i) for i in range(1023)]];resolved=[SOURCE,*[SDK+'/h.h']*1023];check_success('1024 words',tokens,resolved)
packet=body(tokens+[SDK+'/extra']);ok,value,caught,queries=invoke(packet,{})
check('1025 words refused before native observation',not ok and value is None and type(caught) is w.DependencyRefusal and not queries)
path='/'+'é'*2047+'a';check_success('4096 UTF8 raw bytes',[SOURCE,path],[SOURCE,SDK+'/h.h']);ok,value,caught,queries=invoke(body([SOURCE,path+'a']),{})
check('4097 UTF8 raw bytes before observation',not ok and type(caught) is w.DependencyRefusal and not queries)
tokens=[SOURCE,*[SDK+'/h'+str(i) for i in range(511)]];check_success('512 canonical dependencies',tokens,tokens)
packet=body(tokens+[SDK+'/extra']);a=invoke(packet,{},'old');b=invoke(packet,{})
check('513 canonical policy refusal',a[0] and not b[0] and type(b[2]) is w.DependencyRefusal)
packet=body(['/Other/header.h','relative.h']);a=invoke(packet,{},'old');b=invoke(packet,{})
check('same foreign-root early stop',not a[0] and not b[0] and a[3]==b[3]==(('/Other/header.h',True),))
ns['MAX_HELPER_DEPENDENCIES']=True;ok,value,caught,queries=invoke(body([SOURCE]),{});check('typed producer bound before observation',not ok and not queries and type(caught) is w.DependencyRefusal);ns['MAX_HELPER_DEPENDENCIES']=cap
print(json.dumps(dict(kind='producer_dependency_core_source_model_controls',count=len(checks),checks=checks,source_sha256=sha(raw),before_sha256=sha(before),shared_words_sha256=sha((B/'helper_dependencies.py').read_bytes()),reader_sha256=sha((B/'reader_dependency_resolution.py').read_bytes()),frozen_oracle_sha256=sha(old_raw),source_host_resolution_modeled=True,full_controller_import_executed=False,receipt_publication_wired=False,full_caller_integrated=False,temporary_FD_models_created=False,composition_optimized_modes_accepted=False,native_execution=False,independent_full_reader_checked=False,release_accepted=False,evidence_free_inodes=os.statvfs(B).f_favail),sort_keys=True))
