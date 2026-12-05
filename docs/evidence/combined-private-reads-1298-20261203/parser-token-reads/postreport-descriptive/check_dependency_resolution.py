"""I check pure receipt correspondence and a frozen oracle with modeled resolution."""
import ast,builtins,contextlib,copy,hashlib,importlib.util,json,os,shlex,sys,types
from dataclasses import asdict,fields,FrozenInstanceError
from pathlib import Path,PurePosixPath
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inode headroom.')
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
w=load('helper_dependencies');m=load('reader_dependency_resolution');checks=[]
def check(name,value):
 if not value:raise RuntimeError('I fail my pure dependency control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,indent=2)+'\n').encode()
def refusal(name,action,kind=m.ResolutionRefusal):
 caught=None
 try:action()
 except Exception as error:caught=error
 check(name+' refusal',caught is not None and (kind is None or type(caught) is kind))
 if kind in (m.ResolutionRefusal,w.DependencyRefusal):
  text='I refuse my reported dependency resolution.' if kind is m.ResolutionRefusal else 'I refuse my helper dependency words.'
  check(name+' fixed private error',caught.args==(text,) and str(caught)==text and repr(caught)==kind.__name__+'('+repr(text)+')' and caught.__cause__ is None and caught.__context__ is None and caught.__suppress_context__ is False)
 return caught
SOURCE='/observer/query_identity.c';SDK='/SDK';RESOURCE='/Compiler/lib/clang/99';HEADER=SDK+'/header.h'
class Case:
 def __init__(self,tokens=None,resolved=None,body=None):
  self.tokens=tokens or [SOURCE,HEADER];resolved=resolved or self.tokens
  self.raw=body if body is not None else ('owned-helper: '+' '.join(shlex.quote(x) for x in self.tokens)+'\n').encode()
  self.record=dict(kind='helper_dependency_resolution',version=1,stage='preprocess',helper='query_identity',raw_bytes=len(self.raw),raw_sha256=sha(self.raw),source=SOURCE,allowed_roots=[SDK,RESOURCE],tokens=[dict(raw=a,resolved=b) for a,b in zip(self.tokens,resolved)])
  self.deps=tuple(sorted(set(resolved)));self.helper='query_identity';self.stage='preprocess';self.source=SOURCE;self.sdk=SDK;self.resource=RESOURCE
 def args(self):return self.raw,encode(self.record),self.helper,self.stage,self.source,self.sdk,self.resource,self.deps

def good(name,c=None):
 result=m.verify(*(c or Case()).args());check(name,result.reported_token_path_relations_match and result.semantic_obligations==m.PENDING);return result

def basic_and_mutations():
 result=good('ordinary reported receipt')
 for field in fields(result):
  if field.type is bool:check('exact result flag '+field.name,getattr(result,field.name) is (field.name=='reported_token_path_relations_match'))
 caught=None
 try:result.raw_tokens=0
 except FrozenInstanceError as error:caught=error
 check('frozen slots result',caught is not None and not hasattr(result,'__dict__'))
 good('source alias and many-to-one header aliases',Case(['/observer/alias.c',SDK+'/one.h',SDK+'/two.h'],[SOURCE,HEADER,HEADER]))
 for helper in m.HELPERS:
  for stage in m.STAGES:
   c=Case();c.helper=c.record['helper']=helper;c.stage=c.record['stage']=stage;good('fixed helper/stage '+helper+' '+stage,c)
 for key in m.KEYS:
  c=Case();del c.record[key];refusal('missing receipt '+key,lambda c=c:m.verify(*c.args()))
 changes=[('kind','other'),('version',True),('version',2),('stage','compile'),('helper','owned_fixture'),('raw_bytes',True),('raw_bytes',1),('raw_sha256','0'*64),('source','/other/source.c'),('allowed_roots',[RESOURCE,SDK]),('allowed_roots',[SDK]),('tokens',[]),('tokens',{})]
 for key,value in changes:
  c=Case();c.record[key]=value;refusal('receipt mutation '+key+' '+repr(value),lambda c=c:m.verify(*c.args()))
 c=Case();c.record['extra']=False;refusal('unknown receipt field',lambda:m.verify(*c.args()))
 for label,change in [('raw mismatch',lambda c:c.record['tokens'][0].update(raw=HEADER)),('resolved relative',lambda c:c.record['tokens'][1].update(resolved='relative.h')),('resolved outside roots',lambda c:c.record['tokens'][1].update(resolved='/Other/header.h')),('resolved root itself',lambda c:c.record['tokens'][1].update(resolved=SDK)),('unknown row field',lambda c:c.record['tokens'][0].update(extra=0)),('missing resolved',lambda c:c.record['tokens'][0].pop('resolved'))]:
  c=Case();change(c);refusal(label,lambda c=c:m.verify(*c.args()))
 for deps in (list(Case().deps),(),tuple(reversed(Case().deps)),(HEADER,),(SOURCE,SOURCE)):
  c=Case();c.deps=deps;refusal('immutable sorted unique expected dependencies '+repr(deps),lambda c=c:m.verify(*c.args()))
 for index,value in ((0,bytearray(Case().raw)),(1,bytearray(encode(Case().record))),(2,True),(3,'other'),(4,'relative'),(5,SDK+'/..'),(6,RESOURCE+'/')):
  args=list(Case().args());args[index]=value;refusal('argument type/grammar '+str(index),lambda args=args:m.verify(*args))
 return result

class ModelRefusal(RuntimeError):pass
class ModelPath(PurePosixPath):
 mapping={};queries=[]
 def resolve(self,strict=False):
  if strict is not True:raise ModelRefusal('strict required')
  type(self).queries.append(str(self));return type(self)(type(self).mapping.get(str(self),str(self)))
def require(value,reason):
 if not value:raise ModelRefusal(reason)
ORACLE=json.loads((B/'reader-helper-resolution-oracle.json').read_bytes());oracle_raw=(B/ORACLE['oracle_file']).read_bytes()
check('frozen oracle source hash',sha(oracle_raw)==ORACLE['oracle_source_sha256'])
ns=dict(Path=ModelPath,require=require,shlex=shlex);exec(compile(oracle_raw,'<trusted-frozen-dependency-oracle>','exec'),ns)
def project(raw,mapping,new):
 ModelPath.mapping={str(PurePosixPath(a)):b for a,b in mapping.items()};ModelPath.queries=[];ok=False;value=None
 try:
  if new:
   values=[]
   for token in w.tokenize(raw):
    w.raw_path(token);path=w.canonical_path(str(ModelPath(token).resolve(strict=True)))
    require(path==SOURCE or w.beneath(path,SDK) or w.beneath(path,RESOURCE),'outside modeled roots');values.append(path)
   require(SOURCE in values,'missing source');value=tuple(map(str,sorted(set(ModelPath(v) for v in values))))
  else:value=tuple(map(str,ns['dep_paths'](raw,source=ModelPath(SOURCE),allowed_roots=[ModelPath(SDK),ModelPath(RESOURCE)])))
  ok=True
 except Exception:pass
 return ok,value,tuple(ModelPath.queries)

def differential():
 spellings=[SDK+'/a.h',SDK+'/with space.h',SDK+'/quote".h',SDK+"/single'.h",SDK+'/back\\slash.h',SDK+'/./dot.h',SDK+'/dir/../up.h','//SDK/repeated//part.h',SDK+'/é.h']
 for number,path in enumerate(spellings):
  for source in (SOURCE,'/observer/alias.c'):
   for style in ('quoted','escaped','continued'):
    tokens=[source,path];parts=[shlex.quote(x) for x in tokens]
    if style=='escaped':parts=[x.replace('\\','\\\\').replace(' ','\\ ').replace('"','\\"').replace("'","\\'") for x in tokens]
    join=' \\\n ' if style=='continued' else ' ';raw=('owned-helper: '+join.join(parts)+'\n').encode();mapping={source:SOURCE,path:HEADER}
    old=project(raw,mapping,False);new=project(raw,mapping,True)
    check('frozen differential '+str(number)+' '+source+' '+style,old==new and old[0])
    good('actual receipt for differential '+str(number)+' '+style,Case(tokens,[SOURCE,HEADER],raw))
 for number in range(128):
  tokens=[SOURCE,*[SDK+'/alias-'+str(number)+'-'+str(i)+'.h' for i in range(number%7+1)]];resolved=[SOURCE,*[SDK+'/canonical-'+str(i%3)+'.h' for i in range(number%7+1)]];c=Case(tokens,resolved);mapping=dict(zip(tokens,resolved))
  check('generated canonical projection '+str(number),project(c.raw,mapping,False)==project(c.raw,mapping,True));good('generated reported receipt '+str(number),c)
 for number,raw in enumerate((b'',b'owned-helper:\n',b'owned-helper: ""\n',b'other: /observer/query_identity.c\n',b'owned-helper: relative.h\n',b'owned-helper: /missing-source.h\n',b'owned-helper: "/unclosed\n',b'owned-helper: /a /a\n',b'owned-helper: /a#b\n',b'owned-helper: /a$b\n',b'owned-helper: /a:b\n',b'owned-helper: /a\0\n',b'owned-helper: /a\xff\n')):
  old=project(raw,{},False);new=project(raw,{},True);check('no old refusal becomes success '+str(number),not old[0] and not new[0])
 for raw_path in (SDK+'/./a.h',SDK+'/a/../b.h','//SDK/a.h',SDK+'/é.h'):
  check('raw alias grammar '+raw_path,w.raw_path(raw_path)==raw_path);refusal('canonical alias grammar '+raw_path,lambda raw_path=raw_path:w.canonical_path(raw_path),w.DependencyRefusal)
 for path in ('relative','',SDK+'/control\t.h',SDK+'/control\x7f.h',SDK+'/control\x85.h'):
  refusal('raw control/relative '+repr(path),lambda path=path:w.raw_path(path),w.DependencyRefusal);refusal('canonical control/relative '+repr(path),lambda path=path:w.canonical_path(path),w.DependencyRefusal)
 c=Case([SOURCE,SDK+'/é.h'],[SOURCE,SDK+'/é.h']);check('old canonical unicode accepted in model',project(c.raw,{},False)[0]);refusal('explicit canonical unicode narrowing',lambda:m.verify(*c.args()))
 # The original producer sorts Path objects; descriptive reader tuples sort strings.
 c=Case([SOURCE,SDK+'/a-b.h',SDK+'/a/b.h']);old=project(c.raw,{},False);new=project(c.raw,{},True)
 check('native Path ordering preserved in differential model',old==new and old[1]!=(tuple(sorted(old[1]))))
 result=good('descriptive canonical set uses sorted strings',c);check('descriptive sorting is not native return ordering',set(result.resolved_paths)==set(old[1]) and result.resolved_paths==tuple(sorted(old[1])))
 # Future producer per-token validation must preserve original resolution/root ordering.
 raw=('owned-helper: /Other/header.h relative.h\n').encode();old=project(raw,{},False);new=project(raw,{},True)
 check('first root refusal precedes later relative token',not old[0] and old==new and old[2]==('/Other/header.h',))


def boundaries():
 c=Case([SOURCE,*[SDK+'/alias'+str(i) for i in range(1023)]],[SOURCE,*[HEADER]*1023]);good('1024 raw words with many-to-one aliases',c)
 c=Case([SOURCE,*[SDK+'/alias'+str(i) for i in range(1024)]],[SOURCE,*[HEADER]*1024]);refusal('1025 raw words',lambda:m.verify(*c.args()))
 path=SDK+'/'+'a'*(4096-len(SDK)-1);good('4096 UTF8 raw path bytes',Case([SOURCE,path],[SOURCE,HEADER]));refusal('4097 UTF8 raw path bytes',lambda:m.verify(*Case([SOURCE,path+'a'],[SOURCE,HEADER]).args()))
 good('4096 canonical path bytes',Case([SOURCE,path],[SOURCE,path]));refusal('4097 canonical path bytes',lambda:w.canonical_path(path+'a'),w.DependencyRefusal)
 c=Case([SOURCE,*[SDK+'/h'+str(i) for i in range(511)]]);good('512 unique dependencies',c)
 c=Case([SOURCE,*[SDK+'/h'+str(i) for i in range(512)]]);refusal('513 unique dependencies',lambda:m.verify(*c.args()))
 # These words separate UTF-8 byte counts from character counts.
 path='/'+'é'*2047+'a';check('raw Unicode word exact UTF8 bytes',len(path.encode())==4096 and len(path)<4096)
 c=Case([SOURCE,path],[SOURCE,HEADER]);check('raw tokenizer accepts 4096 UTF8 bytes',w.tokenize(c.raw)==tuple(c.tokens));good('Unicode raw alias at byte limit',c)
 c=Case([SOURCE,path+'a'],[SOURCE,HEADER]);refusal('raw tokenizer refuses 4097 UTF8 bytes',lambda:w.tokenize(c.raw),w.DependencyRefusal)
 for digits in (41,5000):
  text='9'*digits;refusal('long JSON integer literal '+str(digits),lambda text=text:m._json(b'{"a":'+text.encode()+b'}'),None)
  with patch.object(m,'int',create=True,side_effect=RuntimeError('integer conversion must not run')) as convert:
   refusal('integer length before conversion '+str(digits),lambda text=text:m._integer(text),None);check('long integer conversion not reached '+str(digits),convert.call_count==0)
 for raw in (b'{"a":1,"a":1}',b'{"a":1.0}',b'{"a":1e0}',b'{"a":NaN}',b'{"a":Infinity}',b'{"a":"\\ud800"}',b'{"a":"\xff"}',b'{"a":'+str(1<<127).encode()+b'}',b'{"a":'+str(-(1<<127)-1).encode()+b'}'):
  refusal('strict JSON numeric/UTF8/duplicate',lambda raw=raw:m._json(raw),None)
 for value in (-(1<<127),(1<<127)-1):check('JSON signed128 boundary',m._json(encode({'a':value}))=={'a':value})
 raw=b'{"a":"'+b'\\u0061'*2048+b'"}';check('12288 encoded string payload',m._json(raw)=={'a':'a'*2048});refusal('12289 encoded string payload',lambda:m._json(raw[:-2]+b'a"}'),None)
 raw=encode({'a':'a'*4096});check('4096 decoded UTF8 string',len(m._json(raw)['a'])==4096);refusal('4097 decoded UTF8 string',lambda:m._json(encode({'a':'a'*4097})),None)
 word='\u00a0'*2048;check('3x UTF8 encoded JSON boundary',len(word.encode())==4096 and len(json.dumps(word))-2==12288 and m._json(encode({'a':word}))=={'a':word})
 for depth in (8,9):
  raw=b'['*depth+b'0'+b']'*depth
  if depth==8:check('depth eight accepted',m._json(raw)==[[[[[[[[0]]]]]]]])
  else:refusal('depth nine refused',lambda raw=raw:m._json(raw),None)
 # Full structural-token bounds with fewer than MAX_VALUES nodes.
 items=[b'{}']*10922;items[0]=b'{"a":0}';raw=b'['+b','.join(items)+b']';check('32768 structural tokens',len(m._json(raw))==10922)
 items[1]=b'{"b":0}';refusal('32769 structural tokens',lambda:m._json(b'['+b','.join(items)+b']'),None)
 raw=b'['+b','.join([b'0']*16383)+b']';check('16384 total values',len(m._json(raw))==16383);refusal('16385 total values',lambda:m._json(raw[:-1]+b',0]'),None)
 c=Case();args=list(c.args());args[1]+=b' '*(m.MAX_JSON-len(args[1]));good_result=m.verify(*args);check('real public receipt at 32MiB',good_result.receipt_sha256==sha(args[1]));refusal('real public receipt one over 32MiB',lambda:m.verify(args[0],args[1]+b' ',*args[2:]));del args
 # Exact raw depfile bound is exercised with legal whitespace, not a lowered cap.
 c=Case();c.raw=c.raw[:-1]+b' '*(w.MAX_RAW-len(c.raw))+b'\n';c.record.update(raw_bytes=len(c.raw),raw_sha256=sha(c.raw));good('8MiB raw depfile',c)
 c.raw+=b'\n';c.record.update(raw_bytes=len(c.raw),raw_sha256=sha(c.raw));refusal('one over 8MiB raw depfile',lambda:m.verify(*c.args()))
 for module,names in ((w,('MAX_RAW','MAX_WORDS','MAX_PATH')),(m,('MAX_JSON','MAX_ENCODED_STRING','MAX_STRING','MAX_DEPTH','MAX_TOKENS','MAX_VALUES','MAX_DEPENDENCIES'))):
  for name in names:
   with patch.object(module,name,True):refusal('invalid bool cap '+name,lambda:m.verify(*Case().args()))


def privacy_and_authored(result):
 args=Case().args()
 with contextlib.ExitStack() as stack:
  spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('private forbidden IO'))) for obj,name in ((builtins,'open'),(os,'open'),(Path,'read_bytes'),(Path,'resolve'))]
  check('actual kernel positive calls no named IO',m.verify(*args)==result and all(s.call_count==0 for s in spies))
 for module,name in ((m,'_json'),(w,'tokenize'),(w,'raw_path'),(w,'canonical_path')):
  with patch.object(module,name,side_effect=RuntimeError('secret source path')):refusal('private exception '+name,lambda:m.verify(*args))
  for error in (KeyboardInterrupt('private'),SystemExit(37)):
   with patch.object(module,name,side_effect=error):
    caught=None
    try:m.verify(*args)
    except BaseException as raised:caught=raised
    check('interrupt identity '+name+' '+type(error).__name__,caught is error)
 for name in ('_tokenize','_raw_path','_canonical_path'):
  public={'_tokenize':w.tokenize,'_raw_path':w.raw_path,'_canonical_path':w.canonical_path}[name];value=args[0] if name=='_tokenize' else SOURCE
  with patch.object(w,name,side_effect=RuntimeError('secret')):refusal('word API privacy '+name,lambda public=public,value=value:public(value),w.DependencyRefusal)
 source=(B/'reader_dependency_resolution.py').read_text();cases=[]
 c=Case();c.record['allowed_roots']=[SDK,'/Different/resources'];cases.append(('roots',"_need(type(receipt['allowed_roots']) is list and receipt['allowed_roots']==[expected_sdk,expected_resource])","_need(True)",c))
 c=Case();c.record['tokens'][0]['raw']=HEADER;cases.append(('token',"_need(row['raw']==token)","_need(True)",c))
 c=Case([HEADER],[HEADER]);cases.append(('source'," and expected_source in expected_dependencies","",c))
 c=Case([SOURCE,*[SDK+'/h'+str(i) for i in range(512)]]);cases.append(('count',"1<=len(expected_dependencies)<=MAX_DEPENDENCIES","1<=len(expected_dependencies)",c))
 for name,needle,replacement,c in cases:
  check('unique authored guard '+name,source.count(needle)==1);refusal('enabled authored guard '+name,lambda c=c:m.verify(*c.args()))
  module=types.ModuleType('dependency_mutant_'+name);sys.modules[module.__name__]=module;exec(compile(source.replace(needle,replacement),'<authored-receipt-control>','exec'),module.__dict__)
  check('disabled guard exposes '+name,module.verify(*c.args()).reported_token_path_relations_match)
 for file,expected in [('helper_dependencies.py',{'shlex'}),('reader_dependency_resolution.py',{'dataclasses','hashlib','json','helper_dependencies'})]:
  tree=ast.parse((B/file).read_bytes());imports={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}|{a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}
  check('static pure import surface '+file,imports==expected)
  check('no runtime IO/process/exec '+file,not any(isinstance(n,ast.Name) and n.id in ('open','exec','eval','__name__') or isinstance(n,ast.Attribute) and n.attr in ('resolve','read_bytes','argv','open','Popen') for n in ast.walk(tree)))
 tree=ast.parse((B/'reader_dependency_resolution.py').read_bytes());public=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify');check('eight fixed data-only arguments',len(public.args.args)==8 and not public.args.defaults and public.args.vararg is None and public.args.kwarg is None)

result=basic_and_mutations();differential();boundaries();privacy_and_authored(result)
print(json.dumps(dict(kind='pure_helper_dependency_token_receipt_controls',count=len(checks),checks=checks,result=asdict(result),frozen_oracle_source_sha256=ORACLE['oracle_source_sha256'],modeled_resolver_only=True,producer_or_full_helper_caller_implemented=False,temporary_FD_models_created=False,source_host_resolution_authenticated=False,composition_optimized_modes_accepted=False,native_execution=False,independent_full_reader_checked=False,release_accepted=False,evidence_free_inodes=os.statvfs(B).f_favail),sort_keys=True))
