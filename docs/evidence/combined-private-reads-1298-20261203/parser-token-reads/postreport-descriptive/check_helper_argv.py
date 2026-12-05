"""I check exact argument parity and the current pure preparation composition."""
import ast,contextlib,hashlib,importlib.util,io,json,os,sys,types
from pathlib import Path,PurePosixPath
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I fail fixed helper argv control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
w=load('helper_build_argv');delta=json.loads((B/'helper-argv-delta.json').read_bytes());check('argument source hash',sha((B/'helper_build_argv.py').read_bytes())==delta['new_module_sha256'])
for record in delta['files']:
 current=(B/record['file']).read_bytes();old=(B/record['archive']).read_bytes();check('source epochs '+record['file'],sha(current)==record['after_sha256'] and sha(old)==record['before_sha256']);inverse=current.decode()
 for replacement in reversed(record['replacements']):check('unique inverse '+record['file'],inverse.count(replacement['after'])==1);inverse=inverse.replace(replacement['after'],replacement['before'])
 check('complete inverse '+record['file'],inverse.encode()==old)
 olddefs={n.name:n for n in ast.parse(old).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};defs={n.name:n for n in ast.parse(current).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 changed={'_build_helpers_for','prepared_unchanged'} if record['file']=='native_controller.py' else {'_verify'}
 for name,node in olddefs.items():
  if name not in changed:check('unchanged AST '+record['file']+'/'+name,ast.dump(node,include_attributes=False)==ast.dump(defs[name],include_attributes=False))
old=ast.parse((B/'helper-argv-before.native_controller.py.txt').read_bytes());builder=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='_build_helpers_for');loop=next(n for n in builder.body if isinstance(n,ast.For));flags=next(n for n in loop.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='flags' for t in n.targets));argv=next(n for n in loop.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='argv' for t in n.targets));append=next(n for n in loop.body if isinstance(n,ast.If) and isinstance(n.test,ast.Compare));dep=next(n for n in ast.walk(loop) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='command' and isinstance(n.args[0],ast.BinOp) and isinstance(n.args[0].right,ast.Constant) and n.args[0].right.value=='-dependencies').args[1]
for helper in ('query_identity','owned_fixture','owned_held_writer'):
 for prefix in ('/plain','/with space','/quotes\'"back\\slash','/plus+at@'):
  values=dict(helper=helper,compiler=prefix+'/Compiler/bin/clang',source=prefix+'/'+helper+'.c',sdk=prefix+'/SDK',resource=prefix+'/Compiler/lib/clang/99',linker=prefix+'/Compiler/bin/ld',output=prefix+'/out/'+helper,depfile=prefix+'/out/'+helper+'.after.d')
  env=dict(name=helper,toolchain=types.SimpleNamespace(compiler=PurePosixPath(values['compiler']),sdk=PurePosixPath(values['sdk']),linker=PurePosixPath(values['linker'])),path=PurePosixPath(values['source']),resource=PurePosixPath(values['resource']),target=PurePosixPath(values['output']),after_dep=PurePosixPath(values['depfile']),before_dep=PurePosixPath(prefix+'/out/'+helper+'.before.d'))
  exec(compile(ast.Module(body=[flags,argv,append],type_ignores=[]),'<trusted-original-producer-argument-expressions>','exec'),env)
  result=w.compile_argv(**values);check('frozen compile parity '+helper+prefix,result==env['argv']);check('compile plan verifies '+helper+prefix,w.verify_compile(result,**values) is None)
  expected=eval(compile(ast.Expression(body=dep),'<trusted-original-dependency-argument-expression>','eval'),env)
  check('frozen dependency parity '+helper+prefix,w.dependency_argv(compiler=values['compiler'],source=values['source'],sdk=values['sdk'],resource=values['resource'],depfile=str(env['before_dep']))==expected)
  for i in range(len(result)):
   bad=list(result);bad[i]+='-changed';caught=None
   try:w.verify_compile(bad,**values)
   except w.ArgumentRefusal as e:caught=e
   check('each token exact '+helper+prefix+str(i),caught is not None and caught.args==('I refuse my helper build arguments.',))
for invalid in (None,tuple(result),result+[1],['x']*100000):
 caught=None
 try:w.verify_compile(invalid,**values)
 except w.ArgumentRefusal as e:caught=e
 check('exact bounded argument container',caught is not None)
for path in ('relative','/','/a//b','/a/./b','/a/../b','/é','/a\n',None,True):
 caught=None
 try:w.flags(sdk=path,resource='/R')
 except w.ArgumentRefusal as e:caught=e
 check('canonical argument path '+repr(path),caught is not None)
# I preload the new pure utility, then execute the unchanged trusted regression checker.
legacy=(B/'check_resolution_caller.py').read_bytes();namespace={'__file__':str(B/'check_resolution_caller.py')};stream=io.StringIO()
with contextlib.redirect_stdout(stream):exec(compile(legacy,'<unchanged-trusted-composition-checker>','exec'),namespace)
regression=json.loads(stream.getvalue());check('all917 unchanged composition controls',regression['count']==917 and all(x['passed'] is True for x in regression['checks']) and regression['actual_pure_compositions']==2)
# These extra options satisfied the former sole-exact-token relation. Exact plans reject them.
a=namespace['args'];m=namespace['m']
for helper in ('query_identity','owned_fixture','owned_held_writer'):
 for option in ('-resource-dir=/foreign','--sysroot=/foreign','@/response-file','-Xclang','-Wl,-rpath,/foreign'):
  p=json.loads(a[0]);p['helpers'][helper]['argv'].append(option);raw=(json.dumps(p,indent=2)+'\n').encode();index=tuple((path,len(raw),sha(raw)) if path=='documents/prepared.json' else (path,size,digest) for path,size,digest in a[2]);caught=None
  try:m.inputs.verify(raw,a[1],index,dict(a[3])['restoration-policy'],dict(a[5])['restore-intent'],dict(a[5])['original-resources'])
  except m.inputs.InputsRefusal as e:caught=e
  check('strict reported extra option '+helper+option,caught is not None)
print(json.dumps(dict(kind='fixed_helper_argv_source_and_composition_controls',count=len(checks),checks=checks,unchanged_regression=regression,regression_checker_sha256=sha(legacy),actual_pure_compositions=2,temporary_FD_models_created=False,full_controller_import_executed=False,native_execution=False,release_accepted=False),sort_keys=True))
