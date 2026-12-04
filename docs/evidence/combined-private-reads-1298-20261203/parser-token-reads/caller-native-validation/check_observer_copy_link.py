"""I check diagnostic copy/link admission using source and synthetic link data."""
from pathlib import Path
import importlib.util,subprocess,json,hashlib,re,os,sys
p=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('nq_prepare',p/'prepare_observer_sources.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
repo=p.parents[4]
originals={path:subprocess.check_output(['git','show',m.PRODUCT+':'+path],cwd=repo) for path in m.PINS};copies,proof=m.prepare(originals);rows=[]
for path in originals:
 bad=dict(originals);bad[path]+=b'\n'
 try:m.prepare(bad)
 except AssertionError:rows.append(dict(case='source-hash-'+Path(path).name,passed=True))
 else:raise RuntimeError(path)
objects=['obj/lexer.o','obj/main.o','obj/parser.o','obj/typechecker.o','compiler-input.a','service-driver.o','file-public.a','lib/libnano_socket_runtime.a','lib/libnano_services_runtime.a','lib/libnano_websocket_runtime.a'];flags=['-Wall','-Wextra','-Werror','-std=c99','-O1']
answer=m.check_plain_link(objects,flags,[],[])
assert answer==[{'obj/main.o':'observed_main.o','obj/typechecker.o':'observed_typechecker.o'}.get(v,v) for v in objects]+['observer_log.o'];rows.append(dict(case='plain-link-preserves-order',passed=True))
cases=[('missing-main',[x for x in objects if x!='obj/main.o'],flags,[],[]),('duplicate-checker',objects+['obj/typechecker.o'],flags,[],[]),('reordered-libraries',objects[:-3]+list(reversed(objects[-3:])),flags,[],[]),('coverage-sideproduct',objects,flags,[],['obj/x.gcno'])]
cases += [(name,objects,flags,[name],[]) for name in ['__asan_init','__ubsan_handle_add_overflow','___tsan_init','__msan_memcpy','__gcov_flush','__llvm_profile_runtime']]
cases += [(name,objects,flags+[name],[],[]) for name in ['-fsanitize=address','--coverage','-fprofile-arcs','-fcoverage-mapping','-lgcov','-pg','-p','-fcondition-coverage','-lclang_rt.asan']]
cases += [('unparsed-symbol-text',objects,flags,'__asan_init',[])]
cases += [('joined-profile-flags',objects,flags+['-O1 -pg'],[],[]),('unparsed-flag-text',objects,'-O1 -pg',[],[])]
for label,ob,fl,sy,co in cases:
 try:m.check_plain_link(ob,fl,sy,co)
 except AssertionError:rows.append(dict(case=label,passed=True))
 else:raise RuntimeError(label)
header=(repo/'src/nanolang.h').read_bytes();table=json.loads((p/'ast-kind-table.json').read_bytes());assert hashlib.sha256(header).hexdigest()==table['header_sha256'];text=header.decode();enum=text[text.index('/* AST node types */'):text.index('} ASTNodeType;')];enum=re.sub(r'/\*[\s\S]*?\*/|//[^\n]*','',enum);assert re.findall(r'\bAST_[A-Z_]+\b',enum)==table['enum_names'] and len(table['enum_names'])==48;rows.append(dict(case='native-header-and-48-kind-table',passed=True))
for unit,delta in [('observed_main',['-include','/observer/observer_log.h']),('observed_typechecker',['-include','/observer/observer_log.h']),('observer_log',['-I/observer']),('observer_main',[])]:
 assert m.observer_compile_flags(flags,'/observer/observer_log.h',unit)==flags+delta;rows.append(dict(case='exact-compile-flag-delta-'+unit,passed=True))
# Optimized Python must fail explicitly, before its assertions can disappear.
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1');run=subprocess.run([sys.executable,'-O',str(p/'prepare_observer_sources.py')],capture_output=True,text=True,env=env);assert run.returncode!=0 and 'I refuse optimized observer admission.' in run.stderr;rows.append(dict(case='optimized-python-refused',passed=True))
(p/'copy-and-link-data-controls.json').write_text(json.dumps(dict(controls=rows,all_passed=True,source_inverse=proof,native_execution=False,link_inputs_are_synthetic_not_actual_Make_capture=True,implementation_complete=False),indent=2)+'\n')
print('copy/link data controls',len(rows),'pass')
