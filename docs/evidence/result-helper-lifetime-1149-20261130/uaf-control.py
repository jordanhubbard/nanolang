from pathlib import Path
import json,os,time,datetime,signal,re,subprocess,hashlib,tarfile,shutil
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/union-literal-inputs-1149-20261130')
F=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fatal-child-1149-20261130')
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==137
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
state={'phase':'prepare','commands':[]};save(Q/'uaf-control-state.json',state)
for n in ['ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS','CC','CFLAGS','LDFLAGS','LD_PRELOAD','LD_AUDIT','MAKEFLAGS','MAKEFILES','CPATH','C_INCLUDE_PATH','LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','NANO_CC','NANO_CFLAGS','NANO_LDFLAGS','NANOLANG_ROOT','NANO_ROOT']:assert n not in os.environ,n
def run(label,root,argv):
 guard();out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  p=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=p.pid);save(Q/'uaf-control-state.json',state)
  try:
   while p.poll() is None:
    guard();assert time.monotonic()-start<600
    try:p.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  except BaseException:
   try:os.killpg(p.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   p.wait(timeout=5);raise
 text=(out/'stdout').read_text();err=(out/'stderr').read_text();m=re.search(r'SUMMARY: AddressSanitizer: (\d+) byte\(s\) leaked in (\d+) allocation',text+err)
 r={'argv':argv,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1','leaked_bytes':int(m[1]) if m else 0,'leaked_allocations':int(m[2]) if m else 0,'asan_or_ubsan_error':bool(re.search(r'ERROR: AddressSanitizer:|runtime error:',text+err)),'full_completion':'All eval tests passed!' in text};save(out/'result.json',r);state['commands'].append(r);state.pop('pid',None);save(Q/'uaf-control-state.json',state);return out,r



O=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-review-repair-1149-20261130')
root=O/'san-source'
fixture=(W/'tests/test_eval_result_lifetime.c').read_text()
# I remove only pre-teardown custody assertions in this separate diagnostic,
# so the unchanged post-teardown survival assertions reach the real freed graph.
removed=['    ASSERT(!env_journal_owns(ctx.env, result));\n','    ASSERT(!env_journal_owns(ctx.env, child));\n','    if (child.type == VAL_ARRAY) ASSERT(!env_owns_shadow_array(ctx.env, child.as.array_val));\n']
for line in removed:
 assert fixture.count(line)==1
 fixture=fixture.replace(line,'',1)
fixture='#define NANO_RESULT_LIFETIME_BASELINE\n'+fixture
src=Q/'san-survival-control.c';src.write_text(fixture.replace('#include "test_eval.c"','#include "'+str(root/'tests/test_eval.c')+'"',1))
save(Q/'uaf-control-source.json',{'diagnostic_only_removed_preconditions':removed,'sha256':sha(src),'test_source_sha256':sha(W/'tests/test_eval_result_lifetime.c')})
argv=json.loads((O/'final-fixture/san-final-unit-build/result.json').read_text())['argv'];oi=argv.index('-o');argv[oi+1]=str(Q/'san-survival-control-image');argv[oi+2]=str(src)
out,r=run('san-survival-control-build',root,argv);assert r['exit']==0,r
for mode in range(4):
 out,r=run('san-survival-control-'+str(mode),root,[argv[oi+1],str(mode)])
 assert r['exit']!=0 and 'ERROR: AddressSanitizer: heap-use-after-free' in (out/'stderr').read_text(),r
state['phase']='complete';save(Q/'uaf-control-state.json',state);print(json.dumps(state,indent=2))
