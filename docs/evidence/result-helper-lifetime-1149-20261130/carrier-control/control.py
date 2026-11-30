from pathlib import Path
import json,os,time,datetime,signal,re,subprocess,hashlib,tarfile,shutil
Q=Path(__file__).resolve().parent
P=Q.parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/union-literal-inputs-1149-20261130')
F=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fatal-child-1149-20261130')
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
 w=json.loads((P/'worker.json').read_text());assert w['lease']['current'] and w['fence']==137
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
state={'phase':'prepare','commands':[]};save(Q/'state.json',state)
for n in ['ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS','CC','CFLAGS','LDFLAGS','LD_PRELOAD','LD_AUDIT','MAKEFLAGS','MAKEFILES','CPATH','C_INCLUDE_PATH','LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','NANO_CC','NANO_CFLAGS','NANO_LDFLAGS','NANOLANG_ROOT','NANO_ROOT']:assert n not in os.environ,n
def run(label,root,argv):
 guard();out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  p=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=p.pid);save(Q/'state.json',state)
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
 r={'argv':argv,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1','leaked_bytes':int(m[1]) if m else 0,'leaked_allocations':int(m[2]) if m else 0,'asan_or_ubsan_error':bool(re.search(r'ERROR: AddressSanitizer:|runtime error:',text+err)),'full_completion':'All eval tests passed!' in text};save(out/'result.json',r);state['commands'].append(r);state.pop('pid',None);save(Q/'state.json',state);return out,r



O=P/'payload-fixed'
fixture=(W/'tests/test_eval_result_lifetime.c').read_text().replace('#include "../src/eval/carrier_runtime.h"','#include "'+str(W/'src/eval/carrier_runtime.h')+'"',1)
for profile in ['normal','san']:
 root=O/(profile+'-source')
 src=Q/(profile+'-carrier-control.c');src.write_text(fixture.replace('#include "test_eval.c"','#include "'+str(root/'tests/test_eval.c')+'"',1))
 argv=json.loads((P.parent/'journal-review-repair-1149-20261130/final-fixture'/(profile+'-final-unit-build')/'result.json').read_text())['argv'];oi=argv.index('-o');argv[oi+1]=str(Q/(profile+'-carrier-control-image'));argv[oi+2]=str(src)
 out,r=run(profile+'-carrier-control-build',root,argv);assert r['exit']==0,r
 out,r=run(profile+'-carrier-control-run',root,[argv[oi+1],'8']);assert r['exit']!=0 and 'FAILED: gc_get_stats().num_objects == before.num_objects + 2' in (out/'stdout').read_text(),r
state['phase']='complete';save(Q/'state.json',state);print(json.dumps(state,indent=2))
