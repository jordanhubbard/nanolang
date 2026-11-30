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
 w=json.loads((P/'worker.json').read_text());assert w['lease']['current'] and w['fence']==141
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



O=Q.parent.parent/'result-helper-lifetime-1149-20261130/final-fixed'
fixture=(W/'tests/test_eval_cross_environment.c').read_text();save(Q/'fixture.json',{'sha256':sha(W/'tests/test_eval_cross_environment.c')})
for phase in ['prior','fixed']:
 for profile in ['normal','san']:
  root=(O if phase=='prior' else P)/(profile+'-source')
  before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p.suffix in ['.o','.a','.so']};save(Q/(phase+'-'+profile+'-providers-before.json'),before)
  src=Q/(phase+'-'+profile+'.c');src.write_text(fixture.replace('#include "test_eval.c"','#include "'+str(root/'tests/test_eval.c')+'"',1))
  argv=json.loads((Q.parent.parent/'journal-review-repair-1149-20261130/final-fixture'/(profile+'-final-unit-build')/'result.json').read_text())['argv'];oi=argv.index('-o');argv[oi+1]=str(Q/(phase+'-'+profile+'-image'));argv[oi+2]=str(src)
  out,r=run(phase+'-'+profile+'-build',root,argv);assert r['exit']==0,r
  for mode in [4,5,6,8,9]:
   out,r=run(phase+'-'+profile+'-'+str(mode),root,[argv[oi+1],str(mode)])
   if phase=='prior' and mode in [4,5]:assert r['exit']!=0 and 'FAILED:' in (out/'stdout').read_text(),r
   else:assert r['exit']==0,r
   assert not r['asan_or_ubsan_error'],r
  after={n:sha(root/n) for n in before};save(Q/(phase+'-'+profile+'-providers-after.json'),after);assert before==after
state['phase']='complete';save(Q/'state.json',state);print(json.dumps(state,indent=2))
