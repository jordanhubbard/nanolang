from pathlib import Path
import json,os,time,datetime,signal,re,subprocess,hashlib,tarfile,shutil
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/union-literal-inputs-1149-20261130')
F=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fatal-child-1149-20261130')
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
 w=json.loads((Q.parent/'worker.json').read_text());assert w['lease']['current'] and w['fence']==134
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
state={'phase':'prepare','commands':[]};save(Q/'baseline-state.json',state)
for n in ['ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS','CC','CFLAGS','LDFLAGS','LD_PRELOAD','LD_AUDIT','MAKEFLAGS','MAKEFILES','CPATH','C_INCLUDE_PATH','LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','NANO_CC','NANO_CFLAGS','NANO_LDFLAGS','NANOLANG_ROOT','NANO_ROOT']:assert n not in os.environ,n
def run(label,root,argv):
 guard();out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  p=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=p.pid);save(Q/'baseline-state.json',state)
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
 r={'argv':argv,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1','leaked_bytes':int(m[1]) if m else 0,'leaked_allocations':int(m[2]) if m else 0,'asan_or_ubsan_error':bool(re.search(r'ERROR: AddressSanitizer:|runtime error:',text+err)),'full_completion':'All eval tests passed!' in text};save(out/'result.json',r);state['commands'].append(r);state.pop('pid',None);save(Q/'baseline-state.json',state);return out,r



B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/default-value-journal-1149-20261130');manifest=json.loads((B/'manifest.json').read_text());old=json.loads((F/'results.json').read_text());fixture=(W/'tests/test_eval_value_journal.c').read_text();(Q/'candidate-test.c').write_text(fixture)
for profile in ['normal','san']:
 root=B/'store-fix'/(profile+'-source');native={n[len('store-fix/'+profile+'-source/'):]:m['sha256'] for n,m in manifest['members'].items() if n.startswith('store-fix/'+profile+'-source/') and n.endswith(('.o','.a','.so'))};assert native=={n:sha(root/n) for n in native}
 src=Q/(profile+'-baseline.c');s=fixture.replace('#include "test_eval.c"','#include "'+str(root/'tests/test_eval.c')+'"',1).replace('int main(void) {','int original_journal_suite_main(void) {',1);s+='\nint main(int argc,char **argv) { setvbuf(stdout,NULL,_IONBF,0); if(argc!=2)return 2; if(strcmp(argv[1],"strings")==0)string_store_origins(); else if(strcmp(argv[1],"qualified")==0)qualified_global_store(); else if(strcmp(argv[1],"immediate")==0)immediate_literal_retirement(); else return 2; return 0; }\n';src.write_text(s)
 argv=list(next(r for r in old if r.get('phase')==profile+'-build')['argv']);oi=argv.index('-o');argv[oi+1]=str(src.with_suffix(''));argv[oi+2]=str(src)
 out,r=run(profile+'-baseline-build',root,argv);assert r['exit']==0,r
 for mode in ['strings']:
  out,r=run(profile+'-baseline-'+mode,root,[argv[oi+1],mode]);assert r['exit']==1 and not r['asan_or_ubsan_error'],r
  text=(out/'stdout').read_text();assert 'ref_count == borrowed ? 2 : 1' in text,(r,text)
 assert native=={n:sha(root/n) for n in native}
state['phase']='complete';save(Q/'baseline-state.json',state);print(json.dumps(state,indent=2))
