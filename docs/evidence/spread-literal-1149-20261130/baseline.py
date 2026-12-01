from pathlib import Path
import json,subprocess,hashlib,time,datetime,os,re,signal
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-child-1149-20261130')
F=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fatal-child-1149-20261130')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==123
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
state={'phase':'prepare','commands':[]};save(Q/'baseline-state.json',state)
for n in ['ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS','CC','CFLAGS','LDFLAGS','LD_PRELOAD','LD_AUDIT','MAKEFLAGS','MAKEFILES','CPATH','C_INCLUDE_PATH','LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','NANO_CC','NANO_CFLAGS','NANO_LDFLAGS','NANOLANG_ROOT','NANO_ROOT']:assert n not in os.environ,n
def run(label,root,args):
 guard();out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  p=subprocess.Popen(args,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=p.pid);save(Q/'baseline-state.json',state)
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
 r={'argv':args,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1','leaked_bytes':int(m[1]) if m else 0,'leaked_allocations':int(m[2]) if m else 0,'asan_or_ubsan_error':bool(re.search(r'ERROR: AddressSanitizer:|runtime error:',text+err))};save(out/'result.json',r);state['commands'].append(r);state.pop('pid',None);save(Q/'baseline-state.json',state);return out,r
fixture=(W/'tests/test_eval_record_binding_ownership.c').read_text();(Q/'candidate-test.c').write_text(fixture);before={n:sha(W/n) for n in ['tests/test_eval.c','tests/test_eval_record_binding_ownership.c','src/eval.c']};save(Q/'baseline-worktree-inputs.json',before)
old=json.loads((F/'results.json').read_text());manifest=json.loads((B/'manifest.json').read_text());guards={}
for profile in ['normal','san']:
 guard();root=B/(profile+'-source');source_map=json.loads((B/(profile+'-source-before.json')).read_text())
 assert source_map=={n:sha(root/n) for n in source_map}
 native={n:m for n,m in manifest['members'].items() if n.startswith(profile+'-source/') and n.endswith(('.o','.a','.so'))}
 for n,m in native.items():assert sha(B/n)==m['sha256']
 derived=fixture.replace('#include "test_eval.c"','#include "'+str(root/'tests/test_eval.c')+'"',1).replace('int main(void) {','int original_record_binding_suite_main(void) {',1)
 derived+='''\nint main(int argc, char **argv) {\n    setvbuf(stdout, NULL, _IONBF, 0);\n    if (argc != 2) return 2;\n    if (strcmp(argv[1], "success") == 0) spread_literal_inputs();\n    else if (strcmp(argv[1], "unwind") == 0) spread_literal_unwind();\n    else return 2;\n    return 0;\n}\n'''
 src=Q/(profile+'-baseline.c');src.write_text(derived)
 argv=list(next(x for x in old if x.get('phase')==profile+'-build')['argv']);i=argv.index('-o');argv[i+1]=str(Q/(profile+'-baseline'));argv[i+2]=str(src)
 out,r=run(profile+'-baseline-build',root,argv);assert r['exit']==0,r
 for mode in ['success','unwind']:
  out,r=run(profile+'-baseline-'+mode,root,[argv[i+1],mode]);assert r['exit']==1 and not r['asan_or_ubsan_error'],r
  assert 's_metadata_allocated == s_metadata_released' in (out/'stdout').read_text(),(r,(out/'stdout').read_text())
  if profile=='san':assert r['leaked_bytes']>0,r
 assert source_map=={n:sha(root/n) for n in source_map}
 for n,m in native.items():assert sha(B/n)==m['sha256']
 guards[profile]={'source_inputs':len(source_map),'native_inputs':len(native),'unchanged_before_after':True,'sealed_archive':'e508eb659bf6e70e42f5576d07dfb000af226cebcbeafdd23f6ab35e4cb0786f'}
assert before=={n:sha(W/n) for n in before};save(Q/'baseline-source-native-guards.json',guards);state['phase']='complete';save(Q/'baseline-state.json',state);print(json.dumps(state,indent=2))
