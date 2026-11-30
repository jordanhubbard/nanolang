from pathlib import Path
import json,hashlib,subprocess,os,time,signal,datetime,re
Q=Path(__file__).resolve().parent
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-child-1149-20261130')
F=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fatal-child-1149-20261130')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==122
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
state={'phase':'prepare','commands':[]};save(Q/'state.json',state)
for n in ['ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS','CC','CFLAGS','LDFLAGS','LD_PRELOAD','LD_AUDIT','MAKEFLAGS','MAKEFILES','CPATH','C_INCLUDE_PATH','LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','NANO_CC','NANO_CFLAGS','NANO_LDFLAGS','NANOLANG_ROOT','NANO_ROOT']:assert n not in os.environ,n
def run(label,root,args):
 guard();out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  p=subprocess.Popen(args,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=p.pid);save(Q/'state.json',state)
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
 r={'argv':args,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1','leaked_bytes':int(m[1]) if m else 0,'leaked_allocations':int(m[2]) if m else 0,'asan_or_ubsan_error':bool(re.search(r'ERROR: AddressSanitizer:|runtime error:',text+err)),'completed':'I completed my unchanged original method.' in text};save(out/'result.json',r);state['commands'].append(r);state.pop('pid',None);save(Q/'state.json',state);return r
cases=['record_literal_copy_and_escape','record_string_local_lifetime','empty_array_aliases','record_call_and_list_escape','record_alias_across_direct_calls','union_with_data']
manifest=json.loads((B/'manifest.json').read_text());old=json.loads((F/'results.json').read_text());guards={}
for profile in ['normal','san']:
 guard();root=B/(profile+'-source');inputs=json.loads((B/(profile+'-source-before.json')).read_text());assert inputs=={n:sha(root/n) for n in inputs}
 # I verify the exact retained objects/provider libraries against the previously sealed native receipt.
 native={n:meta for n,meta in manifest['members'].items() if n.startswith(profile+'-source/') and (n.endswith('.o') or n.endswith('.a') or n.endswith('.so'))}
 for n,meta in native.items():assert sha(B/n)==meta['sha256']
 guards[profile]={'source_inputs':len(inputs),'native_inputs':len(native),'source_maps_unchanged':True,'native_maps_unchanged':True,'binding':'e508eb659bf6e70e42f5576d07dfb000af226cebcbeafdd23f6ab35e4cb0786f'}
 source=Q/(profile+'-observer.c')
 rows='\n'.join('    if (strcmp(argv[1], "'+n+'") == 0) { test_eval_'+n+'(); puts("I completed my unchanged original method."); return 0; }' for n in cases)
 source.write_text('#define main original_eval_suite_main\n#include "'+str(root/'tests/test_eval.c')+'"\n#undef main\nint main(int argc, char **argv) {\n    setvbuf(stdout, NULL, _IONBF, 0);\n    if (argc != 2) return 2;\n'+rows+'\n    return 2;\n}\n')
 argv=list(next(r for r in old if r.get('phase')==profile+'-build')['argv']);i=argv.index('-o');argv[i+1]=str(Q/(profile+'-observer'));argv[i+2]=str(source)
 r=run(profile+'-build',root,argv);assert r['exit']==0,r
 for name in cases:
  r=run(profile+'-'+name,root,[argv[i+1],name]);assert r['completed'] and not r['asan_or_ubsan_error'],r
  assert r['exit']==(1 if r['leaked_bytes'] else 0),r
  if profile=='normal':assert r['exit']==0,r
 assert inputs=={n:sha(root/n) for n in inputs}
 for n,meta in native.items():assert sha(B/n)==meta['sha256']
save(Q/'source-native-guards.json',guards);state['phase']='complete';save(Q/'state.json',state);print(json.dumps(state,indent=2))
