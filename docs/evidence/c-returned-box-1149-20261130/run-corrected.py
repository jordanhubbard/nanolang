from pathlib import Path
import json,os,time,datetime,signal,re,subprocess,hashlib,tarfile,shutil
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/spread-literal-1149-20261130')
F=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fatal-child-1149-20261130')
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==125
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
assert json.loads((B/'seal-result.json').read_text())['sha256']=='37352d7d6eb25aa2298a2bb7c8dc19e54f80b541597f1c55b06f011b362d58b7'
manifest=json.loads((B/'manifest.json').read_text());old=json.loads((F/'results.json').read_text());overlay=sha(W/'tests/test_eval.c');provider=Path('/usr/bin/cc').resolve();provider_sha=sha(provider);save(Q/'provider.json',{'path':str(provider),'sha256':provider_sha,'uname':list(os.uname()),'LD_LIBRARY_PATH':os.environ.get('LD_LIBRARY_PATH'),'base':'8a0509caeaabd0343893d475844700ce542c6c05','native_archive_sha256':manifest['sha256'],'overlay_sha256':overlay,'fence':125})
for profile in ['normal','san']:
 guard();root=Q/(profile+'-source');root.mkdir(exist_ok=True);assert not any(root.iterdir())
 with tarfile.open(Q/'source-complete.tar') as t:t.extractall(root,filter='data')
 (root/'tests/test_eval.c').write_bytes((W/'tests/test_eval.c').read_bytes())
 # Exact provider bytes are shared read-only; I never invoke Make or replace a provider object.
 native={n:m for n,m in manifest['members'].items() if n.startswith(profile+'-source/') and n.endswith(('.o','.a','.so'))}
 for n,m in native.items():
  src=B/n;assert sha(src)==m['sha256'];dst=root/Path(n).relative_to(profile+'-source');dst.parent.mkdir(parents=True,exist_ok=True);os.link(src,dst)
 before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()};save(Q/(profile+'-source-native-before.json'),before)
 assert sha(root/'src/eval.c')==manifest['final_source']['src/eval.c']
 # Link exactly the original evaluator object/flag list with only the C entry source changed.
 base=list(next(r for r in old if r.get('phase')==profile+'-build')['argv']);oi=base.index('-o')
 def build(label,source,dest):
  a=list(base);a[oi+1]=str(dest);a[oi+2]=str(source);out,r=run(profile+'-'+label,root,a);assert r['exit']==0,r;return str(dest)
 build('helper-build',root/'tests/test_eval_match_miss_child.c',root/'tests/test_eval_match_miss_child')
 parent=build('full-build',root/'tests/test_eval.c',Q/(profile+'-full-eval'))
 slice=root/'tests/returned_box_slice.c';slice.write_text('#define main original_eval_suite_main\n#include "test_eval.c"\n#undef main\nint main(void) { setvbuf(stdout,NULL,_IONBF,0); test_eval_record_literal_copy_and_escape(); puts("I completed my original returned-Box method."); return 0; }\n')
 method=build('method-build',slice,Q/(profile+'-returned-box'))
 out,r=run(profile+'-method',root,[method]);assert 'I completed my original returned-Box method.' in (out/'stdout').read_text();assert not r['asan_or_ubsan_error'],r
 assert (r['exit'],r['leaked_bytes'],r['leaked_allocations'])==((0,0,0) if profile=='normal' else (1,66912,1575)),r
 # Existing C caller/nested/array survival controls use the same unmodified runtime providers.
 unit=build('caller-build',root/'tests/test_eval_record_binding_ownership.c',Q/(profile+'-caller-controls'))
 out,r=run(profile+'-caller-controls',root,[unit]);assert r['exit']==0 and not r['asan_or_ubsan_error'] and not r['leaked_bytes'],r
 out,r=run(profile+'-full',root,[parent]);assert r['full_completion'] and not r['asan_or_ubsan_error'],r
 assert (r['exit'],r['leaked_bytes'],r['leaked_allocations'])==((0,0,0) if profile=='normal' else (1,127466,3380)),r
 after={n:sha(root/n) for n in before};save(Q/(profile+'-source-native-after.json'),after);assert before==after
 for n,m in native.items():assert sha(B/n)==m['sha256']
assert overlay==sha(W/'tests/test_eval.c');assert provider_sha==sha(provider)
state['phase']='complete';save(Q/'state.json',state);print(json.dumps(state,indent=2))
