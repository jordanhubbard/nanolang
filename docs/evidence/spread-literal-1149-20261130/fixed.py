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
state={'phase':'prepare','commands':[]};save(Q/'fixed-state.json',state)
for n in ['ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS','CC','CFLAGS','LDFLAGS','LD_PRELOAD','LD_AUDIT','MAKEFLAGS','MAKEFILES','CPATH','C_INCLUDE_PATH','LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','NANO_CC','NANO_CFLAGS','NANO_LDFLAGS','NANOLANG_ROOT','NANO_ROOT']:assert n not in os.environ,n
def run(label,root,args):
 guard();out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  p=subprocess.Popen(args,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=p.pid);save(Q/'fixed-state.json',state)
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
 r={'argv':args,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1','leaked_bytes':int(m[1]) if m else 0,'leaked_allocations':int(m[2]) if m else 0,'asan_or_ubsan_error':bool(re.search(r'ERROR: AddressSanitizer:|runtime error:',text+err))};save(out/'result.json',r);state['commands'].append(r);state.pop('pid',None);save(Q/'fixed-state.json',state);return out,r

import tarfile,shutil
state['phase']='prepare-fixed';save(Q/'fixed-state.json',state)
commit=subprocess.check_output(['/usr/bin/git','rev-parse','HEAD'],cwd=W,text=True).strip();tree={}
for row in subprocess.check_output(['/usr/bin/git','ls-tree','-rz',commit],cwd=W).split(b'\0'):
 if row:
  meta,name=row.split(b'\t');tree[name.decode()]=meta.split()[2].decode()
overlay_names=['src/eval.c','tests/test_eval_record_binding_ownership.c'];overlay={n:sha(W/n) for n in overlay_names};save(Q/'fixed-overlay.json',overlay)
provider=Path('/usr/bin/cc').resolve();provider_sha=sha(provider);save(Q/'provider.json',{'path':str(provider),'sha256':provider_sha,'uname':list(os.uname()),'LD_LIBRARY_PATH':os.environ.get('LD_LIBRARY_PATH'),'base':commit,'fence':123})
# I use the original test-specific evaluator/env/IO objects and original flags.
make=(W/'Makefile.gnu').read_text();target=next(x for x in make.splitlines() if x.startswith('test-eval-record-binding-ownership:'))
link=next(x for x in make.splitlines() if '-o $(OBJ_DIR)/test_eval_record_binding_ownership tests/test_eval_record_binding_ownership.c ' in x)
mk=target.replace('test-eval-record-binding-ownership:','build-spread-original-slice:')+'\n'+link.replace('$(OBJ_DIR)/test_eval_record_binding_ownership tests/test_eval_record_binding_ownership.c','$(OBJ_DIR)/spread_original_slice tests/spread_original_slice.c')+'\n'
(Q/'original-slice.mk').write_text(mk)
for profile in ['normal','san']:
 guard();root=Q/(profile+'-source');root.mkdir()
 with tarfile.open(Q/'source.tar') as t:t.extractall(root,filter='data')
 for n in overlay_names:(root/n).write_bytes((W/n).read_bytes())
 before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()};save(Q/(profile+'-source-before.json'),before)
 count=0
 for n in before:
  if n in overlay_names:continue
  assert n in tree,n
  b=(root/n).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==tree[n],n;count+=1
 save(Q/(profile+'-git-inputs.json'),{'base':commit,'exact_git_blobs':count,'overlays':overlay})
 (root/'tests/spread_original_slice.c').write_text('#define main original_eval_suite_main\n#include "test_eval.c"\n#undef main\nint main(void) { setvbuf(stdout,NULL,_IONBF,0); test_eval_record_literal_copy_and_escape(); puts("I completed my unchanged original spread method."); return 0; }\n')
 flags='-Wall -Wextra -Werror -std=c99 -g '+('-O2' if profile=='normal' else '-O1')+' -fPIC -Isrc -D_GNU_SOURCE'
 if profile=='san':flags+=' -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
 ld='-lm -lcrypto' if profile=='normal' else '-fsanitize=address,undefined -lm -lcrypto'
 cmd=['make','-f','Makefile.gnu','-f',str(Q/'original-slice.mk'),'-j2','CC=/usr/bin/cc','CFLAGS='+flags,'LDFLAGS='+ld]
 try:
  out,r=run(profile+'-fixed-boundaries',root,cmd+['stage1','test-shadow-array-ownership','test-eval-record-binding-ownership','test-eval-public-temporary-arrays','build-spread-original-slice']);assert r['exit']==0 and not r['asan_or_ubsan_error'],r
  out,r=run(profile+'-fixed-original-method',root,[str(root/'obj/spread_original_slice')]);assert 'I completed my unchanged original spread method.' in (out/'stdout').read_text();assert not r['asan_or_ubsan_error']
  assert (r['exit'],r['leaked_bytes'],r['leaked_allocations'])==((0,0,0) if profile=='normal' else (1,97212,2375)),r
  for target in ['test-parser','test-eval-effect-metadata-ownership','test-eval']:
   out,r=run(profile+'-fixed-'+target,root,cmd+[target]);assert not r['asan_or_ubsan_error'],r
   if profile=='normal' or target=='test-parser':assert r['exit']==0,r
   elif target=='test-eval-effect-metadata-ownership':assert (r['exit'],r['leaked_bytes'],r['leaked_allocations'])==(2,2326,67),r
   else:assert (r['exit'],r['leaked_bytes'],r['leaked_allocations'])==(2,157766,4180),r
   if target=='test-eval':assert 'All eval tests passed!' in (out/'stdout').read_text(),r
 finally:
  after={n:sha(root/n) for n in before};save(Q/(profile+'-source-after.json'),after);assert before==after
assert overlay=={n:sha(W/n) for n in overlay_names};assert sha(provider)==provider_sha
state['phase']='complete';save(Q/'fixed-state.json',state);print(json.dumps(state,indent=2))
