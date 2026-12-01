from pathlib import Path
import json,os,time,datetime,signal,re,subprocess,hashlib,tarfile,shutil
Q=Path(__file__).resolve().parent
P=Q
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/union-literal-inputs-1149-20261130')
F=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fatal-child-1149-20261130')
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
 w=json.loads((P/'worker.json').read_text());assert w['lease']['current'] and w['fence']==141
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
state={'phase':'prepare','commands':[]};save(Q/'fixed-state.json',state)
for n in ['ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS','CC','CFLAGS','LDFLAGS','LD_PRELOAD','LD_AUDIT','MAKEFLAGS','MAKEFILES','CPATH','C_INCLUDE_PATH','LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','NANO_CC','NANO_CFLAGS','NANO_LDFLAGS','NANOLANG_ROOT','NANO_ROOT']:assert n not in os.environ,n
def run(label,root,argv):
 guard();out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  p=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=p.pid);save(Q/'fixed-state.json',state)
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
 r={'argv':argv,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1','leaked_bytes':int(m[1]) if m else 0,'leaked_allocations':int(m[2]) if m else 0,'asan_or_ubsan_error':bool(re.search(r'ERROR: AddressSanitizer:|runtime error:',text+err)),'full_completion':'All eval tests passed!' in text};save(out/'result.json',r);state['commands'].append(r);state.pop('pid',None);save(Q/'fixed-state.json',state);return out,r



O=Q.parent/'result-helper-lifetime-1149-20261130/final-fixed'
overlays=['src/eval.c','tests/test_eval_cross_environment.c','Makefile.gnu']
save(Q/'overlay.json',{n:sha(W/n) for n in overlays})
for profile in ['normal','san']:
 root=Q/(profile+'-source');shutil.copytree(O/(profile+'-source'),root,copy_function=shutil.copy2)
 for n in overlays:
  if not (root/n).exists() or sha(root/n)!=sha(W/n):shutil.copy2(W/n,root/n)
 cmd=json.loads((P.parent/'journal-review-repair-1149-20261130'/(profile+'-make-command.json')).read_text())
 out,r=run(profile+'-fixed-units',root,cmd+['test-eval-cross-environment-context','test-eval-result-lifetime','test-eval-value-journal','stage1','test-shadow-array-ownership','test-eval-record-binding-ownership','test-eval-public-temporary-arrays','test-eval-scalar-projection-ownership','test-eval-carrier-string-scopes']);assert r['exit']==0 and not r['asan_or_ubsan_error'],r
 for target in ['test-parser','test-eval-effect-metadata-ownership','test-eval']:
  out,r=run(profile+'-fixed-'+target,root,cmd+[target]);assert not r['asan_or_ubsan_error'],r
  if profile=='normal' or target in ['test-parser','test-eval-effect-metadata-ownership']:assert r['exit']==0,r
  else:assert r['exit']==2 and r['full_completion'] and (r['leaked_bytes'],r['leaked_allocations'])==(852,6),r
 for mode in [0,1,2,3,7]:
  out,r=run(profile+'-remaining-lifetime-'+str(mode),root,[str(root/'obj/test_eval_cross_environment'),str(mode)])
  expected='!env_owns_shadow_array(owner.env, held.as.array_val)' if mode in [3,7] else '!env_journal_owns(owner.env, held)'
  assert r['exit']!=0 and 'FAILED: '+expected in (out/'stdout').read_text() and not r['asan_or_ubsan_error'],r
 assert all(sha(root/n)==sha(W/n) for n in overlays)
state['phase']='complete';save(Q/'fixed-state.json',state);print(json.dumps(state,indent=2))
