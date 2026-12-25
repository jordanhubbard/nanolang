from pathlib import Path
import hashlib,json,os,re,signal,subprocess,tarfile,time,shutil,datetime
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/literal-call-1149-20261130')
F=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fatal-child-1149-20261130')
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==119
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
for n in ['ASAN_OPTIONS','UBSAN_OPTIONS','LSAN_OPTIONS','CC','CFLAGS','LDFLAGS','LD_PRELOAD','LD_AUDIT','MAKEFLAGS','MAKEFILES','CPATH','C_INCLUDE_PATH','LIBRARY_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','NANO_CC','NANO_CFLAGS','NANO_LDFLAGS','NANOLANG_ROOT','NANO_ROOT']:assert n not in os.environ,n
state=json.loads((Q/'state.json').read_text());state['phase']='resume-san';save(Q/'state.json',state)
def interrupt(sig,frame):raise SystemExit('I stop after signal '+str(sig))
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGHUP,interrupt)
def run(label,root,argv):
 guard();out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  p=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True)
  state.update(phase=label,pid=p.pid);save(Q/'state.json',state)
  try:
   while p.poll() is None:
    guard();assert time.monotonic()-start<600,'original component deadline'
    try:p.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  except BaseException:
   try:os.killpg(p.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   p.wait(timeout=5);raise
 text=(out/'stdout').read_text();err=(out/'stderr').read_text();m=re.search(r'SUMMARY: AddressSanitizer: (\d+) byte\(s\) leaked in (\d+) allocation',text+err)
 r={'argv':argv,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1','leaked_bytes':int(m[1]) if m else 0,'leaked_allocations':int(m[2]) if m else 0,'asan_or_ubsan_error':bool(re.search(r'ERROR: AddressSanitizer:|runtime error:',text+err)),'original_full_completion':'All eval tests passed!' in text,'observer_completion':'I completed my fresh-child diagnostic.' in text}
 save(out/'result.json',r);state['commands'].append(r);state.pop('pid',None);save(Q/'state.json',state);return out,r
base_commit=subprocess.check_output(['/usr/bin/git','rev-parse','HEAD'],cwd=W,text=True).strip()
tree={}
for row in subprocess.check_output(['/usr/bin/git','ls-tree','-rz',base_commit],cwd=W).split(b'\0'):
 if not row:continue
 meta,name=row.split(b'\t');mode,typ,oid=meta.split();tree[name.decode()]=oid.decode()
overlay_names=['src/eval.c','tests/test_eval_record_binding_ownership.c','Makefile.gnu','tests/test_eval.c','tests/test_eval_match_miss_child.c']
overlays={n:sha(W/n) for n in overlay_names};save(Q/'overlay.json',overlays)
provider=Path('/usr/bin/cc').resolve();provider_sha=sha(provider);save(Q/'provider.json',{'cc':str(provider),'sha256':provider_sha,'uname':list(os.uname()),'LD_LIBRARY_PATH':os.environ.get('LD_LIBRARY_PATH'),'fence':119,'base':base_commit})
old_results=json.loads((F/'results.json').read_text())
for profile in ['san']:
 guard();root=Q/(profile+'-source');root.mkdir(exist_ok=True);assert not (root/'obj').exists()
 with tarfile.open(B/'current-source.tar') as t:t.extractall(root,filter='data')
 for n in overlay_names:(root/n).write_bytes((W/n).read_bytes())
 before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()};save(Q/(profile+'-source-before.json'),before)
 tracked=0
 for n in before:
  if n in overlay_names:continue
  assert n in tree,('untracked source input',n)
  data=(root/n).read_bytes();oid=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
  assert oid==tree[n],('source drift',n,oid,tree[n]);tracked+=1
 save(Q/(profile+'-git-inputs.json'),{'base':base_commit,'exact_git_blobs':tracked,'overlays':overlays})
 build=next(r for r in old_results if r.get('phase')==profile+'-build')['argv']
 flags='-Wall -Wextra -Werror -std=c99 -g '+('-O2' if profile=='normal' else '-O1')+' -fPIC -Isrc -D_GNU_SOURCE'
 if profile=='san':flags+=' -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
 ld='-lm -lcrypto' if profile=='normal' else '-fsanitize=address,undefined -lm -lcrypto'
 make=['make','-f','Makefile.gnu','-j2','CC=/usr/bin/cc','CFLAGS='+flags,'LDFLAGS='+ld]
 try:
  out,r=run(profile+'-build-helper',root,make+['tests/test_eval_match_miss_child']);assert r['exit']==0,r
  helper=root/'tests/test_eval_match_miss_child';retained=Q/(profile+'-helper');shutil.copy2(helper,retained)
  source=root/'tests/test_eval_fresh_child_observer.c'
  source.write_text('''#define main original_eval_suite_main
#include "test_eval.c"
#undef main
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc > 1 && strcmp(argv[1], "map-prefix") == 0) test_eval_hashmap_operations();
    test_eval_match_miss_is_terminal();
    puts("I completed my fresh-child diagnostic.");
    return 0;
}
''')
  argv=list(build);idx=argv.index('-o');argv[idx+1]=str(Q/(profile+'-observer'));argv[idx+2]=str(source)
  out,r=run(profile+'-build-observer',root,argv);assert r['exit']==0,r
  observer=argv[idx+1]
  out,r=run(profile+'-fatal-only',root,[observer]);assert r['exit']==0 and r['observer_completion'] and not r['asan_or_ubsan_error'],r
  out,r=run(profile+'-map-prefix',root,[observer,'map-prefix']);assert r['observer_completion'] and not r['asan_or_ubsan_error'],r
  assert (r['exit'],r['leaked_bytes'],r['leaked_allocations'])==((0,0,0) if profile=='normal' else (1,428,4)),r
  # Missing child: the original exit-status assertion must refuse setup90.
  helper.rename(helper.with_suffix('.held'))
  try:
   out,r=run(profile+'-missing-child',root,[observer]);assert r['exit']!=0 and not r['observer_completion'] and 'WEXITSTATUS(status) == EXIT_FAILURE' in (out/'stdout').read_text(),r
  finally:helper.with_suffix('.held').rename(helper)
  # Wrong child: exit1 alone must not satisfy the original diagnostic assertion.
  helper.rename(helper.with_suffix('.held'))
  try:
   helper.symlink_to('/bin/false')
   out,r=run(profile+'-wrong-child',root,[observer]);assert r['exit']!=0 and not r['observer_completion'] and 'strstr(message,' in (out/'stdout').read_text(),r
  finally:helper.unlink();helper.with_suffix('.held').rename(helper)
  if profile=='san':
   leaksource=root/'tests/test_eval_fresh_child_leak_control.c'
   leaksource.write_text('''#define main original_eval_suite_main
#include "test_eval.c"
#undef main
static void *volatile my_deliberate_leak;
int main(void) {
    my_deliberate_leak = malloc(123);
    if (!my_deliberate_leak) _exit(90);
    memset(my_deliberate_leak, 42, 123);
    my_deliberate_leak = NULL;
    test_eval_unchecked_match_child();
    return 91;
}
''')
   leakargv=list(argv);leakargv[idx+1]=str(Q/'san-leaking-helper');leakargv[idx+2]=str(leaksource)
   out,r=run('san-build-leak-control',root,leakargv);assert r['exit']==0,r
   out,r=run('san-leak-control-direct',root,[str(Q/'san-leaking-helper')]);assert r['exit']==1 and r['leaked_bytes']==123 and r['leaked_allocations']==1 and not r['asan_or_ubsan_error'],r
   helper.rename(helper.with_suffix('.held'))
   try:
    shutil.copy2(Q/'san-leaking-helper',helper)
    out,r=run('san-leaking-child-refusal',root,[observer]);assert r['exit']!=0 and not r['observer_completion'] and '!truncated' in (out/'stdout').read_text(),r
   finally:helper.unlink();helper.with_suffix('.held').rename(helper)
  out,r=run(profile+'-original-full',root,make+['test-eval'])
  assert not r['asan_or_ubsan_error'],r
  if profile=='normal':assert r['exit']==0 and r['original_full_completion'],r
  else:
   assert r['exit']==2 and r['leaked_bytes']>0,r
   # I retain the first later failure if the full completion marker is absent.
   for n in ['tests/test_eval','tests/test_eval_match_miss_child']:shutil.copy2(root/n,Q/('san-full-'+Path(n).name))
 finally:
  after={n:sha(root/n) for n in before};save(Q/(profile+'-source-after.json'),after);assert before==after
assert overlays=={n:sha(W/n) for n in overlay_names};assert sha(provider)==provider_sha
state['phase']='complete';save(Q/'state.json',state);print(json.dumps(state,indent=2))
