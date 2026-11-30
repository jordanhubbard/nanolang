from pathlib import Path
import subprocess,tarfile,json,datetime,time,os,signal,hashlib
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
root=Q/'source';root.mkdir();state={'phase':'prepare','head':'9192e280998886b7980cf5c22375ce79b6bc1604','commands':[]}
def save():(Q/'state.json').write_text(json.dumps(state,indent=2)+'\n')
save()
names=set(subprocess.check_output(['/usr/bin/git','ls-tree','--name-only','HEAD'],cwd=W,text=True).splitlines());wanted=['Makefile.gnu','Makefile','GNUmakefile','src','src_nano','tests','modules','scripts','tools','schema','spec','skills','stdlib','std','include','catalogs']
p=subprocess.Popen(['/usr/bin/git','archive','HEAD']+[n for n in wanted if n in names],cwd=W,stdout=subprocess.PIPE)
with tarfile.open(fileobj=p.stdout,mode='r|') as archive:archive.extractall(root,filter='data')
assert p.wait()==0
flags='-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
def run(label,argv):
 out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  child=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=child.pid);save()
  try:
   while child.poll() is None:
    assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat('2026-11-30T21:57:35+00:00')
    assert time.monotonic()-start<600
    try:child.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  except BaseException:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5);raise
 state['commands'].append({'label':label,'argv':argv,'cwd':str(root),'exit':child.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1'});state.pop('pid',None);save()
 print(label,child.returncode,flush=True)
run('original-clang-san',['make','-f','Makefile.gnu','-j2','CC=/usr/bin/clang-18','CFLAGS='+flags,'LDFLAGS=-fsanitize=address,undefined -lm -lcrypto','test-eval'])
if (root/'tests/test_eval_match_miss_child').exists():
 for n in ['test_eval','test_eval_match_miss_child']:
  path=root/'tests'/n
  if path.exists():
   raw=path.read_bytes();(Q/n).write_bytes(raw)
 run('direct-child',['./tests/test_eval_match_miss_child'])
state['phase']='complete';save()
