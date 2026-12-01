from pathlib import Path
import subprocess,json,time,os,signal,datetime,shutil
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
root=Q/'source';state={'phase':'prepare','commands':[]}
def save():(Q/'fixed-state.json').write_text(json.dumps(state,indent=2)+'\n')
flags='-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
shutil.copy2(W/'tests/test_eval.c',root/'tests/test_eval.c')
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
run('fixed-clang-full',['make','-f','Makefile.gnu','-j2','CC=/usr/bin/clang-18','CFLAGS='+flags,'LDFLAGS=-fsanitize=address,undefined -lm -lcrypto','test-eval'])
assert state['commands'][-1]['exit']==0,state
state['phase']='complete';save()
