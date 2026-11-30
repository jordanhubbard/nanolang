from pathlib import Path
import subprocess,json,time,os,signal,datetime,shutil
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-final-review-1149-20261130')
state={'phase':'prepare','commands':[]}
def save():(Q/'gcc-state.json').write_text(json.dumps(state,indent=2)+'\n')
def run(label,argv):
 out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  child=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=child.pid);save()
  try:
   while child.poll() is None:
    assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat('2026-11-30T22:03:00+00:00')
    assert time.monotonic()-start<600
    try:child.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  except BaseException:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5);raise
 state['commands'].append({'label':label,'argv':argv,'cwd':str(root),'exit':child.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1'});state.pop('pid',None);save()
 print(label,child.returncode,flush=True)
for profile in ['normal','san']:
 root=Q/('gcc-'+profile+'-source');shutil.copytree(P/(profile+'-merge-source'),root,copy_function=shutil.copy2)
 for name in ['tests/test_eval.c','Makefile.gnu']:shutil.copy2(W/name,root/name)
 argv=json.loads(Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-review-repair-1149-20261130',profile+'-make-command.json').read_text())+['test-eval','test-parser-spread-ownership']
 run('gcc-'+profile+'-fixed',argv);assert state['commands'][-1]['exit']==0,state
state['phase']='complete';save()
