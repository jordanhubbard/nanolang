from pathlib import Path
import subprocess,json,time,os,signal,shutil,hashlib,datetime
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/map-owner-1295-20261130/review-fixed')
state={'phase':'prepare','commands':[]}
def save():(Q/'merge-native-state.json').write_text(json.dumps(state,indent=2)+'\n')
def guard():assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat('2026-11-30T21:33:17+00:00')-datetime.timedelta(seconds=30)
for profile in ['normal','san']:
 guard();root=Q/(profile+'-merge-source');shutil.copytree(P/(profile+'-source'),root,copy_function=shutil.copy2);shutil.copy2(W/'Makefile.gnu',root/'Makefile.gnu')
 cmd=json.loads(Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-review-repair-1149-20261130',profile+'-make-command.json').read_text())+['test-parser-spread-ownership']
 label=Q/(profile+'-parser-spread');label.mkdir();start=time.monotonic()
 with (label/'stdout').open('wb') as out,(label/'stderr').open('wb') as err:
  p=subprocess.Popen(cmd,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True);state.update(phase=profile,pid=p.pid);save()
  try:
   while p.poll() is None:
    guard();assert time.monotonic()-start<600
    try:p.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  except BaseException:
   os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5);raise
 r={'argv':cmd,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1'};state['commands'].append(r);state.pop('pid',None);save();assert p.returncode==0,r
state['phase']='complete';save();print(json.dumps(state,indent=2))
