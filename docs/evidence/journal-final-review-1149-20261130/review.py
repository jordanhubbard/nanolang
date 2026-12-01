from pathlib import Path
import subprocess,json,time,os,signal
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
argv=['claude','--output-format','json','--tools','Read,Grep,Glob','--allowedTools','Read,Grep,Glob','--permission-mode','dontAsk','--prompt-suggestions','false','--print',(Q/'prompt.txt').read_text()]
state={'phase':'whole-journal-source-review','deadline_seconds':600}
def save(): (Q/'state.json').write_text(json.dumps(state,indent=2)+'\n')
with (Q/'stdout').open('wb') as out,(Q/'stderr').open('wb') as err:
 p=subprocess.Popen(argv,cwd=W,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True);state['pid']=p.pid;save();start=time.monotonic()
 try:p.wait(timeout=600)
 except BaseException:
  os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5);raise
state.update(phase='complete',exit=p.returncode,seconds=time.monotonic()-start);state.pop('pid',None);save();assert p.returncode==0
r=json.loads((Q/'stdout').read_text());assert r['result'];(Q/'claude-review.json').write_text(json.dumps(r,indent=2)+'\n')
print(r['result'])
