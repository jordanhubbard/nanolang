from pathlib import Path
import subprocess,json,time,os,signal,re,datetime
Q=Path(__file__).resolve().parent
state={'phase':'prepare','commands':[]}
def save():(Q/'coroutine-baseline-state.json').write_text(json.dumps(state,indent=2)+'\n')
for profile in ['normal','san']:
 root=Q/(profile+'-merge-source');(root/'tests/coroutine-probe.c').write_bytes((Q/'coroutine-probe.c').read_bytes())
 original=(root/'Makefile.gnu').read_text();match=re.search(r'(test-eval-record-binding-ownership:[^\n]+\n)(\t[^\n]+\n)(\t[^\n]+)',original);assert match
 recipe=match.group(0).replace('test-eval-record-binding-ownership','test-eval-coroutine-probe').replace('test_eval_record_binding_ownership','coroutine-probe')
 (root/'Makefile.gnu').write_text(original+'\n'+recipe+'\n')
 argv=json.loads(Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-review-repair-1149-20261130',profile+'-make-command.json').read_text())+['test-eval-coroutine-probe'];label=Q/(profile+'-coroutine-baseline');label.mkdir();start=time.monotonic()
 assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat('2026-11-30T21:40:40+00:00')
 with (label/'stdout').open('wb') as out,(label/'stderr').open('wb') as err:
  p=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True);state.update(phase=profile,pid=p.pid);save()
  try:p.wait(timeout=600)
  except BaseException:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5);raise
 r={'argv':argv,'cwd':str(root),'exit':p.returncode,'seconds':time.monotonic()-start,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1'};state['commands'].append(r);state.pop('pid',None);save();print(profile,r['exit'])
state['phase']='complete';save()
