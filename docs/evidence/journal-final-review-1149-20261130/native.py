from pathlib import Path
import subprocess,json,time,os,signal,shutil,datetime,sys,hashlib
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
label,profile,*targets=sys.argv[1:];root=Q/(profile+'-merge-source');out=Q/label;out.mkdir()
for name in ['src/eval.c','tests/test_eval_record_binding_ownership.c','Makefile.gnu']:
 if label.endswith('-fixed') or 'red' in label and name.startswith('tests/'):
  shutil.copy2(W/name,root/name)
source={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['src/eval.c','tests/test_eval_record_binding_ownership.c','Makefile.gnu']}
argv=json.loads(Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-review-repair-1149-20261130',profile+'-make-command.json').read_text())+targets
state={'phase':'running','argv':argv,'cwd':str(root),'sources':source,'deadline_seconds':600,'ASAN_OPTIONS':'detect_leaks=1'}
def save():(out/'result.json').write_text(json.dumps(state,indent=2)+'\n')
start=time.monotonic()
with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
 p=subprocess.Popen(argv,cwd=root,env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state['pid']=p.pid;save()
 try:
  while p.poll() is None:
   assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat('2026-11-30T21:40:40+00:00')
   assert time.monotonic()-start<600
   try:p.wait(timeout=1)
   except subprocess.TimeoutExpired:pass
 except BaseException:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5);raise
state.update(phase='complete',exit=p.returncode,seconds=time.monotonic()-start);state.pop('pid',None)
image=root/'obj/test_eval_record_binding_ownership'
if image.exists():
 shutil.copy2(image,out/image.name);state['image_sha256']=hashlib.sha256(image.read_bytes()).hexdigest()
save();print(json.dumps(state,indent=2))
