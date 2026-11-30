from pathlib import Path
import subprocess,tarfile,json,datetime,time,os,signal,hashlib
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
HEAD='f6d081f6b06efc7fb012eafc7f9f6198f4cabcc4';root=Q/'current-source';root.mkdir()
state={'phase':'prepare','head':HEAD,'commands':[]}
def save():(Q/'current-state.json').write_text(json.dumps(state,indent=2)+'\n')
save()
assert 'NANO_SHADOW_TIMEOUT_SECONDS' not in os.environ
names=set(subprocess.check_output(['/usr/bin/git','ls-tree','--name-only',HEAD],cwd=W,text=True).splitlines());wanted=['Makefile.gnu','Makefile','GNUmakefile','src','src_nano','tests','modules','scripts','tools','schema','spec','skills','stdlib','std','include','catalogs']
p=subprocess.Popen(['/usr/bin/git','archive',HEAD]+[n for n in wanted if n in names],cwd=W,stdout=subprocess.PIPE)
with tarfile.open(fileobj=p.stdout,mode='r|') as archive:archive.extractall(root,filter='data')
assert p.wait()==0
scratch=Q/'scratch';scratch.mkdir()
def run(label,argv,deadline):
 out=Q/label;out.mkdir();start=time.monotonic()
 with (out/'stdout').open('wb') as so,(out/'stderr').open('wb') as se:
  child=subprocess.Popen(argv,cwd=root,env=dict(os.environ,TMPDIR=str(scratch)),stdin=subprocess.DEVNULL,stdout=so,stderr=se,start_new_session=True);state.update(phase=label,pid=child.pid);save()
  try:
   while child.poll() is None:
    assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat('2026-11-30T22:26:00+00:00')
    assert time.monotonic()-start<deadline
    try:child.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  except BaseException:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5);raise
 r={'label':label,'argv':argv,'cwd':str(root),'exit':child.returncode,'seconds':time.monotonic()-start,'deadline_seconds':deadline,'default_shadow_seconds':10,'NANO_SHADOW_TIMEOUT_SECONDS':'unset'};state['commands'].append(r);state.pop('pid',None);save();print(label,r['exit'],flush=True)
run('current-build',['make','-f','Makefile.gnu','-j2','CC=/usr/bin/cc','CFLAGS=-Wall -Wextra -Werror -std=c99 -g -O3 -ftree-vectorize -fPIC -Isrc -D_GNU_SOURCE','bin/nanoc_c'],600)
assert state['commands'][-1]['exit']==0,state
run('current-emitter-setup',[str(root/'bin/nanoc_c'),str(root/'tests/selfhost_shadow_emitter.nano'),'-o',str(Q/'current-emitter')],300)
state['phase']='complete';state['compiler_sha256']=hashlib.sha256((root/'bin/nanoc_c').read_bytes()).hexdigest();save()
