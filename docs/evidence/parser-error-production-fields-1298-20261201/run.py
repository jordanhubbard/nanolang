from pathlib import Path
import os,sys,json,hashlib,subprocess,signal,time,datetime
q=Path(__file__).resolve().parent;r=q/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
save=lambda n,v:(q/n).write_text(json.dumps(v,indent=2)+'\n')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert os.geteuid() in (0,1000)
identity_kw=dict(user=1000,group=1000,extra_groups=os.getgrouplist('jkh',1000)) if os.geteuid()==0 else {}
setup=json.loads((q/'setup.json').read_text());assert (q/'review.json').exists()
worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'];assert datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+320
assert sha(r/'bin/nanoc_c')==setup['image_sha256'];assert sha(r/'src_nano/parser.nano')==setup['parser_after']
tracked=[]
for ent in subprocess.check_output(['git','ls-tree','-rz',setup['source']],cwd=w).split(b'\0'):
 if not ent:continue
 meta,n=ent.split(b'\t',1);name=os.fsdecode(n)
 if name.startswith('docs/'):continue
 p=r/name;data=p.read_bytes();blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
 if name=='src_nano/parser.nano':assert sha(p)==setup['parser_after']
 else:assert blob==meta.split()[2].decode(),name
 tracked.append(p)
paths=tracked+[r/'bin/nanoc_c',Path('/usr/bin/cc').resolve(),Path('/usr/bin/ld').resolve(),Path('/lib/aarch64-linux-gnu/libm.so.6').resolve(),Path('/lib/aarch64-linux-gnu/libcrypto.so.3').resolve(),Path('/home/linuxbrew/.linuxbrew/lib/libffi.so.8').resolve(),Path(__file__)]
paths.extend(p for n in ['bin','lib'] for p in (r/n).rglob('*') if p.is_file())
before={str(p):sha(p) for p in paths};save('identities-before.json',before)
(q/'environment.py').write_text("import os,json; print(json.dumps({n:os.environ.get(n) for n in ['CC','LDFLAGS','NANO_BUILD_CACHE']}))\n")
(q/'environment.mk').write_text('.PHONY: __nano_observe_original_test_environment\n__nano_observe_original_test_environment:\n\t@python3 '+str(q/'environment.py')+'\n')
base=dict(os.environ,PATH='/usr/bin:/bin',HOME='/home/jkh',USER='jkh',LOGNAME='jkh')
for k in list(base):
 if k.startswith(('NANO_','GH_TOKEN','GITHUB_TOKEN')):base.pop(k)
exports=json.loads(subprocess.check_output(['make','--no-print-directory','-f','Makefile.gnu','-f',str(q/'environment.mk'),'CC=cc','__nano_observe_original_test_environment'],cwd=r,env=base,text=True,**identity_kw))
assert exports=={'CC':'cc','LDFLAGS':'-lm -lcrypto -lffi  -rdynamic','NANO_BUILD_CACHE':str(r/'obj/module_cache')},exports
save('make-exports.json',exports)
env=dict(base,**exports,TMPDIR=str(q/'tmp'));assert not any(k in env for k in ['NANO_SHADOW_TIMEOUT_SECONDS','NANO_SHADOW_TRACE','NANO_SHADOW_PHASE_TRACE','NANO_TRACE_BUILD'])
argv=[str(r/'bin/nanoc_c'),str(r/'tests/selfhost_shadow_emitter.nano'),'-o',str(q/'output/emitter')]
save('invocation.json',{'argv':argv,'cwd':str(r),'environment':env,'command_seconds':300,'shadow_seconds':10,'untraced':True,'selection':'full original default dependencies and root','run_count':1,'candidate':'two production getter calls','qualification':False})
start=time.monotonic();p=subprocess.Popen(argv,cwd=r,env=env,**identity_kw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
status=Path(f'/proc/{p.pid}/status').read_text();identity={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in status.splitlines() if line.startswith(('Uid:','Gid:','CapEff:','CapPrm:','CapAmb:'))};assert all(int(x)==1000 for x in identity['Uid'].split());assert all(int(identity[k],16)==0 for k in ['CapEff','CapPrm','CapAmb']);save('product-identity.json',dict(identity,pid=p.pid))
expired=False
try:out,err=p.communicate(timeout=300)
except subprocess.TimeoutExpired:
 expired=True;os.killpg(p.pid,signal.SIGKILL);out,err=p.communicate()
(q/'command.stdout').write_bytes(out);(q/'command.stderr').write_bytes(err)
after={str(x):sha(x) for x in paths};save('identities-after.json',after);save('guard.json',{'count':len(before),'equal':before==after});assert before==after
result={'returncode':p.returncode,'command_timeout':expired,'elapsed_seconds':time.monotonic()-start,'output_exists':(q/'output/emitter').exists(),'output_sha256':sha(q/'output/emitter') if (q/'output/emitter').exists() else None,'guard_equal':before==after,'qualification':False,'complete':True}
save('result.json',result);print(json.dumps(result));print(err.decode(errors='replace')[-1800:])
