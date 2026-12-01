from pathlib import Path
import os,json,hashlib,subprocess,signal,time,datetime,platform
q=Path(__file__).resolve().parent;r=q/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');ref='cbcac8641448c60a2c12ecfb412be3a9188d375f'
changed=json.loads((q/'source-base.json').read_text())['changed']
save=lambda name,value:(q/name).write_text(json.dumps(value,indent=2)+'\n');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert os.geteuid()==1000
assert (q/'tmp').is_dir() and os.access(q/'tmp',os.W_OK)
assert (q/'output').is_dir() and os.access(q/'output',os.W_OK)
assert not (q/'output/emitter').exists()
assert json.loads((q/'control-v2/result.json').read_text())['exit_code']==0
assert json.loads((q/'source-proof.json').read_text())['written_counted_retire_normalized_equal']
worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+320
assert json.loads((q/'authorization.json').read_text())['diagnostic_shadow_seconds']==60
binary=r/'bin/nanoc_c';assert sha(binary)=='ce0fb20a935b24ca6231a94eedd9ea98f3cab5a6fd948fbbc1fc3d265619176d'
paths=[]
for ent in subprocess.check_output(['git','ls-tree','-rz',ref],cwd=w).split(b'\0'):
 if not ent:continue
 meta,n=ent.split(b'\t',1);name=os.fsdecode(n)
 if name.startswith('docs/'):continue
 p=r/name;data=p.read_bytes()
 if name in changed:assert hashlib.sha256(data).hexdigest()==changed[name],name
 else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==meta.split()[2].decode(),name
 paths.append(p)
paths.extend(p for name in ['bin','lib'] for p in (r/name).rglob('*') if p.is_file())
paths.extend([Path('/usr/bin/cc').resolve(),Path('/usr/bin/ld').resolve(),Path('/lib/aarch64-linux-gnu/libm.so.6').resolve(),Path('/lib/aarch64-linux-gnu/libcrypto.so.3').resolve(),Path('/home/linuxbrew/.linuxbrew/lib/libffi.so.8').resolve(),Path(__file__)])
before={str(p):sha(p) for p in paths};save('identities-before.json',before)
cache=r/'obj/module_cache'
def cache_state():return {str(p.relative_to(cache)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in cache.rglob('*') if p.is_file()}
cache_before=cache_state();save('cache-before.json',cache_before)
base=dict(PATH='/usr/bin:/bin',HOME='/home/jkh',USER='jkh',LOGNAME='jkh',LANG='C.UTF-8')
(q/'environment.py').write_text("import os,json; print(json.dumps({n:os.environ.get(n) for n in ['CC','LDFLAGS','NANO_BUILD_CACHE']}))\n")
(q/'environment.mk').write_text('.PHONY: __nano_observe_original_test_environment\n__nano_observe_original_test_environment:\n\t@python3 '+str(q/'environment.py')+'\n')
exports=json.loads(subprocess.check_output(['make','--no-print-directory','-f','Makefile.gnu','-f',str(q/'environment.mk'),'CC=cc','__nano_observe_original_test_environment'],cwd=r,env=base,text=True))
assert exports=={'CC':'cc','LDFLAGS':'-lm -lcrypto -lffi  -rdynamic','NANO_BUILD_CACHE':str(cache)},exports;save('make-exports.json',exports)
env=dict(base,**exports,TMPDIR=str(q/'tmp'),NANO_SHADOW_TIMEOUT_SECONDS='60',NANO_SHADOW_PHASE_TRACE='1')
argv=[str(binary),'tests/selfhost_shadow_emitter.nano','-o',str(q/'output/emitter')]
save('invocation.json',{'argv':argv,'cwd':str(r),'environment':env,'command_seconds':300,'shadow_seconds':60,'original_release_shadow_seconds':10,'run_count':1,'per_shadow_trace':False,'phase_trace':True,'perf':False,'qualification':False,'cache_context':'Fresh diagnostic source and cold Cseed build; module cache before/after recorded','host':list(platform.uname()),'loadavg_before':os.getloadavg()})
start=time.monotonic();expired=False
with (q/'command.stdout').open('wb') as out,(q/'command.stderr').open('wb') as err:
 p=subprocess.Popen(argv,cwd=r,env=env,stdout=out,stderr=err,start_new_session=True)
 stat=Path(f'/proc/{p.pid}/status').read_text();identity={s.split(':',1)[0]:s.split(':',1)[1].strip() for s in stat.splitlines() if s.startswith(('Uid:','Gid:','CapEff:','CapPrm:','CapAmb:'))};assert all(int(x)==1000 for x in identity['Uid'].split());assert all(int(identity[k],16)==0 for k in ['CapEff','CapPrm','CapAmb']);save('product-identity.json',dict(identity,pid=p.pid))
 try:p.wait(timeout=300)
 except subprocess.TimeoutExpired:expired=True;os.killpg(p.pid,signal.SIGKILL);p.wait()
elapsed=time.monotonic()-start
after={str(p):sha(p) for p in paths};save('identities-after.json',after);cache_after=cache_state();save('cache-after.json',cache_after)
save('guard.json',{'source_tool_image_equal':before==after,'identity_count':len(before),'cache_files_before':len(cache_before),'cache_files_after':len(cache_after),'cache_equal':cache_before==cache_after});assert before==after
result={'terminal':True,'returncode':p.returncode,'command_timeout':expired,'whole_command_seconds':elapsed,'output_exists':(q/'output/emitter').exists(),'output_sha256':sha(q/'output/emitter') if (q/'output/emitter').exists() else None,'qualification':False,'original_release_gate_passed':False};save('result.json',result);print(json.dumps(result))
