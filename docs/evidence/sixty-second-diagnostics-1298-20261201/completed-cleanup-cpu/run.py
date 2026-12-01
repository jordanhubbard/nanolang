from pathlib import Path
import os,sys,subprocess,pwd,json,hashlib,traceback
sys.dont_write_bytecode=True
Q=Path(__file__).resolve().parent;root=Q.parent/'current-journal-cpu-hardware-faeddf-1298-20261201/source';setup=json.loads((Q/'setup.json').read_text());account=pwd.getpwnam('jkh');uid,gid=account.pw_uid,account.pw_gid
assert os.geteuid()==0 and uid!=0
import datetime,time
worker=json.loads((Q/'worker.json').read_text());assert worker['lease']['current'] and worker['fence']==171
assert datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+630
os.environ.update(PATH='/usr/bin:/bin',PERF_BUILDID_DIR=str(Q/'perf-buildids'),DEBUGINFOD_CACHE_PATH=str(Q/'debuginfod'),XDG_CACHE_HOME=str(Q/'cache'))
for n in ['perf-buildids','debuginfod','cache']:(Q/n).mkdir()
sys.path.insert(0,str(Q/'controller'));import ci_stage2_emitter_diagnostic as observer
from stage2_cpu_sampler import Sampler,calibrate
save=observer.save;sha=observer.digest
original_popen=subprocess.Popen
binary=root/'bin/nanoc_c'
assert sha(binary)==setup['image_sha256']
base_env=dict(os.environ,HOME=account.pw_dir,USER='jkh',LOGNAME='jkh',**json.loads((Q/'original-make-environment.json').read_text()))
for name in ['GH_TOKEN','GITHUB_TOKEN','NANO_SHADOW_TRACE','NANO_TRACE_BUILD']:base_env.pop(name,None)
assert base_env.get('NANO_SHADOW_TIMEOUT_SECONDS','10')=='10'
def launch(argv,*args,**kw):
 is_product=not isinstance(argv,(str,bytes)) and str(argv[0])==str(binary)
 if is_product:kw.update(user=uid,group=gid,extra_groups=os.getgrouplist('jkh',gid))
 p=original_popen(argv,*args,**kw)
 if is_product:
  uids=list(map(int,next(x for x in Path(f'/proc/{p.pid}/status').read_text().splitlines() if x.startswith('Uid:')).split()[1:]));assert uids==[uid]*4
  status=Path(f'/proc/{p.pid}/status').read_text().splitlines();capabilities={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in status if line.startswith(('CapEff:','CapPrm:','CapAmb:'))};assert all(int(value,16)==0 for value in capabilities.values())
  save(Q/'product-identity.json',{'pid':p.pid,'uids':uids,'capabilities':capabilities,'argv':list(map(str,argv))})
 return p
subprocess.Popen=launch
entries=subprocess.check_output(['git','-c','safe.directory=/home/jkh/Src/nanolang','ls-tree','-rz',setup['source']],cwd='/home/jkh/Src/nanolang').split(b'\0')
paths=set()
for entry in entries:
 if not entry:continue
 meta,name=entry.split(b'\t',1);name=os.fsdecode(name)
 if name.startswith('docs/'):continue
 p=root/name
 assert p.is_file(),name
 assert subprocess.check_output(['git','hash-object',str(p)],text=True).strip()==meta.split()[2].decode(),name
 paths.add(p)
paths.add(binary);paths.add(Path('/usr/lib/linux-nvidia-7.0-tools-7.0.0-1025/perf').resolve());paths.add(Path('/usr/bin/cc').resolve());paths.add(Path(__file__))
paths.update(p for p in (Q/'controller').iterdir() if p.is_file())
for folder in ['lib','bin']:
 paths.update(p for p in (root/folder).rglob('*') if p.is_file())
before={str(p):sha(p) for p in sorted(paths)};save(Q/'identities-before.json',before)
cache=root/'obj/module_cache'
def cache_state():return {str(p.relative_to(cache)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in cache.rglob('*') if p.is_file()}
cache_before=cache_state();save(Q/'cache-before.json',cache_before)
try:
 calibrate(Q/'calibration',event='armv8_pmuv3_1/cycles/u',perf='/usr/lib/linux-nvidia-7.0-tools-7.0.0-1025/perf')
 assert json.loads((Q/'calibration/control.json').read_text())['valid']
 observer.controls(Q/'controls')
 temporary=Q/'product-tmp';temporary.mkdir(mode=0o700);os.chown(temporary,uid,gid)
 out=Q/'diagnostic';out.mkdir();os.chown(out,uid,gid)
 env=dict(base_env,TMPDIR=str(temporary),NANO_SHADOW_PHASE_TRACE='1',NANO_SHADOW_TIMEOUT_SECONDS='60')
 save(Q/'product-environment.json',env)
 save(Q/'invocation.json',{'qualification':False,'source':setup['source'],'argv':[str(binary),'tests/selfhost_shadow_emitter.nano','-o',str(out/'emitter')],'command_seconds':300,'shadow_seconds':60,'original_release_shadow_seconds':10,'module_trace':False,'per_shadow_trace':False,'phase_trace':True,'make_exports':json.loads((Q/'original-make-environment.json').read_text()),'sampling_changes_timing':True,'product_uid':uid,'privileged_observer_controller':True})
 result=observer.observe([binary,'tests/selfhost_shadow_emitter.nano','-o',out/'emitter'],out/'command',cwd=root,env=env,deadline=300,cpu_sampler=Sampler(perf='/usr/lib/linux-nvidia-7.0-tools-7.0.0-1025/perf',event='armv8_pmuv3_1/cycles/u'))
 assert result['terminal'] and result['output_complete'] and result['sampler_stopped'] and not result['observer_errors']
 assert result['cpu_profile']['valid'] and result['cpu_profile']['actual_samples']>0
 save(Q/'result.json',result)
except BaseException:
 (Q/'exception.log').write_text(traceback.format_exc());raise
finally:
 after={str(p):sha(p) if p.exists() else None for p in sorted(paths)};save(Q/'identities-after.json',after)
 save(Q/'guard.json',{'equal':before==after,'count':len(before),'qualification':False});assert before==after
 cache_after=cache_state();save(Q/'cache-after.json',cache_after);save(Q/'cache-guard.json',{'before':len(cache_before),'after':len(cache_after),'equal':cache_before==cache_after})
 for parent,dirs,files in os.walk(Q,followlinks=False):
  for name in dirs+files:os.chown(Path(parent)/name,uid,gid,follow_symlinks=False)
 os.chown(Q,uid,gid)
