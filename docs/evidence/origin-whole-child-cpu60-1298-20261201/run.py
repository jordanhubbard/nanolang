"""I sample one current compiler invocation; I claim no release qualification."""
from pathlib import Path
import datetime,hashlib,json,os,pwd,subprocess,sys,threading,time,traceback
sys.dont_write_bytecode=True
q=Path(__file__).resolve().parent
w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201')
f=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-call-record-origin-1298-20261201/fresh-normal')
source='1a1a03fd7c414ed6cc14e01560a94170d8b3bec5'
worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and worker['fence']==184
expiry=datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()
def lease(seconds):assert time.time()+seconds<expiry,'I require enough unexpired reservation for this bounded diagnostic.'
lease(600);assert os.geteuid()==0
sys.path.insert(0,str(q/'controller'))
import ci_stage2_emitter_diagnostic as observer
from stage2_cpu_sampler import Sampler,calibrate
sha=observer.digest;save=observer.save
account=pwd.getpwnam('jkh');uid,gid=account.pw_uid,account.pw_gid;assert uid!=0
perf='/usr/lib/linux-nvidia-7.0-tools-7.0.0-1025/perf'
binary=f/'bin/nanoc_c';header=binary.read_bytes()[:20];assert header[:4]==b'\x7fELF' and int.from_bytes(header[18:20],'little')==183
paths=set();canonical={};provider={}
for entry in subprocess.check_output(['git','ls-tree','-rz',source],cwd=w).split(b'\0'):
 if not entry:continue
 meta,name=entry.split(b'\t',1);name=os.fsdecode(name)
 if name.startswith('docs/'):continue
 path=w/name
 if not path.is_file():continue
 raw=path.read_bytes();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==meta.split()[2].decode(),name
 paths.add(path);canonical[name]=hashlib.sha256(raw).hexdigest()
 if name.startswith(('src/','include/')):
  other=f/name
  assert other.is_file() and sha(other)==canonical[name],name
  paths.add(other);provider[name]=canonical[name]
assert len(canonical)>4700 and len(provider)>300
for folder in ('bin','lib','include'):
 paths.update(p for p in (f/folder).rglob('*') if p.is_file())
paths.update([Path(perf),Path('/usr/bin/cc').resolve(),q/'run.py',q/'make-environment.json'])
paths.update(p for p in (q/'controller').iterdir() if p.is_file())
before={str(p):sha(p) for p in sorted(paths)};save(q/'inputs-before.json',before);save(q/'canonical.json',canonical);save(q/'provider-source.json',provider)
env=json.loads((q/'make-environment.json').read_text());assert env['NANO_SHADOW_TIMEOUT_SECONDS']=='60';assert not any(k in env for k in ('GH_TOKEN','GITHUB_TOKEN','NANO_SHADOW_TRACE'))
for name in ('cache','tmp','perf-buildids','debuginfod','observer-cache'):
 p=q/name;p.mkdir(exist_ok=False);os.chown(p,uid,gid)
assert not list((q/'cache').iterdir())
env.update(TMPDIR=str(q/'tmp'))
os.environ.clear();os.environ.update(PATH='/usr/bin:/bin',HOME=account.pw_dir,LC_ALL='C',PERF_BUILDID_DIR=str(q/'perf-buildids'),DEBUGINFOD_CACHE_PATH=str(q/'debuginfod'),XDG_CACHE_HOME=str(q/'observer-cache'))
original_popen=subprocess.Popen;products=[];stop=threading.Event();identities={};monitor_errors=[]
def launch(argv,*args,**kw):
 product=not isinstance(argv,(str,bytes)) and str(argv[0])==str(binary)
 if product:kw.update(user=uid,group=gid,extra_groups=os.getgrouplist('jkh',gid))
 process=original_popen(argv,*args,**kw)
 if product:products.append(process.pid)
 return process
subprocess.Popen=launch
def monitor():
 while not stop.is_set():
  pending=list(products);seen=set()
  while pending:
   pid=pending.pop()
   if pid in seen:continue
   seen.add(pid)
   try:
    base=Path('/proc')/str(pid);status=(base/'status').read_text();uids=list(map(int,next(x for x in status.splitlines() if x.startswith('Uid:')).split()[1:]));exe=os.readlink(base/'exe')
    identities[pid]={'pid':pid,'uids':uids,'exe':exe};assert uids==[uid]*4
    pending.extend(map(int,(base/'task'/str(pid)/'children').read_text().split()))
   except (FileNotFoundError,ProcessLookupError):pass
   except BaseException as error:monitor_errors.append(repr(error));stop.set();return
  stop.wait(.05)
thread=threading.Thread(target=monitor,daemon=True)
try:
 calibrate(q/'calibration',event='armv8_pmuv3_1/cycles/u',perf=perf)
 observer.controls(q/'controls');lease(450)
 command=[binary,w/'tests/selfhost_shadow_emitter.nano','-o',q/'emitter']
 save(q/'invocation.json',{'source':source,'argv':list(map(str,command)),'product_environment':env,'canonical_inputs':len(canonical),'provider_source_inputs':len(provider),'image_sha256':sha(binary),'outer_seconds':300,'diagnostic_shadow_seconds':60,'qualification':False,'original10_passed':False,'new_empty_private_cache':True,'sampling_changes_timing':True,'cpu_affinity_pinned':False,'pmu_coverage':'Selected ARM PMU may omit other core types; no cross-host inference.'})
 thread.start()
 result=observer.observe(command,q/'command',cwd=w,env=env,deadline=300,cpu_sampler=Sampler(perf=perf,event='armv8_pmuv3_1/cycles/u'))
 assert result['terminal'] and result['output_complete'] and result['sampler_stopped'] and not result['observer_errors']
 assert result['cpu_profile']['valid'];save(q/'result.json',result)
except BaseException:
 (q/'exception.log').write_text(traceback.format_exc());raise
finally:
 stop.set()
 if thread.is_alive():thread.join(timeout=3)
 save(q/'product-identities.json',{'processes':list(identities.values()),'errors':monitor_errors})
 after={str(p):sha(p) if p.exists() else None for p in sorted(paths)};save(q/'inputs-after.json',after);save(q/'guard.json',{'equal':before==after,'count':len(before),'qualification':False});assert before==after
 for parent,dirs,files in os.walk(q,followlinks=False):
  for name in dirs+files:os.chown(Path(parent)/name,uid,gid,follow_symlinks=False)
 assert not monitor_errors
