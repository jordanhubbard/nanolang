from pathlib import Path
import sys,os,json,hashlib,subprocess,signal,time,datetime,shutil
q=Path(__file__).resolve().parent;lane=q/'normal';root=lane/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');stage=sys.argv[1];assert stage in ['tools','bootstrap','native','line'];assert os.geteuid()==1000
save=lambda p,v:p.write_text(json.dumps(v,indent=2)+'\n');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();base=json.loads((q/'source-base.json').read_text());path=lane/'qualification-state.json';state=json.loads(path.read_text()) if path.exists() else {'qualification':False,'whole_release':False,'commands':[]}
assert shutil.disk_usage(q).free>2*1024**3,'I require2GiB for private component qualification; this is not hosted storage/platform acceptance.'
expected={}
for ent in subprocess.check_output(['git','ls-tree','-rz',base['head']],cwd=w).split(b'\0'):
 if not ent:continue
 meta,n=ent.split(b'\t',1);name=os.fsdecode(n)
 if not name.startswith('docs/'):expected[name]=meta.split()[2].decode()
def inputs():
 out={}
 for name,oid in expected.items():
  data=(root/name).read_bytes()
  if name in base['changed']:assert hashlib.sha256(data).hexdigest()==base['changed'][name],name
  else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid,name
  out[name]=hashlib.sha256(data).hexdigest()
 return out
before=inputs();save(lane/(stage+'-qualification-source-before.json'),before)
env=dict(PATH='/usr/bin:/bin',HOME='/home/jkh',USER='jkh',LOGNAME='jkh',LANG='C.UTF-8',TMPDIR=str(lane/'tmp'));assert (lane/'tmp').is_dir();make=['make','-f','Makefile.gnu','-j1','CC=/usr/bin/cc']
sys.path.insert(0,str(root/'scripts'));from ci_original_qualification_policy import require_original_timeout_defaults
require_original_timeout_defaults(env);env.update(json.loads((lane/'original-test-environment.json').read_text())['exports']);require_original_timeout_defaults(env)
def lease():
 worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and worker['fence']==174
 assert datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+45,'I stop before an expired worker lease.'
def run(name,argv,limit,extra=None):
 assert not any(r['label']==name for r in state['commands']),('I retain an observed result without retrying for green',name)
 lease();assert shutil.disk_usage(q).free>1024**3
 out=lane/name;out.mkdir();state['phase']=name;save(path,state);start=time.monotonic();expired=False;lease_lost=False;image=sha(root/'bin/nanoc_c');assert image==json.loads((q/'normal/cseed-image.json').read_text())['sha256']
 with (out/'stdout').open('wb') as stdout,(out/'stderr').open('wb') as stderr:
  process=subprocess.Popen(list(map(str,argv)),cwd=root,env={**env,**(extra or {})},stdout=stdout,stderr=stderr,start_new_session=True)
  save(out/'process.json',{'pid':process.pid,'argv':list(map(str,argv)),'cseed_sha256':image,'started_epoch':time.time(),'qualification':False})
  try:
   while process.poll() is None:
    lease()
    if time.monotonic()-start>=limit:expired=True;os.killpg(process.pid,signal.SIGKILL);break
    try:process.wait(timeout=min(10,max(.05,limit-(time.monotonic()-start))))
    except subprocess.TimeoutExpired:pass
  except BaseException:
   lease_lost=True
   if process.poll() is None:os.killpg(process.pid,signal.SIGKILL)
   raise
  finally:
   process.wait();result={'label':name,'argv':list(map(str,argv)),'limit':limit,'exit_code':process.returncode,'timeout':expired,'lease_interrupted':lease_lost,'seconds':time.monotonic()-start,'cseed_before':image,'cseed_after':sha(root/'bin/nanoc_c'),'qualification':False};save(out/'result.json',result);state['commands'].append(result);save(path,state);print(name,process.returncode,flush=True)
 if process.returncode or expired:raise RuntimeError('Observed failure: '+name)
 assert result['cseed_before']==result['cseed_after']
try:
 if stage=='tools':run('original-tools',make+['nano_virt','nano_vm','nvm2c','nanoisa_dump','nvm2c-runtime'],600)
 elif stage=='bootstrap':
  run('original-bootstrap',make+['bootstrap3'],8000)
  receipt=json.loads((root/'bin/nanoc_bootstrap.json').read_text());assert receipt['phase']=='stage2' and receipt['raw_stage1_stage2_equal'] and len(receipt['steps'])==17 and all(s['exit_code']==0 for s in receipt['steps']);assert receipt['stage_timeout_seconds']==1800 and receipt['shadow_timeout_seconds']==30;assert (root/'bin/nanoc_stage1.nvm').read_bytes()==(root/'bin/nanoc_stage2.nvm').read_bytes();save(lane/'bootstrap-receipt.json',receipt)
 elif stage=='native':
  run('original-native-suites',make+['test-native-shadows','test-native-shadow-emitter'],1800)
  import re
  text=(lane/'original-native-suites/stderr').read_text()+(lane/'original-native-suites/stdout').read_text();assert len(re.findall(r'^Ran 36 tests? in ',text,re.M))==1 and len(re.findall(r'^Ran 12 tests? in ',text,re.M))==1
 else:run('original-compiler-line',make+['test-compiler-line-splitting'],600,{'NANOLANG_TRANSLATOR_SOURCE_COMPILER':str(root/'bin/nanoc_stage2')})
except BaseException as error:
 state['failed_phase']=state.get('phase');state['error_type']=type(error).__name__;save(path,state);raise
finally:
 after=inputs();save(lane/(stage+'-qualification-source-after.json'),after);assert before==after;state['phase']='terminal';save(path,state)
