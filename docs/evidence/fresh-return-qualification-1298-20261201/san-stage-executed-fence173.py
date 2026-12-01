from pathlib import Path
import sys,os,json,hashlib,subprocess,signal,time,datetime,shutil
q=Path(__file__).resolve().parent;lane=q/'san';root=lane/'source';profile=q/'controls/san';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');stage=sys.argv[1];assert stage in ['controls','cohort'];assert os.geteuid()==1000
save=lambda p,v:p.write_text(json.dumps(v,indent=2)+'\n');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();base=json.loads((q/'source-base.json').read_text());settings=json.loads((lane/'profile.json').read_text());statepath=lane/'state.json';state=json.loads(statepath.read_text()) if statepath.exists() else {'qualification':False,'whole_release':False,'commands':[]};assert shutil.disk_usage(q).free>2*1024**3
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
 for p in [Path(__file__),q/'control.mk',q/'nested-escape-control.mk',profile/'control.c',profile/'original-eval.c']:
  out[str(p)]=sha(p)
 return out
before=inputs();save(lane/(stage+'-source-before.json'),before)
env=dict(PATH='/usr/bin:/bin',HOME='/home/jkh',USER='jkh',LOGNAME='jkh',LANG='C.UTF-8',TMPDIR=str(lane/'tmp'),ASAN_OPTIONS=settings['ASAN_OPTIONS']);assert (lane/'tmp').is_dir();make=['make','-f','Makefile.gnu','-j2','CC=/usr/bin/gcc','CFLAGS='+settings['CFLAGS'],'LDFLAGS='+settings['LDFLAGS']]
def lease():
 worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and worker['fence']==173
 assert datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+45

def run(name,argv,limit):
 assert not any(c['label']==name for c in state['commands']),('I preserve an observed failure',name);lease();assert shutil.disk_usage(q).free>1024**3
 d=lane/name;d.mkdir();state['phase']=name;save(statepath,state);start=time.monotonic();timed=False;lease_lost=False
 with (d/'stdout').open('wb') as stdout,(d/'stderr').open('wb') as stderr:
  child=subprocess.Popen(list(map(str,argv)),cwd=root,env=env,stdout=stdout,stderr=stderr,start_new_session=True);save(d/'process.json',{'pid':child.pid,'argv':list(map(str,argv)),'ASAN_OPTIONS':env['ASAN_OPTIONS'],'qualification':False})
  try:
   while child.poll() is None:
    lease()
    if time.monotonic()-start>=limit:timed=True;os.killpg(child.pid,signal.SIGKILL);break
    try:child.wait(timeout=min(10,max(.05,limit-(time.monotonic()-start))))
    except subprocess.TimeoutExpired:pass
  except BaseException:
   lease_lost=True
   if child.poll() is None:os.killpg(child.pid,signal.SIGKILL)
   raise
  finally:
   child.wait();r={'label':name,'argv':list(map(str,argv)),'limit':limit,'exit_code':child.returncode,'timeout':timed,'lease_interrupted':lease_lost,'seconds':time.monotonic()-start,'qualification':False};save(d/'result.json',r);state['commands'].append(r);save(statepath,state);print(name,child.returncode,flush=True)
 if child.returncode or timed:raise RuntimeError('Observed failure: '+name)
 return d
try:
 if stage=='controls':
  run('strictSAN-nested-build',make+['-f',str(q/'nested-escape-control.mk'),'FRESH_Q='+str(profile),'__fresh_nested_controls'],600)
  run('strictSAN-nested-baseline',[profile/'control-baseline'],60)
  run('strictSAN-nested-candidate',[profile/'control-candidate'],60)
 else:
  run('original-parser',make+['test-parser'],600)
  run('original-spread',make+['test-parser-spread-ownership'],600)
  targets=['test-eval-record-binding-ownership','test-env-shared-values','test-eval-cross-environment-lifetime','test-eval-result-lifetime','test-eval-value-journal','test-eval-hashmap-ownership','stage1','test-shadow-array-ownership','test-eval-public-temporary-arrays','test-eval-scalar-projection-ownership','test-eval-carrier-string-scopes','test-eval-effect-metadata-ownership','test-eval']
  run('original-interpreter-ownership',make+targets,600)
  run('original-storage',make+['test-journal-resource-storage'],600)
except BaseException as error:
 state['failed_phase']=state.get('phase');state['error_type']=type(error).__name__;save(statepath,state);raise
finally:
 after=inputs();save(lane/(stage+'-source-after.json'),after);assert before==after;state['phase']='terminal';save(statepath,state)
