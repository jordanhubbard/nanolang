from pathlib import Path
import sys,os,json,hashlib,subprocess,signal,time,datetime,shutil
q=Path(__file__).resolve().parent;lane=q/'normal';root=lane/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');stage=sys.argv[1];assert stage in ['build-controls','cohort','emitter'];assert os.geteuid()==1000
save=lambda p,v:p.write_text(json.dumps(v,indent=2)+'\n');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();base=json.loads((q/'source-base.json').read_text());state=json.loads((lane/'state.json').read_text()) if (lane/'state.json').exists() else {'qualification':False,'commands':[]}
assert shutil.disk_usage(q).free>512*1024*1024
expected={}
for ent in subprocess.check_output(['git','ls-tree','-rz',base['head']],cwd=w).split(b'\0'):
 if not ent:continue
 meta,n=ent.split(b'\t',1);name=os.fsdecode(n)
 if not name.startswith('docs/'):expected[name]=meta.split()[2].decode()
def inputs():
 out={}
 for name,oid in expected.items():
  p=root/name;data=p.read_bytes()
  if name in base['changed']:assert hashlib.sha256(data).hexdigest()==base['changed'][name],name
  else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid,name
  out[name]=hashlib.sha256(data).hexdigest()
 return out
before=inputs();save(lane/(stage+'-source-before.json'),before)
env=dict(PATH='/usr/bin:/bin',HOME='/home/jkh',USER='jkh',LOGNAME='jkh',LANG='C.UTF-8',TMPDIR=str(lane/'tmp'));assert (lane/'tmp').is_dir();make=['make','--no-print-directory','-f','Makefile.gnu','-j2','CC=/usr/bin/cc']
def run(name,argv,limit):
 assert not any(r['label']==name for r in state['commands']),('I do not repeat an observed command',name)
 worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and worker['fence']==172
 assert datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+limit+30
 assert shutil.disk_usage(q).free>256*1024*1024
 out=lane/name;out.mkdir();state['phase']=name;save(lane/'state.json',state);start=time.monotonic();expired=False
 with (out/'stdout').open('wb') as stdout,(out/'stderr').open('wb') as stderr:
  process=subprocess.Popen(list(map(str,argv)),cwd=root,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
  try:process.wait(timeout=limit)
  except subprocess.TimeoutExpired:expired=True;os.killpg(process.pid,signal.SIGKILL);process.wait()
 result={'label':name,'argv':list(map(str,argv)),'limit':limit,'exit_code':process.returncode,'timeout':expired,'seconds':time.monotonic()-start};save(out/'result.json',result);state['commands'].append(result);save(lane/'state.json',state);print(name,process.returncode,flush=True)
 if process.returncode or expired:raise RuntimeError('Observed failure: '+name)
 return out
try:
 if stage=='build-controls':
  run('cold-build',make+['bin/nanoc_c'],120)
  save(lane/'cseed-image.json',{'sha256':sha(root/'bin/nanoc_c'),'bytes':(root/'bin/nanoc_c').stat().st_size,'gc_source_sha256':sha(root/'src/runtime/gc.c'),'qualification':False})
  run('lookup-control-build',make+['-f',str(q/'control.mk'),'__gc_lookup_controls'],60)
  for label in ['baseline','candidate']:
   run('lookup-control-'+label,[q/('control-'+label)],30)
   run('lookup-trace-'+label,[q/('control-'+label),'trace'],30)
  assert (lane/'lookup-trace-baseline/stdout').read_bytes()==(lane/'lookup-trace-candidate/stdout').read_bytes()
  save(lane/'lookup-differential.json',{'exact_gc_malloc_free_stats_finalizer_trace_equal':True,'baseline_sha256':sha(lane/'lookup-trace-baseline/stdout'),'candidate_sha256':sha(lane/'lookup-trace-candidate/stdout'),'bytes':(lane/'lookup-trace-candidate/stdout').stat().st_size,'scope':'Traces GC-owned header/registry allocations and frees, model stats, and finalizer order; unrelated libc allocations are outside the hook'})
  run('original-gc',make+['test-gc-struct','test-gc-registry-working-set'],600)
 elif stage=='cohort':
  run('original-parser',make+['test-parser'],600)
  run('original-spread',make+['test-parser-spread-ownership'],600)
  targets=['test-eval-record-binding-ownership','test-env-shared-values','test-eval-cross-environment-lifetime','test-eval-result-lifetime','test-eval-value-journal','test-eval-hashmap-ownership','stage1','test-shadow-array-ownership','test-eval-public-temporary-arrays','test-eval-scalar-projection-ownership','test-eval-carrier-string-scopes','test-eval-effect-metadata-ownership','test-eval']
  run('original-interpreter-ownership',make+targets,600)
  run('original-storage',make+['test-journal-resource-storage'],600)
 else:
  sys.path.insert(0,str(root/'scripts'));import ci_shadow_cleanup_phases as helper
  exports=helper.original_test_environment(root,lane);env.update(exports)
  assert not any(k in env for k in ['NANO_SHADOW_TIMEOUT_SECONDS','NANO_SHADOW_TRACE','NANO_SHADOW_PHASE_TRACE','NANO_SHADOW_ROOT_ONLY'])
  save(lane/'emitter-invocation.json',{'shadow_seconds':10,'command_seconds':300,'full_original_selection':True,'trace':False,'qualification':False,'make_exports':exports})
  run('original-untraced-emitter-setup',[root/'bin/nanoc_c','tests/selfhost_shadow_emitter.nano','-o',lane/'emitter-program'],300)
  state['original_untraced_Cseed_setup_passed']=True;save(lane/'state.json',state)
except BaseException as error:
 state['failed_phase']=state.get('phase');state['error_type']=type(error).__name__;save(lane/'state.json',state);raise
finally:
 after=inputs();save(lane/(stage+'-source-after.json'),after);assert before==after
 state['phase']='terminal';save(lane/'state.json',state)
