from pathlib import Path
import subprocess,json,os,hashlib,sys,time
sys.dont_write_bytecode=True
q=Path(__file__).resolve().parent;root=q/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');sys.path.insert(0,str(w/'scripts'));import ci_shadow_cleanup_phases as p
state={'qualification':False,'commands':[]};save=lambda:(q/'state.json').write_text(json.dumps(state,indent=2)+'\n')
head=json.loads((q/'source-base.json').read_text())['head'];expected={}
for row in subprocess.check_output(['git','ls-tree','-rz',head],cwd=w).split(b'\0'):
 if not row:continue
 meta,name=row.split(b'\t',1);name=os.fsdecode(name)
 if name.startswith('docs/'):continue
 expected[name]=meta.split()[2].decode()
def inputs():
 out={}
 for name,blob in expected.items():
  data=(root/name).read_bytes()
  if name=='src/eval/value_journal.inc':assert data==(q/'proposed.inc').read_bytes()
  else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==blob,name
  out[name]=hashlib.sha256(data).hexdigest()
 return out
before=inputs();p.lifecycle.save(q/'source-before.json',before)
def run(label,argv,limit):
 out=q/label;out.mkdir();state.update(phase=label);save();start=time.monotonic();p.lifecycle.captured(argv,out,'command',cwd=root,timeout=limit);state['commands'].append({'label':label,'argv':argv,'exit':0,'seconds':time.monotonic()-start,'bound_seconds':limit});save()
make=['make','-f','Makefile.gnu','-j2','CC=/usr/bin/cc']
try:
 run('build',make+['bin/nanoc_c'],120)
 targets=['test-eval-record-binding-ownership','test-env-shared-values','test-eval-cross-environment-lifetime','test-eval-result-lifetime','test-eval-value-journal','test-eval-hashmap-ownership','stage1','test-shadow-array-ownership','test-eval-public-temporary-arrays','test-eval-scalar-projection-ownership','test-eval-carrier-string-scopes','test-eval-effect-metadata-ownership','test-eval']
 run('original-interpreter-ownership',make+targets,600)
 exports=p.original_test_environment(root,q);out=q/'emitter';out.mkdir();state.update(phase='original-emitter');save()
 state['emitter']=p.observe(root,out,exports,census_required=False)
finally:
 after=inputs();assert before==after;p.lifecycle.save(q/'source-after.json',after);state.update(phase='terminal');save()
