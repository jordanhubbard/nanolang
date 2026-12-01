from pathlib import Path
import sys,os,json,hashlib,subprocess,time,datetime
sys.dont_write_bytecode=True
q=Path(__file__).parent;label=sys.argv[1];assert label in ['normal','san'];lane=q/label;root=lane/'source';sys.path.insert(0,str(root/'scripts'));import ci_shadow_cleanup_phases as helper
worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and worker['fence']==163;assert datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+750
for name in ['CFLAGS','LDFLAGS','MAKEFLAGS','MAKEFILES','NANO_SHADOW_TIMEOUT_SECONDS','NANO_SHADOW_TRACE','NANO_SHADOW_ROOT_ONLY','NANO_SHADOW_PHASE_TRACE','LD_PRELOAD','ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS']:assert not os.environ.get(name),name
base=json.loads((q/'source-base.json').read_text());w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');expected={}
for row in subprocess.check_output(['git','ls-tree','-rz',base['head']],cwd=w).split(b'\0'):
 if not row:continue
 meta,name=row.split(b'\t',1);name=os.fsdecode(name)
 if not name.startswith('docs/'):expected[name]=meta.split()[2].decode()
def inputs():
 out={}
 for name,oid in expected.items():
  path=root/name;data=path.read_bytes()
  if name=='src/eval/value_journal.inc':assert data==(q/'proposed.inc').read_bytes()
  elif name=='scripts/ci_shadow_cleanup_phases.py':assert data==(q/'proposed-observer.py').read_bytes()
  else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid,name
  out[name]=hashlib.sha256(data).hexdigest()
 return out
before=inputs();(lane/'source-before.json').write_text(json.dumps(before,indent=2)+'\n');state={'qualification':False,'commands':[]};save=lambda:(lane/'state.json').write_text(json.dumps(state,indent=2)+'\n');env=dict(os.environ)
make=['make','-f','Makefile.gnu','-j2','CC=/usr/bin/cc']
if label=='san':
 env['ASAN_OPTIONS']='detect_leaks=1';make+=['CFLAGS=-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer','LDFLAGS=-fsanitize=address,undefined -lm -lcrypto']
def run(name,argv,limit=600,custom_env=None):
 out=lane/name;out.mkdir();state.update(phase=name);save();start=time.monotonic();helper.lifecycle.captured(argv,out,'command',cwd=root,env=custom_env or env,timeout=limit);state['commands'].append({'label':name,'argv':argv,'exit':0,'seconds':time.monotonic()-start,'limit':limit});save();return out
try:
 if label=='normal':run('cold-build',make+['bin/nanoc_c'],120)
 run('original-parser',make+['test-parser'])
 run('original-spread',make+['test-parser-spread-ownership'])
 targets=['test-eval-record-binding-ownership','test-env-shared-values','test-eval-cross-environment-lifetime','test-eval-result-lifetime','test-eval-value-journal','test-eval-hashmap-ownership','stage1','test-shadow-array-ownership','test-eval-public-temporary-arrays','test-eval-scalar-projection-ownership','test-eval-carrier-string-scopes','test-eval-effect-metadata-ownership','test-eval']
 run('original-interpreter-ownership',make+targets)
 run('storage',make+['test-journal-resource-storage'])
 if label=='normal':
  exports=helper.original_test_environment(root,lane);emitter_env=dict(env,**exports)
  for name in ['GH_TOKEN','GITHUB_TOKEN','NANO_TRACE_BUILD','NANO_SHADOW_PHASE_TRACE','NANO_SHADOW_TRACE']:emitter_env.pop(name,None)
  output=lane/'emitter-program';run('original-untraced-emitter-setup',[str(root/'bin/nanoc_c'),'tests/selfhost_shadow_emitter.nano','-o',str(output)],300,emitter_env)
  image=output.read_bytes();assert image[:6]==b'\x7fELF\x02\x01' and int.from_bytes(image[18:20],'little')==183
  state['original_untraced_Cseed_setup_passed']=True;state['emitter_program_sha256']=hashlib.sha256(image).hexdigest();save()
except BaseException as error:
 state['failed_phase']=state.get('phase');state['error_type']=type(error).__name__;save();raise
finally:
 after=inputs();assert before==after;(lane/'source-after.json').write_text(json.dumps(after,indent=2)+'\n');state.update(phase='terminal');save()
