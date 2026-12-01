from pathlib import Path
import sys,os,json,hashlib,subprocess,time,datetime,struct
sys.dont_write_bytecode=True
q=Path(__file__).parent;root=q/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');sys.path.insert(0,str(root/'scripts'));import ci_shadow_cleanup_phases as helper
worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and worker['fence']==164
assert datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+630
for name in ['CFLAGS','LDFLAGS','MAKEFLAGS','MAKEFILES','NANO_SHADOW_TIMEOUT_SECONDS','NANO_SHADOW_ROOT_ONLY','NANO_SHADOW_TRACE','NANO_SHADOW_PHASE_TRACE','LD_PRELOAD','ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS']:assert not os.environ.get(name),name
assert os.geteuid()!=0;os.environ['CC']='/usr/bin/cc'
base=json.loads((q/'source-base.json').read_text());expected={}
for row in subprocess.check_output(['git','ls-tree','-rz',base['head']],cwd=w).split(b'\0'):
 if not row:continue
 meta,name=row.split(b'\t',1);name=os.fsdecode(name)
 if not name.startswith('docs/'):expected[name]=meta.split()[2].decode()
def inputs():
 out={}
 for name,oid in expected.items():
  data=(root/name).read_bytes();digest=hashlib.sha256(data).hexdigest()
  if name in base['changed']:assert digest==base['changed'][name],name
  else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid,name
  out[name]=digest
 return out
before=inputs();(q/'source-before.json').write_text(json.dumps(before,indent=2)+'\n');state={'qualification':False,'commands':[]};save=lambda:(q/'state.json').write_text(json.dumps(state,indent=2)+'\n')
def run(label,argv,limit,env=None):
 out=q/label;out.mkdir();state.update(phase=label);save();start=time.monotonic();helper.lifecycle.captured(argv,out,'command',cwd=root,timeout=limit,env=env);state['commands'].append({'label':label,'argv':argv,'exit':0,'seconds':time.monotonic()-start,'limit':limit});save();return out
try:
 run('cold-build',['make','-f','Makefile.gnu','-j2','CC=/usr/bin/cc','bin/nanoc_c'],120)
 data=(root/'bin/nanoc_c').read_bytes();assert data[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',data,18)[0]==183
 (q/'image.json').write_text(json.dumps({'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'ELF64_ARM64':True,'product_uid':os.geteuid(),'observer':True},indent=2)+'\n')
 exports=helper.original_test_environment(root,q)
 for label,fixture in [('array','tests/test_nested_array_shadows.nano'),('record','tests/user_guide/ug_canonical_struct.nano')]:
  out=run(label,[str(root/'bin/nanoc_c'),fixture,'-o',str(q/(label+'-product'))],30,dict(os.environ,**exports,NANO_SHADOW_PHASE_TRACE='1'))
  rows=[json.loads(s) for s in (out/'command.stderr').read_text().splitlines() if s.startswith('{"event":"cseed-shadow-phase"')]
  child=[r for r in rows if r['phase']!='supervisor-status'];names=[r['phase'] for r in child]
  required=['dispatch-start','report-start','report-returned','cleanup-start','cleanup-index-done','cleanup-arrays-done','cleanup-bindings-done','cleanup-end','dispatch-returned','completion-written'];positions=[names.index(n) for n in required];assert positions==sorted(positions) and len(set(positions))==len(required)
  assert all(r['clock_ok'] for r in rows) and len({r['pid'] for r in child})==1
  terminal=rows[-1];assert terminal['phase']=='supervisor-status' and terminal['completed'] and terminal['deadline_seconds']==10 and terminal['exit_code']==0
  assert not any('census' in r['phase'] for r in child)
  (out/'verified.json').write_text(json.dumps({'fixture':fixture,'original_command_passed':True,'ordered_cleanup_before_completion':True,'rows':rows},indent=2)+'\n')
 out=q/'emitter';out.mkdir();state.update(phase='emitter');save();state['emitter']=helper.observe(root,out,exports,census_required=False);save()
except BaseException as e:
 state['failed_phase']=state.get('phase');state['exception']=type(e).__name__;save();raise
finally:
 after=inputs();assert before==after;(q/'source-after.json').write_text(json.dumps(after,indent=2)+'\n');state.update(phase='terminal');save()
