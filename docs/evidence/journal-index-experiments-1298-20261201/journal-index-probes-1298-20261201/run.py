from pathlib import Path
import sys,os,subprocess,json,hashlib,time,datetime
sys.dont_write_bytecode=True
q=Path(__file__).parent;root=q/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');sys.path.insert(0,str(w/'scripts'));import ci_shadow_cleanup_phases as observer
base=json.loads((q/'source-base.json').read_text());worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and worker['fence']==163
assert datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+630
for name in ['CFLAGS','LDFLAGS','MAKEFLAGS','MAKEFILES','NANO_SHADOW_TIMEOUT_SECONDS','NANO_SHADOW_TRACE','NANO_SHADOW_ROOT_ONLY','LD_PRELOAD','ASAN_OPTIONS','LSAN_OPTIONS']:assert not os.environ.get(name),name
expected={}
for row in subprocess.check_output(['git','ls-tree','-rz',base['head']],cwd=w).split(b'\0'):
 if not row:continue
 meta,name=row.split(b'\t',1);name=os.fsdecode(name)
 if not name.startswith('docs/'):expected[name]=meta.split()[2].decode()
def inputs():
 out={}
 for name,oid in expected.items():
  path=root/name;data=path.read_bytes();digest=hashlib.sha256(data).hexdigest()
  if name in base['changed']:assert digest==base['changed'][name],name
  else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid,name
  out[name]=digest
 return out
before=inputs();(q/'source-before.json').write_text(json.dumps(before,indent=2)+'\n');state={'qualification':False,'commands':[]};save=lambda:(q/'state.json').write_text(json.dumps(state,indent=2)+'\n')
def run(label,argv,limit,env=None):
 out=q/label;out.mkdir();state.update(phase=label);save();start=time.monotonic();observer.lifecycle.captured(argv,out,'command',cwd=root,timeout=limit,env=env);state['commands'].append({'label':label,'argv':argv,'exit':0,'seconds':time.monotonic()-start,'limit':limit});save();return out
make=['make','-f','Makefile.gnu','-j2','CC=/usr/bin/cc']
try:
 run('cold-build',make+['bin/nanoc_c'],120)
 run('control-build',make+['-f',str(q/'control.mk'),'observer-probe-control'],120)
 c=run('control',[str(q/'control')],30);rows=[json.loads(s) for s in (c/'command.stderr').read_text().splitlines() if s.startswith('{"event":"journal-index-probes"')];assert len(rows)==3
 status=next(r for r in rows if r['kind']=='status');assert status['entries']==262144 and status['current_table_match'] and status['alternative_valid']
 for r in rows:
  if r['kind']!='status':assert r['unique']==1 and r['displacement']==r['maximum']==0 and sum(r['histogram_0_to_63_then_64plus'])==1
 exports=observer.original_test_environment(root,q)
 for label,fixture in [('array','tests/test_nested_array_shadows.nano'),('record','tests/user_guide/ug_canonical_struct.nano')]:
  c=run(label,[str(root/'bin/nanoc_c'),fixture,'-o',str(q/(label+'-product'))],30,dict(os.environ,**exports,NANO_SHADOW_PHASE_TRACE='1'))
  assert 'journal-index-probes' not in (c/'command.stderr').read_text()
 out=q/'emitter';out.mkdir();state.update(phase='emitter');save();state['emitter']=observer.observe(root,out,exports,census_required=False)
 rows=[json.loads(s) for s in (out/'compiler.stderr').read_text().splitlines() if s.startswith('{"event":"journal-index-probes"')];assert len(rows)==3
 status=next(r for r in rows if r['kind']=='status');assert status['current_table_match'] and status['alternative_valid'] and status['entries']==262144
 measured=[r for r in rows if r['kind']!='status'];assert len({r['unique'] for r in measured})==1
 for row in measured:
  assert sum(row['histogram_0_to_63_then_64plus'])==row['unique'];row['uniform_resident_successful_probes_mean']=1+row['displacement']/row['unique']
 (q/'measurement.json').write_text(json.dumps({'qualification':False,'status':status,'metrics':measured,'scope':'Resident-key uniform displacement, not runtime-weighted probes or speedup.'},indent=2)+'\n')
finally:
 after=inputs();assert before==after;(q/'source-after.json').write_text(json.dumps(after,indent=2)+'\n');state.update(phase='terminal');save()
