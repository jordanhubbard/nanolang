from pathlib import Path
import os,sys,json,time,shutil
sys.dont_write_bytecode=True
q=Path(__file__).resolve().parent;root=q/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');sys.path.insert(0,str(w/'scripts'));import ci_shadow_cleanup_phases as p
assert p.hashes(root,p.CHANGED)==p.EXPECTED_DERIVATIVE
shutil.copyfile(w/'scripts/ci_shadow_cleanup_phases.py',q/'reviewed-observer-source.py')
state={'qualification':False,'commands':[]};save=lambda:(q/'state.json').write_text(json.dumps(state,indent=2)+'\n')
def run(label,argv,limit=120,env=None):
 out=q/label;out.mkdir();state.update(phase=label);save();start=time.monotonic();p.lifecycle.captured(argv,out,'command',cwd=root,timeout=limit,env=env);state['commands'].append({'label':label,'argv':argv,'exit':0,'seconds':time.monotonic()-start,'limit':limit});save();return out

state=json.loads((q/'initial-parser-refusal/state.json').read_text()); assert state['commands'][-1]['label']=='control' and state['commands'][-1]['exit']==0
out=q/'control'
events=[json.loads(s) for s in (out/'command.stderr').read_text().splitlines()]; rows=[r for r in events if r.get('event')=='cseed-journal-census']; assert [r['phase'] for r in events if r.get('event')=='cseed-shadow-phase']==['journal-prefix-census-start','journal-prefix-census-done']; bykind={r['kind']:r for r in rows};assert set(bykind)=={'record','tuple','hashmap','other','complete'}
a=bykind['record'];assert (a['entries'],a['owned'],a['vectors'],a['resources'],a['capacity'],a['children'])==(2,1,1,2,8,3)
assert a['counts_0_to_15_then_16plus'][0]==a['counts_0_to_15_then_16plus'][2]==1
assert a['capacity_bounds_0_1_2_4_8_16_32_64_128_else'][0]==a['capacity_bounds_0_1_2_4_8_16_32_64_128_else'][4]==1
assert bykind['tuple']['counts_0_to_15_then_16plus'][16]==1 and bykind['tuple']['capacity']==32
summary=bykind['complete'];assert summary['entries']==262144 and summary['shared_handles_excluded']==1 and summary['rows']==4 and summary['bytes_ok']
assert summary['resource_bytes']==48*summary['sizeof_resource'] and summary['used_child_bytes']==7*summary['sizeof_child']
assert summary['value_capacity_bytes']==262144*summary['sizeof_value'] and summary['slot_bytes']==128 and summary['array_reference_bytes']==64
p.lifecycle.save(q/'control-verified.json',{'qualification':False,'exact_synthetic_counts_verified':True,'target_threshold_once_only_controls_pass':True,'invalid_resource_child_shared_pointers_not_dereferenced':True,'overflow_controls_pass':True,'rows':rows})
exports=p.original_test_environment(root,q)
for label,fixture in [('array','tests/test_nested_array_shadows.nano'),('record','tests/user_guide/ug_canonical_struct.nano')]:
 out=run(label,[str(root/'bin/nanoc_c'),fixture,'-o',str(q/(label+'-product'))],30,dict(os.environ,**exports,NANO_SHADOW_PHASE_TRACE='1'))
 rows=[json.loads(s) for s in (out/'command.stderr').read_text().splitlines() if s.startswith('{"event":"cseed-journal-census"')]
 assert rows == [], rows
 phases=[json.loads(s)['phase'] for s in (out/'command.stderr').read_text().splitlines() if s.startswith('{"event":"cseed-shadow-phase"')];assert phases.index('cleanup-end')<phases.index('dispatch-returned')<phases.index('completion-written')
 p.lifecycle.save(out/'census.json',rows)
state.update(phase='large-emitter');save();out=q/'emitter';out.mkdir()
try:state['emitter']=p.observe(root,out,exports)
finally:state.update(phase='terminal');save()
