from pathlib import Path
import subprocess,sys,json,time,hashlib
q=Path(__file__).resolve().parent;root=q/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');sys.path.insert(0,str(w/'scripts'));import ci_shadow_cleanup_phases as p
state={'qualification':False,'commands':[]};save=lambda:(q/'state.json').write_text(json.dumps(state,indent=2)+'\n')
for label,targets,limit in [('build',['bin/nanoc_c'],120),('full-eval-and-ownership',['test-eval','test-eval-record-binding-ownership','test-eval-hashmap-ownership','test-eval-async-ownership'],600)]:
 out=q/label;out.mkdir();start=time.monotonic();argv=['make','-f','Makefile.gnu','-j2','CC=/usr/bin/cc']+targets;state.update(phase=label);save()
 p.lifecycle.captured(argv,out,'command',cwd=root,timeout=limit)
 state['commands'].append({'label':label,'argv':argv,'exit':0,'seconds':time.monotonic()-start,'bound_seconds':limit});save()
exports=p.original_test_environment(root,q);out=q/'emitter';out.mkdir();state.update(phase='emitter');save()
try:state['emitter']=p.observe(root,out,exports,cleanup_required=False)
finally:state.update(phase='terminal');save()
