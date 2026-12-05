"""I supervise reviewed owner source models and one disclosed tooling child per mode."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
B=Path(__file__).resolve().parent;R=B.parents[4]
MODES=[('315','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',0),('315-O','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',1),('312','/usr/bin/python3.12','3.12.3',0),('312-O','/usr/bin/python3.12','3.12.3',1)]
def need(value,message):
    if not value:raise RuntimeError('I refuse my owner boundary replay: '+message)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    need(len(sys.argv)==2,'missing review name');kind=sys.argv[1]
    review=json.loads((B/(kind+'-review.json')).read_bytes());iv=json.loads((B/(kind+'-invocation.json')).read_bytes());pins=json.loads((B/(kind+'-inputs.json')).read_bytes())
    need(review['structured_output']['verdict']=='approve'and'owner-boundary source-model amendment'in review['structured_output']['scope']and iv['exit_code']==0 and not iv['timed_out']and iv['sources_unchanged'],'unapproved source models')
    required={str((B/n).relative_to(R))for n in('controller_owner.py','observer_bootstrap.py','native_controller.py','product_controller.py','check_owner_boundary.py','replay_owner_boundary.py','owner-boundary-source-delta.json','owner-boundary-static-pins.json','owner-boundary-plan.md')}
    policy=json.loads((B/'producer-policy-successor-policy.json').read_bytes())
    reads=set(policy['files'])|{'build_observer_inventory.py','helper_capture_policy.py','observer_file.py','provider_binding.py','producer-policy-successor-policy.json','producer-policy-successor-manifest.json','owner-boundary-source-delta.json','owner-boundary-static-pins.json'}
    reads|={'owner-boundary-before.'+n+'.txt'for n in('controller_owner.py','observer_bootstrap.py','native_controller.py','product_controller.py')}
    reads|={'check_owner_boundary.py','replay_owner_boundary.py','owner-boundary-plan.md'}
    required|={str((B/n).relative_to(R))for n in reads}
    need(required<=set(pins)==set(iv['source_before_sha256'])==set(iv['source_after_sha256']),'incomplete reviewed inputs')
    def seal():
        for name in pins:need(sha(R/name)==iv['source_before_sha256'][name]==iv['source_after_sha256'][name],'changed '+name)
    seal();directory=B/'owner-boundary-runs';directory.mkdir(mode=0o700,exist_ok=False);rows=[];baseline=None
    for label,python,version,optimized in MODES:
        argv=[python,'-I','-S','-B']+(['-O']if optimized else[])+[str(B/'check_owner_boundary.py')];started=time.monotonic();timed_out=False
        with(directory/(label+'.stdout.json')).open('xb')as out,(directory/(label+'.stderr.txt')).open('xb')as err:
            p=subprocess.Popen(argv,stdout=out,stderr=err)
            try:code=p.wait(timeout=180)
            except subprocess.TimeoutExpired:p.kill();code=p.wait();timed_out=True
        rows.append(dict(mode=label,argv=argv,exit_code=code,timed_out=timed_out,seconds=time.monotonic()-started,stdout_sha256=sha(directory/(label+'.stdout.json')),stderr_sha256=sha(directory/(label+'.stderr.txt'))))
        (directory/'status.json').write_text(json.dumps(dict(review=kind,rows=rows),indent=2)+'\n')
        need(code==0 and not timed_out and(directory/(label+'.stderr.txt')).read_bytes()==b'','failed model '+label);seal()
        value=json.loads((directory/(label+'.stdout.json')).read_bytes());need(value['runtime']==dict(version=version,optimized=optimized,isolated=1),'wrong runtime '+label)
        need(value['count']==len(value['checks'])and value['count']==sum(r['checks']for r in value['sections'].values())+2 and len(value['cases'])==91 and {n:r['cases']for n,r in value['sections'].items()}==dict(source=0,basics=25,resources=26,raising_audits=10,commands=8,preambles=22,stdlib_API=0,static_successor=0),'incomplete source controls')
        need(value['tooling_interpreter_and_stdlib_trusted_unsealed']is True,'missing tooling trust disclosure')
        need(value['fake_base_close_transitions_verified']is False,'overclaimed fake close transitions')
        need(all(value[k]is False for k in('actual_target_modules_imported','actual_signal_handlers_modified','actual_observer_native_executed','kqueue_native_verified','whole_main_approved','release_accepted')),'invalid authority')
        need(value['actual_tooling_python_children']==1 and value['stdlib_api']['tooling_python_children']==1,'undisclosed API probe')
        api=value['stdlib_api'];expected_argv=[python,'-I','-S','-B']+(['-O']if optimized else[])+['-c','import sys; sys.stdout.buffer.write(b"api\\n"); sys.stderr.buffer.write(b"err\\n")']
        need(api['argv']==expected_argv and api['returncode']==0 and api['stdout_bytes']==api['stderr_bytes']==4 and api['streams_closed']is True,'wrong API probe')
        invariant={k:v for k,v in value.items()if k not in('runtime','stdlib_api')}
        invariant['stdlib_api']={k:v for k,v in api.items()if k!='argv'}
        if baseline is None:baseline=invariant
        need(invariant==baseline,'different source-model results '+label)
    for suffix,value in(('manifest',baseline['successor']['manifest']),('inventory',baseline['successor']['report']),('policy',baseline['successor']['policy'])):
        with(B/('owner-boundary-successor-'+suffix+'.json')).open('x')as f:f.write(json.dumps(value,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(kind='reviewed_owner_boundary_source_models',modes=4,checks_per_mode=baseline['count'],cases_per_mode=len(baseline['cases']),no_retries=True,successor_files=96,code_roles=31,tooling_python_children_per_mode=1,actual_target_modules_imported=False,actual_observer_native_executed=False,kqueue_native_verified=False,whole_main_approved=False,release_accepted=False),sort_keys=True,indent=2))
if __name__=='__main__':main()
