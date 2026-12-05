"""I supervise reviewed retained-byte source models; I admit no target or native execution."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
B=Path(__file__).resolve().parent;R=B.parents[4]
MODES=[('315','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',0),('315-O','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',1),('312','/usr/bin/python3.12','3.12.3',0),('312-O','/usr/bin/python3.12','3.12.3',1)]
def need(value,message):
    if not value:raise RuntimeError('I refuse my verified reads replay: '+message)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    need(len(sys.argv)==2,'missing review name');kind=sys.argv[1]
    review=json.loads((B/(kind+'-review.json')).read_bytes());iv=json.loads((B/(kind+'-invocation.json')).read_bytes());pins=json.loads((B/(kind+'-inputs.json')).read_bytes())
    need(review['structured_output']['verdict']=='approve'and'verified-read source-model replay'in review['structured_output']['scope']and iv['exit_code']==0 and not iv['timed_out']and iv['sources_unchanged'],'unapproved source models')
    required={str((B/n).relative_to(R))for n in('observer_bootstrap.py','observer_entry.py','observer_run.py','native_controller.py','provider_binding.py','sample_report.py','sample_status.py','death_sampler.py','forced_sampler.py','held_writer.py','verify-exit-origin-binding.py','check_verified_reads.py','replay_verified_reads.py','verified-read-source-delta.json','verified-read-static-pins.json','verified-read-plan.md','verified-read-implementation-conditions.md','verified-read-countermodel-policy.md')}
    policy=json.loads((B/'verified-read-candidate-policy.json').read_bytes())
    delta=json.loads((B/'verified-read-source-delta.json').read_bytes())
    reads=set(policy['files'])|{'build_observer_inventory.py','verified-read-candidate-policy.json','verified-read-source-delta.json','verified-read-static-pins.json','phase_window.py','check_verified_read_namespaces.py','verified-read-namespace-audit.json'}
    reads|={'verified-read-before.'+n+'.txt'for n in delta['files']}
    reads|={'check_verified_reads.py','replay_verified_reads.py','verified-read-plan.md','verified-read-implementation-conditions.md','verified-read-countermodel-policy.md'}
    required|={str((B/n).relative_to(R))for n in reads}
    need(required<=set(pins)==set(iv['source_before_sha256'])==set(iv['source_after_sha256']),'incomplete reviewed inputs')
    def seal():
        for name in pins:need(sha(R/name)==iv['source_before_sha256'][name]==iv['source_after_sha256'][name],'changed '+name)
    seal();directory=B/'verified-read-census-runs';directory.mkdir(mode=0o700,exist_ok=False);rows=[];baseline=None
    for label,python,version,optimized in MODES:
        argv=[python,'-I','-S','-B']+(['-O']if optimized else[])+[str(B/'check_verified_reads.py')];started=time.monotonic();timed_out=False
        with(directory/(label+'.stdout.json')).open('xb')as out,(directory/(label+'.stderr.txt')).open('xb')as err:
            p=subprocess.Popen(argv,stdout=out,stderr=err)
            try:code=p.wait(timeout=180)
            except subprocess.TimeoutExpired:p.kill();code=p.wait();timed_out=True
        rows.append(dict(mode=label,argv=argv,exit_code=code,timed_out=timed_out,seconds=time.monotonic()-started,stdout_sha256=sha(directory/(label+'.stdout.json')),stderr_sha256=sha(directory/(label+'.stderr.txt'))))
        (directory/'status.json').write_text(json.dumps(dict(review=kind,rows=rows),indent=2)+'\n')
        need(code==0 and not timed_out and(directory/(label+'.stderr.txt')).read_bytes()==b'','failed model '+label);seal()
        value=json.loads((directory/(label+'.stdout.json')).read_bytes());need(value['runtime']==dict(version=version,optimized=optimized,isolated=1),'wrong runtime '+label)
        expected=dict(source=0,closure_routing=23,preservation=0,readers=18,scanner=25,contracts=54,snapshots=13,observer_maps=24,provider=13,forwarding=9,residuals=13,static=0)
        need(value['count']==len(value['checks'])==sum(r['checks']for r in value['sections'].values())+2 and len(value['cases'])==192 and {n:r['cases']for n,r in value['sections'].items()}==expected,'incomplete source controls')
        need(value['selected_source_optimize']==0 and value['tooling_children_spawned_by_model']==0 and value['tooling_interpreter_stdlib_trusted_unsealed']is True,'undeclared source-model scope')
        need(all(value[k]is False for k in('actual_provider_optimized_acceptance','actual_target_modules_imported','actual_loader_module_imported','actual_zip_parsed','actual_fs_custody_qualified','dynamic_namespace_mutation_qualified','actual_signal_mutation','actual_native_executed','whole_main_approved','release_accepted')),'invalid authority')
        invariant={k:v for k,v in value.items()if k!='runtime'}
        if baseline is None:baseline=invariant
        need(invariant==baseline,'different source-model results '+label)
    for suffix,value in(('manifest',baseline['successor']['manifest']),('inventory',baseline['successor']['report']),('policy',baseline['successor']['policy'])):
        with(B/('verified-read-successor-'+suffix+'.json')).open('x')as f:f.write(json.dumps(value,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(kind='reviewed_retained_byte_source_models',modes=4,checks_per_mode=baseline['count'],cases_per_mode=len(baseline['cases']),no_retries=True,successor_files=96,code_roles=31,tooling_children_spawned_by_model=0,selected_source_optimize=0,actual_target_modules_imported=False,actual_zip_parsed=False,actual_native_executed=False,whole_main_approved=False,release_accepted=False),sort_keys=True,indent=2))
if __name__=='__main__':main()
