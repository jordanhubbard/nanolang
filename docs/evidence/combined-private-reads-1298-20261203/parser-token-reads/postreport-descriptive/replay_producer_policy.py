"""I supervise reviewed provider source models, not native/provider execution."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
B=Path(__file__).resolve().parent;R=B.parents[4]
MODES=[('315','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',0),('315-O','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',1),('312','/usr/bin/python3.12','3.12.3',0),('312-O','/usr/bin/python3.12','3.12.3',1)]
def need(value,message):
    if not value:raise RuntimeError('I refuse my producer policy replay: '+message)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    need(len(sys.argv)==2,'missing review name');kind=sys.argv[1]
    review=json.loads((B/(kind+'-review.json')).read_bytes());iv=json.loads((B/(kind+'-invocation.json')).read_bytes());pins=json.loads((B/(kind+'-inputs.json')).read_bytes())
    need(review['structured_output']['verdict']=='approve'and'producer-policy source-model amendment'in review['structured_output']['scope']and iv['exit_code']==0 and not iv['timed_out']and iv['sources_unchanged'],'unapproved source models')
    required={str((B/n).relative_to(R))for n in('provider_binding.py','observer_bootstrap.py','check_producer_policy.py','replay_producer_policy.py','producer-policy-source-delta.json','producer-policy-execution-plan.md')}
    need(required<=set(pins)==set(iv['source_before_sha256'])==set(iv['source_after_sha256']),'incomplete reviewed inputs')
    def seal():
        for name in pins:need(sha(R/name)==iv['source_before_sha256'][name]==iv['source_after_sha256'][name],'changed '+name)
    seal();directory=B/'producer-policy-runs';directory.mkdir(mode=0o700,exist_ok=False);rows=[];baseline=None
    for label,python,version,optimized in MODES:
        argv=[python,'-I','-S','-B']+(['-O']if optimized else[])+[str(B/'check_producer_policy.py')];started=time.monotonic();timed_out=False
        with(directory/(label+'.stdout.json')).open('xb')as out,(directory/(label+'.stderr.txt')).open('xb')as err:
            p=subprocess.Popen(argv,stdout=out,stderr=err)
            try:code=p.wait(timeout=180)
            except subprocess.TimeoutExpired:p.kill();code=p.wait();timed_out=True
        rows.append(dict(mode=label,argv=argv,exit_code=code,timed_out=timed_out,seconds=time.monotonic()-started,stdout_sha256=sha(directory/(label+'.stdout.json')),stderr_sha256=sha(directory/(label+'.stderr.txt'))))
        (directory/'status.json').write_text(json.dumps(dict(review=kind,rows=rows),indent=2)+'\n')
        need(code==0 and not timed_out and(directory/(label+'.stderr.txt')).read_bytes()==b'','failed model '+label);seal()
        value=json.loads((directory/(label+'.stdout.json')).read_bytes());need(value['runtime']==dict(version=version,optimized=optimized,isolated=1),'wrong runtime '+label)
        need(value['count']==len(value['checks'])and value['count']>100 and len(value['causes'])>25,'incomplete source controls')
        need(all(value[k]is False for k in('actual_producer_imported','actual_archive_or_native_executed','whole_main_approved','release_accepted')),'invalid authority')
        invariant={k:v for k,v in value.items()if k not in('runtime','debug_source_compilation','current_function_ast_sha256')}
        if baseline is None:baseline=invariant
        need(invariant==baseline,'different source-model results '+label)
    for suffix,value in(('manifest',baseline['successor']['manifest']),('inventory',baseline['successor']['report']),('policy',baseline['successor']['policy'])):
        with(B/('producer-policy-successor-'+suffix+'.json')).open('x')as f:f.write(json.dumps(value,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(kind='reviewed_producer_policy_source_models',modes=4,checks_per_mode=baseline['count'],causes_per_mode=len(baseline['causes']),no_retries=True,successor_files=96,code_roles=31,actual_producer_imported=False,actual_archive_or_native_executed=False,whole_main_approved=False,release_accepted=False),sort_keys=True,indent=2))
if __name__=='__main__':main()
