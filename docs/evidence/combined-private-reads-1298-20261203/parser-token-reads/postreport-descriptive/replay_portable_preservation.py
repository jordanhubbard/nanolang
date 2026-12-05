"""I run one reviewed pure-AST bridge and five checker comparisons without retry."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

B=Path(__file__).resolve().parent
R=B.parents[4]
MODES=[('315','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',False),('315-O','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',True),('312','/usr/bin/python3.12','3.12.3',False),('312-O','/usr/bin/python3.12','3.12.3',True),('314-generator','/home/jkh/.local/bin/python3','3.14.7',False)]
SOURCES=('check_portable_preparation_preservation.py','build_portable_preservation_bridge.py','replay_portable_preservation.py')

def need(value,message):
    if not value:raise RuntimeError('I refuse my portable replay: '+message)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    need(len(sys.argv)==2,'missing approved implementation name');kind=sys.argv[1]
    review=json.loads((B/(kind+'-review.json')).read_bytes());iv=json.loads((B/(kind+'-invocation.json')).read_bytes())
    need(review['structured_output']['verdict']=='approve' and 'portable-preservation pure-AST amendment'in review['structured_output']['scope'] and iv['exit_code']==0 and iv['sources_unchanged'] and not iv['timed_out'],'unapproved source cohort')
    pins=json.loads((B/(kind+'-inputs.json')).read_bytes())
    required={str((B/name).relative_to(R))for name in SOURCES}|{str((B/'portable-preservation-plan.md').relative_to(R))}
    need(required<=set(pins)<=set(iv['source_before_sha256']),'incomplete approval')
    for name in pins:need(sha(R/name)==iv['source_before_sha256'][name]==iv['source_after_sha256'][name],'changed reviewed '+name)
    old_manifest=B/'legacy-preparation-current-inputs.json'
    need(sha(old_manifest)=='f9ff2e3de770284c373f07245e06e6fcb9ac5b2959236781ed199b8930e77c0f','changed historical manifest')
    historical=json.loads(old_manifest.read_bytes())['files']
    def sealed():
        for name,row in historical.items():need(sha(B/name)==row['sha256'] and(B/name).stat().st_size==row['bytes'],'changed historical '+name)
        for name in pins:need(sha(R/name)==iv['source_before_sha256'][name],'source drift '+name)
    sealed();directory=B/'portable-preservation-runs';directory.mkdir(mode=0o700,exist_ok=False)
    need(not(B/'portable-preservation-whitelist.json').exists() and not(B/'portable-preservation-bridge.json').exists(),'prior bridge output')
    rows=[]
    def child(label,argv):
        start=time.monotonic();timed_out=False
        with(directory/(label+'.stdout.json')).open('xb')as out,(directory/(label+'.stderr.txt')).open('xb')as err:
            process=subprocess.Popen(argv,stdout=out,stderr=err)
            try:code=process.wait(timeout=180)
            except subprocess.TimeoutExpired:process.kill();code=process.wait();timed_out=True
        rows.append(dict(label=label,argv=argv,exit_code=code,timed_out=timed_out,seconds=time.monotonic()-start,stdout_sha256=sha(directory/(label+'.stdout.json')),stderr_sha256=sha(directory/(label+'.stderr.txt'))))
        (directory/'status.json').write_text(json.dumps(dict(review=kind,rows=rows),indent=2)+'\n')
        need(not timed_out and code==0 and(directory/(label+'.stderr.txt')).read_bytes()==b'','failed '+label)
        sealed();return json.loads((directory/(label+'.stdout.json')).read_bytes())
    child('bridge',['/home/jkh/.local/bin/python3','-I','-S','-B',str(B/'build_portable_preservation_bridge.py')])
    bridge_sha=sha(B/'portable-preservation-bridge.json');white_sha=sha(B/'portable-preservation-whitelist.json');baseline=None
    for label,python,version,optimized in MODES:
        result=child(label,[python,'-I','-S','-B']+(['-O']if optimized else[])+[str(B/'check_portable_preparation_preservation.py')])
        need(result['runtime']==dict(version=version,optimized=int(optimized),isolated=1),'wrong runtime '+label)
        need((result['original_calls'],result['exact_edits'],result['api_sites'])==(83,50,9),'changed old coverage '+label)
        need(result['observations']==result['roundtrip'] and len(result['controls'])==15 and all(c['expected_gate']==c['observed_gate']for c in result['controls']),'incomplete controlled causes '+label)
        need(all(result[k]is False for k in('actual_target_imports','actual_native','whole_main_approved','release_accepted')),'changed authority '+label)
        invariant={k:v for k,v in result.items()if k!='runtime'}
        if baseline is None:baseline=invariant
        need(invariant==baseline,'different cross-version canonical result '+label)
        need(sha(B/'portable-preservation-bridge.json')==bridge_sha and sha(B/'portable-preservation-whitelist.json')==white_sha,'changed bridge output')
    print(json.dumps(dict(kind='reviewed_portable_ast_replay',checker_modes=5,bridge_runs=1,no_retries=True,review=kind,whitelist_sha256=white_sha,bridge_sha256=bridge_sha,observations=baseline['observations'],controls_per_mode=len(baseline['controls']),original_calls=83,exact_edits=50,api_sites=9,historical_inputs_unchanged=112,actual_target_imports=False,actual_native=False,whole_main_approved=False,release_accepted=False),sort_keys=True,indent=2))

if __name__=='__main__':main()
