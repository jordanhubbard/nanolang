"""I supervise reviewed probes and four isolated fake-process model modes once."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

B=Path(__file__).resolve().parent
MODES=[('315','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',False),('315-O','/home/linuxbrew/.linuxbrew/bin/python3.15','3.15.2',True),('312','/usr/bin/python3.12','3.12.3',False),('312-O','/usr/bin/python3.12','3.12.3',True)]

def need(value,message):
    if not value:raise RuntimeError('I refuse my preparation replay: '+message)

def seal():
    pins=json.loads((B/'legacy-preparation-current-inputs.json').read_bytes())
    for name,row in pins['files'].items():
        body=(B/name).read_bytes();need(len(body)==row['bytes'] and hashlib.sha256(body).hexdigest()==row['sha256'],'changed input '+name)
    return hashlib.sha256((B/'legacy-preparation-current-inputs.json').read_bytes()).hexdigest()

def main():
    # This supervisor must not be started before the actual implementation review
    # approves this exact source cohort. No attempt is repeated or overwritten.
    need(len(sys.argv)==2,'missing approved review name');kind=sys.argv[1]
    review=json.loads((B/(kind+'-review.json')).read_bytes());invocation=json.loads((B/(kind+'-invocation.json')).read_bytes())
    need(review['structured_output']['verdict']=='approve' and invocation['exit_code']==0 and invocation['sources_unchanged'] and not invocation['timed_out'],'unapproved implementation')
    need('legacy-preparation simulated-process amendment' in review['structured_output']['scope'],'wrong review scope')
    root=B.parents[4]
    pins=json.loads((B/'legacy-preparation-current-inputs.json').read_bytes())
    required={str((B/name).relative_to(root)):row['sha256'] for name,row in pins['files'].items()}
    required[str((B/'legacy-preparation-current-inputs.json').relative_to(root))]=hashlib.sha256((B/'legacy-preparation-current-inputs.json').read_bytes()).hexdigest()
    need(all(invocation['source_before_sha256'].get(name)==digest==invocation['source_after_sha256'].get(name) for name,digest in required.items()),'review omits sealed cohort')
    for name,digest in invocation['source_before_sha256'].items():need(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,'review source drift '+name)
    pinned=seal();evidence=B/'legacy-preparation-model-runs';evidence.mkdir(mode=0o700,exist_ok=False)
    need(not str(evidence.resolve()).startswith('/dev/shm/'),'audit log on scratch filesystem')
    with (evidence/'preservation.stdout.json').open('wb') as out,(evidence/'preservation.stderr.txt').open('wb') as err:
        code=subprocess.run([sys.executable,'-I','-S','-B',str(B/'check_legacy_preparation_preservation.py')],stdout=out,stderr=err,timeout=60).returncode
    need(code==0,'preservation checker failed')
    tree=ast.parse((B/'run_legacy_preparation_model.py').read_bytes());events=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EVENTS' for t in n.targets)))
    probes=[(event,86,event+'\n') for event in events]+[('trace-replacement',86,'sys.settrace\n'),('profile-replacement',86,'sys.setprofile\n'),('thread-trace-replacement',86,'threading.settrace\n'),('enospc',87,'ENOSPC\n'),('signal-pid',86,'os.kill\n'),('signal-group',86,'os.killpg\n'),('unsealed-code',86,'unsealed-exec\n'),('unsealed-loader',86,'unsealed-loader\n'),('unsealed-import',86,'unsealed-import\n'),('unraisable',89,'unraisable-error\n')]
    rows=[]
    def child(mode,python,version,optimized,name,expected,record):
        label=mode+'-'+name.replace('.','_');log=evidence/(label+'.audit.txt');stdout=evidence/(label+'.stdout.json');stderr=evidence/(label+'.stderr.txt')
        argv=[python,'-I','-S','-B']+(['-O'] if optimized else [])+[str(B/'run_legacy_preparation_model.py'),str(log),name]
        start=time.monotonic();timed_out=False
        with stdout.open('xb') as out,stderr.open('xb') as err:
            process=subprocess.Popen(argv,stdout=out,stderr=err)
            try:code=process.wait(timeout=180)
            except subprocess.TimeoutExpired:process.kill();code=process.wait();timed_out=True
        audit=log.read_bytes() if log.exists() else None
        row=dict(mode=mode,probe=name,argv=argv,exit_code=code,expected_exit_code=expected,timed_out=timed_out,seconds=time.monotonic()-start,audit_bytes=None if audit is None else len(audit),audit_sha256=None if audit is None else hashlib.sha256(audit).hexdigest(),stdout=stdout.name,stderr=stderr.name)
        rows.append(row);(evidence/'status.json').write_text(json.dumps(dict(input_sha256=pinned,rows=rows),indent=2)+'\n')
        need(not timed_out and code==expected and audit==record.encode(),'unexpected child status/audit '+label)
        if name=='run':
            value=json.loads(stdout.read_bytes());need(value['runtime']==dict(version=version,optimize=int(optimized),isolated=1),'wrong child runtime')
            need(value['original']['count']==66 and len(value['original_names'])==66 and value['audit_bytes']==0 and value['final_signals_match'] and value['source_hashes_unchanged'],'incomplete model result')
            expected_names=[x['name'] for x in json.loads((B/'control-tail-315-check_native_controller.stdout.json').read_bytes())['controls']]
            need(value['original_names']==expected_names and len(value['case_causes'])==3,'incomplete named cases or causes')
            need(value['adapter_checks'] and all(value[k] is False for k in ('actual_native_tools','actual_product','whole_main_approved','release_accepted')),'changed evidence scope')
        need(seal()==pinned,'changed source cohort')
    for mode,python,version,optimized in MODES:
        for name,expected,record in probes:child(mode,python,version,optimized,name,expected,record)
        child(mode,python,version,optimized,'run',0,'')
    print(json.dumps(dict(kind='reviewed_legacy_preparation_models',modes=4,probe_children=len(probes)*4,model_children=4,original_controls_per_mode=66,input_sha256=pinned,no_retries=True,actual_native=False,whole_main_approved=False,release_accepted=False),indent=2))

if __name__=='__main__':main()
