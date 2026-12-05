"""I seal retained sources and observed streams; I replay no candidate."""
import hashlib,json,os,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path.cwd();CHECKS=[]
def check(value,label):
    if not value:raise AssertionError(label)
    CHECKS.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):return json.loads((B/name).read_bytes())
def main():
    inv=load('preimport-results-invocation.json');review=load('preimport-results-review.json')['structured_output']
    check(review['verdict']=='approve' and 'preimport trust-ordering amendment' in review['scope'],'actual scoped result approval')
    check(not any(r['severity'].lower() in ('blocker','high','medium') for r in review['findings']),'no unresolved result finding')
    check(inv['exit_code']==0 and inv['timed_out'] is False and inv['sources_unchanged'] is True and inv['source_before_sha256']==inv['source_after_sha256'],'completed actual result invocation')
    for name,expected in inv['source_before_sha256'].items():check(sha((R/name).read_bytes())==expected,'result input seal '+name)
    started=load('preimport-results-started.json');prompt=str((B/'preimport-results-prompt.txt').relative_to(R))
    check(inv['kind']=='preimport-results' and inv['prompt_sha256']==started['prompt_sha256']==inv['source_before_sha256'][prompt] and started['source_before_sha256']==inv['source_before_sha256'],'exact result review kind/prompt/durable start')
    check(inv['tools']==['Read','Glob','Grep'] and inv['mcp_servers']==[] and inv['nested_agents_allowed'] is False and inv['source_edits_allowed'] is False,'restricted actual result review')
    readback=load('preimport-readback-invocation.json')
    check(readback['exit_code']==0 and readback['sources_unchanged'] is True and readback['source_before_sha256']==readback['source_after_sha256'] and readback['stderr_bytes']==0,'recorded independent readback reproduction')
    for name,expected in readback['source_after_sha256'].items():check(sha((R/name).read_bytes())==expected,'readback input seal '+name)
    check(readback['expected_output_sha256']==readback['output_sha256']==sha((B/'preimport-independent-readback.json').read_bytes()),'reproduced independent output hash')
    for label,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
        raw=(B/('preimport-readback.'+suffix)).read_bytes();check(len(raw)==readback[label+'_bytes'] and sha(raw)==readback[label+'_sha256'],'readback actual '+label)
    run=load('preimport-runs/status.json');supervisor=load('preimport-supervisor-invocation.json')
    check(run['complete'] is True and run['retry'] is False and len(run['model_rows'])==len(run['tooling_rows'])==4,'one complete exact four-plus-four batch')
    check(run['checks_per_mode']==441 and run['cases_per_mode']==152,'observed finite model counts')
    check(supervisor['complete'] is True and supervisor['exit_code']==0 and supervisor['stderr_bytes']==0,'actual supervisor exit')
    for row in [*run['model_rows'],*run['tooling_rows']]:
        for stream in ('stdout','stderr'):
            raw=(B/'preimport-runs'/(row['label']+'.'+stream+'.txt')).read_bytes();check(sha(raw)==row[stream+'_sha256'] and len(raw)==row[stream+'_bytes'],'child actual stream '+row['label']+' '+stream)
        check(row['exit_code']==row['expected_exit'] and row['timed_out'] is False and row['stderr_bytes']==0 and row['retry'] is False,'child no retry/timeout '+row['label'])
    volume=Path.home()/'.local/share/fleet-migration/puck-volume';check(os.path.ismount(volume),'live fleet volume remains mounted')
    for directory in {Path(row['argv'][-1]).parent for row in run['tooling_rows']}:
        check(directory.parent==volume and directory.name.startswith('nanolang-preimport-reviewed-tooling-'),'owned tooling directory identity')
        try:os.lstat(directory)
        except FileNotFoundError:check(True,'live tooling directory absence')
        else:raise AssertionError('tooling directory remains')
    check(sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc','protected Puck C SHA')
    additional={}
    for name in ('preimport-results-review.json','preimport-results-invocation.json','preimport-results-started.json','preimport-checkpoint.md','preimport-initial-readback.stdout.json','preimport-initial-readback.stderr.txt','seal_preimport.py'):
        raw=(B/name).read_bytes();additional[name]=dict(bytes=len(raw),sha256=sha(raw))
    raw=(R/'docs/ROADMAP.md').read_bytes();additional['docs/ROADMAP.md']=dict(bytes=len(raw),sha256=sha(raw))
    result=dict(kind='final_source_and_stream_seal_not_candidate_replay',checks=len(CHECKS),check_labels=CHECKS,result_review_inputs=len(inv['source_before_sha256']),result_review_input_hashes=inv['source_before_sha256'],additional=additional,readback_checks=load('preimport-independent-readback.json')['checks'],source_model_checks_per_mode=441,finite_cases_per_mode=152,native_accepted=False,whole_main_approved=False,release_accepted=False)
    (B/'preimport-final-seal.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('check_labels','result_review_input_hashes','additional')},sort_keys=True))
if __name__=='__main__':main()
