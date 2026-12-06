"""I seal approved retained sources/streams; I replay no candidate."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path.cwd();CHECKS=[]
def check(value,label):
    if not value:raise AssertionError(label)
    CHECKS.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):return json.loads((B/name).read_bytes())
def main():
    inv=load('gitexec-results-invocation.json');review=load('gitexec-results-review.json')['structured_output'];start=load('gitexec-results-started.json')
    check(review['verdict']=='approve' and 'Git execution declaration' in review['scope'],'actual scoped result approval')
    check(not any(r['severity'].lower() in ('blocker','high','medium') for r in review['findings']),'no unresolved result finding')
    check(inv['kind']=='gitexec-results' and inv['exit_code']==0 and inv['timed_out'] is False and inv['sources_unchanged'] is True and inv['source_before_sha256']==inv['source_after_sha256']==start['source_before_sha256'],'actual completed result source seal')
    prompt=str((B/'gitexec-results-prompt.txt').relative_to(R));check(inv['prompt_sha256']==start['prompt_sha256']==inv['source_before_sha256'][prompt],'exact sealed result prompt')
    check(inv['tools']==['Read','Glob','Grep'] and inv['mcp_servers']==[] and inv['nested_agents_allowed'] is False and inv['source_edits_allowed'] is False,'restricted actual result review')
    for name,digest in inv['source_after_sha256'].items():check(sha((R/name).read_bytes())==digest,'actual result input '+name)
    readback=load('gitexec-symtable-readback-invocation.json');check(readback['exit_code']==0 and readback['stderr_bytes']==0 and readback['sources_unchanged'] is True and readback['source_before_sha256']==readback['source_after_sha256'],'actual independent readback reproduction')
    for name,digest in readback['source_after_sha256'].items():check(sha((R/name).read_bytes())==digest,'actual readback input '+name)
    check(readback['expected_output_sha256']==readback['output_sha256']==sha((B/'gitexec-symtable-independent-readback.json').read_bytes()),'same first/reproduced readback output hash')
    for stream,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
        raw=(B/('gitexec-symtable-readback.'+suffix)).read_bytes();check(len(raw)==readback[stream+'_bytes'] and sha(raw)==readback[stream+'_sha256'],'actual readback '+stream)
    batch=load('gitexec-symtable-runs/status.json');check(batch['complete'] is True and batch['retry'] is False and batch['inputs_unchanged'] is True and len(batch['rows'])==4,'complete one-pass four-mode batch')
    model=load('gitexec-symtable-runs/315.stdout.txt');check(batch['cases_per_mode']==model['cases']==len(set(model['case_labels'])) and batch['check_invocations_per_mode']==model['check_invocations']==len(model['check_labels']),'actual finite case/invocation accounting')
    for row in batch['rows']:
        label=row['label'];check(row['exit_code']==0 and row['stderr_bytes']==0 and row['timed_out'] is False and row['retry'] is False,'actual successful child '+label)
        for stream in ('stdout','stderr'):
            raw=(B/'gitexec-symtable-runs'/(label+'.'+stream+'.txt')).read_bytes();check(len(raw)==row[stream+'_bytes'] and sha(raw)==row[stream+'_sha256'],'actual child stream '+label+' '+stream)
    supervisor=load('gitexec-symtable-supervisor-invocation.json');check(supervisor['complete'] is True and supervisor['exit_code']==0 and supervisor['stderr_bytes']==0 and supervisor['supervisor_sha256']==sha((B/'replay_gitexec_symtable.py').read_bytes()),'actual supervisor exit/source')
    for stream,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
        raw=(B/('gitexec-symtable-supervisor.'+suffix)).read_bytes();check(len(raw)==supervisor[stream+'_bytes'] and sha(raw)==supervisor[stream+'_sha256'],'actual supervisor '+stream)
    check(sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc','protected Puck C SHA')
    additional={}
    for name in ('gitexec-results-review.json','gitexec-results-invocation.json','gitexec-results-started.json','gitexec-checkpoint.md','gitexec-results.md','gitexec-symtable-independent-readback.json','gitexec-symtable-initial-readback.stdout.json','gitexec-symtable-initial-readback.stderr.txt','gitexec-symtable-readback.stdout.json','gitexec-symtable-readback.stderr.txt','seal_gitexec_symtable.py'):
        raw=(B/name).read_bytes();additional[name]=dict(bytes=len(raw),sha256=sha(raw))
    raw=(R/'docs/ROADMAP.md').read_bytes();additional['docs/ROADMAP.md']=dict(bytes=len(raw),sha256=sha(raw))
    evidence_scope=dict(independently_reconstructed=['before-image bytes against actual design pins','two structural inverses','full call census with owner/occurrence','manifest bytes','execution AST pins'],hash_checked_authored_data=['classification/exclusion data','source/installer audits'],scanner_reproduction='four child static() runs and unchanged scanner body; corrected author wrapper uses bytes and historical wrappers used disclosed Git reads',guard_placement='source review, independent lexical insertion check and finite faulty-agreement controls; not inverse alone',privacy='only fixed declaration and constructed residual-envelope fake sentinels, plus unchanged projection source literals')
    open_boundaries=['full5.1/all55commitments33/20/1/1/allthree#1322/original9d/failed-provider/Puck/original assertions/deadlines','Git configuration-driven execution: no key policy, execution census, prevention, absence or transitive qualification','fatal fallback adjudication and whole-main integration/re-review','dynamic/alias/concurrency/native/provider/serializer/host/tree/FD/security/platform/release','successful optimized entry/provider and other Python builds/configurations']
    result=dict(kind='final_source_and_stream_seal_no_candidate_replay',checks=len(CHECKS),check_labels=CHECKS,result_review_inputs=len(inv['source_after_sha256']),result_input_hashes=inv['source_after_sha256'],additional=additional,evidence_scope=evidence_scope,open_boundaries=open_boundaries,readback_checks=load('gitexec-symtable-independent-readback.json')['checks'],finite_cases_per_mode=model['cases'],check_invocations_per_mode=model['check_invocations'],native_accepted=False,whole_main_approved=False,release_accepted=False)
    (B/'gitexec-final-seal.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('check_labels','result_input_hashes','additional','open_boundaries','evidence_scope')},sort_keys=True))
if __name__=='__main__':main()
