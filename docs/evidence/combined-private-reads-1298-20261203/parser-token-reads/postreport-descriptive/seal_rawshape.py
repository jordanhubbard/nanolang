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
    inv=load('rawshape-results-invocation.json');review=load('rawshape-results-review.json')['structured_output'];start=load('rawshape-results-started.json')
    check(review['verdict']=='approve' and 'rawshape exact-return amendment' in review['scope'],'actual scoped result approval')
    check(not any(r['severity'].lower() in ('blocker','high','medium') for r in review['findings']),'no unresolved result finding')
    check(inv['kind']=='rawshape-results' and inv['exit_code']==0 and inv['timed_out'] is False and inv['sources_unchanged'] is True and inv['source_before_sha256']==inv['source_after_sha256']==start['source_before_sha256'],'actual completed result source seal')
    prompt=str((B/'rawshape-results-prompt.txt').relative_to(R));check(inv['prompt_sha256']==start['prompt_sha256']==inv['source_before_sha256'][prompt],'exact sealed result prompt')
    check(inv['tools']==['Read','Glob','Grep'] and inv['mcp_servers']==[] and inv['nested_agents_allowed'] is False and inv['source_edits_allowed'] is False,'restricted actual result review')
    for name,digest in inv['source_after_sha256'].items():check(sha((R/name).read_bytes())==digest,'actual result input '+name)
    readback=load('rawshape-readback-invocation.json');check(readback['exit_code']==0 and readback['stderr_bytes']==0 and readback['sources_unchanged'] is True and readback['source_before_sha256']==readback['source_after_sha256'],'actual independent readback reproduction')
    for name,digest in readback['source_after_sha256'].items():check(sha((R/name).read_bytes())==digest,'actual readback input '+name)
    check(readback['expected_output_sha256']==readback['output_sha256']==sha((B/'rawshape-independent-readback.json').read_bytes()),'same first/reproduced readback output hash')
    for stream,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
        raw=(B/('rawshape-readback.'+suffix)).read_bytes();check(len(raw)==readback[stream+'_bytes'] and sha(raw)==readback[stream+'_sha256'],'actual readback '+stream)
    batch=load('rawshape-runs/status.json');check(batch['complete'] is True and batch['retry'] is False and batch['inputs_unchanged'] is True and len(batch['rows'])==4,'complete one-pass four-mode batch')
    check(batch['cases_per_mode']==131 and batch['check_invocations_per_mode']==617,'actual finite case/invocation accounting')
    observations={}
    for row in batch['rows']:
        label=row['label'];check(row['exit_code']==0 and row['stderr_bytes']==0 and row['timed_out'] is False and row['retry'] is False,'actual successful child '+label)
        for stream in ('stdout','stderr'):
            raw=(B/'rawshape-runs'/(label+'.'+stream+'.txt')).read_bytes();check(len(raw)==row[stream+'_bytes'] and sha(raw)==row[stream+'_sha256'],'actual child stream '+label+' '+stream)
        output=load('rawshape-runs/'+label+'.stdout.txt');check(output['serializer_recursion_observations']==row['serializer_recursion_observations'],'actual declared recursion observations '+label)
        observations[label]=row['serializer_recursion_observations']
    supervisor=load('rawshape-supervisor-invocation.json');check(supervisor['complete'] is True and supervisor['exit_code']==0 and supervisor['stderr_bytes']==0 and supervisor['supervisor_sha256']==sha((B/'replay_rawshape.py').read_bytes()),'actual supervisor exit/source')
    for stream,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
        raw=(B/('rawshape-supervisor.'+suffix)).read_bytes();check(len(raw)==supervisor[stream+'_bytes'] and sha(raw)==supervisor[stream+'_sha256'],'actual supervisor '+stream)
    check(sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc','protected Puck C SHA')
    additional={}
    for name in ('rawshape-results-review.json','rawshape-results-invocation.json','rawshape-results-started.json','rawshape-checkpoint.md','rawshape-results.md','rawshape-independent-readback.json','rawshape-initial-readback.stdout.json','rawshape-initial-readback.stderr.txt','rawshape-readback.stdout.json','rawshape-readback.stderr.txt','seal_rawshape.py'):
        raw=(B/name).read_bytes();additional[name]=dict(bytes=len(raw),sha256=sha(raw))
    raw=(R/'docs/ROADMAP.md').read_bytes();additional['docs/ROADMAP.md']=dict(bytes=len(raw),sha256=sha(raw))
    model=load('rawshape-runs/315.stdout.txt');within=sum(r['check_invocations'] for r in model['sections']);outside=model['check_invocations']-within
    check(within==478 and outside==139,'actual section478/static-selection-accounting139 decomposition')
    evidence_scope=dict(independently_reconstructed=['Git before bytes','structural inverse','full call census','manifest bytes','execution AST pins'],hash_checked_authored_data=['classification/exclusion data','static producer catalog'],scanner_reproduction='four child static() runs and pure authoring build',guard_placement='implementation/source review and finite cause/disabled-guard controls, not the inverse alone')
    open_boundaries=['full5.1/all55commitments33/20/1/1/allthree#1322/original9d/failed-provider/Puck/original assertions/deadlines','whole-main Git/transitive execution and fatal fallback','complete field semantics/dynamic native producer types/earlier producer publication','stable graph/concurrent mutation/hostile shared memory','actual alias behavior beyond finite models/DAG expansion before MAX_DOCUMENT/scale/cost','target module import/provider ZIP/owned-action/signal/physical custody/FD/security/platform/release','successful optimized entry/provider and other Python builds/stack configurations']
    result=dict(kind='final_source_and_stream_seal_no_candidate_replay',checks=len(CHECKS),check_labels=CHECKS,result_review_inputs=len(inv['source_after_sha256']),result_input_hashes=inv['source_after_sha256'],additional=additional,evidence_scope=evidence_scope,open_boundaries=open_boundaries,section_check_invocations=within,other_check_invocations=outside,readback_checks=load('rawshape-independent-readback.json')['checks'],finite_cases_per_mode=131,check_invocations_per_mode=617,serializer_recursion_observations=observations,native_accepted=False,whole_main_approved=False,release_accepted=False)
    (B/'rawshape-final-seal.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('check_labels','result_input_hashes','additional','serializer_recursion_observations','open_boundaries','evidence_scope')},sort_keys=True))
if __name__=='__main__':main()
