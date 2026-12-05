"""I independently reread my static Git binding evidence; I run no observer."""
import hashlib
import json
from pathlib import Path
import subprocess

B=Path(__file__).resolve().parent
R=B.parents[4]
COUNT=0


def check(value):
    global COUNT
    if not value:raise RuntimeError('I refuse my Git binding evidence readback.')
    COUNT+=1


def raw(name):return (B/name).read_bytes()
def doc(name):return json.loads(raw(name))
def sha(value):return hashlib.sha256(value).hexdigest()


def main():
    delta=doc('git-command-binding-source-delta.json');archives={}
    for row in delta['files']:
        before=raw(row['before_archive']);after=raw(row['file']);archives[row['file']]=before
        check(sha(before)==row['before_sha256'] and sha(after)==row['after_sha256'])
        check(before==row['before'].encode() and after==row['after'].encode())
        path=str((B/row['file']).relative_to(R))
        check(subprocess.check_output(['git','show','471ddae74d80c08d7f404c661fefedd542fe2e38:'+path],cwd=R)==before)
    for name,digest in doc('git-command-binding-source-pins.json').items():
        value=(R/name[1:]).read_bytes() if name.startswith('@') else raw(name)
        check(sha(value)==digest)
    old_manifest=raw('static-package-manifest.json');check(sha(old_manifest)=='008e026ebd99a3cca7a6977dbc71595dcc83716e1d72ba155796f0ca42b46b12')
    receipts=doc('git-command-binding-replay.json')['runs'];normalized=[]
    for run in receipts:
        check(run['exit_code']==0 and raw(run['stderr'])==b'')
        value=raw(run['stdout']);check(sha(value)==run['stdout_sha256']);result=json.loads(value);normalized.append(result)
        check(result['checks']==len(result['passed']) and result['checks']>150)
        check(len(result['api_bindings'])>=40 and all(row['bind_refusal'] is None for row in result['api_bindings']))
        check(len(result['original_refusals'])==1 and "'custody'" in result['original_refusals'][0]['bind_refusal'])
        check(set(result['result_keys'])=={'stdout','stderr','manifest','storage','wait_completion'})
        for row in result['result_reads']:check(row['keys'] and set(row['keys'])<=set(result['result_keys']))
        check([row['case'] for row in result['fixed_flow_models']]==['original','bad-completion','current'])
        check(result['fixed_flow_models'][-1]['stages'][-1]=='prepare')
        for row in result['fixed_flow_models'][:-1]:check(row['stages'][-1]=='git-context' and 'prepare' not in row['stages'])
        check(result['scope']=='static-source-only' and result['old_manifest_policy_unchanged_historical'] is True)
        for key in ('observer_imported','native_execution','whole_main_approved','release_accepted'):check(result[key] is False)
        wrapper=result['successor_manifest'];check(wrapper['authority']=='static-source-only' and wrapper['old_manifest_policy_unchanged_historical'] is True and wrapper['open_findings']==result['open_findings'])
        check(len(result['open_findings'])==9 and result['bound_count']==len(result['api_bindings']) and result['refused_count']==0)
        check(result['per_file_counts']['native_controller.py']==1 and len(result['known_historical_refusals'])==2)
        for mutation in result['query_mutations']:check(mutation['expected_primary'].startswith('I refuse '))
        manifest=wrapper['manifest'];check(len(manifest['files'])==96 and len(manifest['python_files'])==31)
        for name,row in manifest['files'].items():check(row==dict(bytes=len(raw(name)),sha256=sha(raw(name))))
    check(len(normalized)==4 and all(row==normalized[0] for row in normalized))
    check({(run['python_version'],run['optimized']) for run in receipts}=={('3.15.2',False),('3.15.2',True),('3.12.3',False),('3.12.3',True)})
    check(doc('git-command-binding-successor-manifest.json')==normalized[0]['successor_manifest'])
    for kind in ('whole-main-source-design','git-command-binding-design','git-command-binding-implementation-revised'):
        invocation=doc(kind+'-invocation.json');review=doc(kind+'-review.json')['structured_output']
        check(invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['sources_unchanged'] is True)
        check(invocation['source_before_sha256']==invocation['source_after_sha256'])
        check(review['verdict']==('reject' if kind=='whole-main-source-design' else 'approve'))
        check(invocation['prompt_sha256']==sha(raw(kind+'-prompt.txt')))
        for path,digest in invocation['source_after_sha256'].items():
            name=Path(path).name;value=(R/path).read_bytes()
            if kind!='git-command-binding-implementation-revised' and name in archives:value=archives[name]
            if kind=='git-command-binding-design' and name=='git-command-binding-plan.md':value=raw('git-command-binding-plan-before-conditions.md.txt')
            check(sha(value)==digest)
    check(doc('git-command-binding-implementation-review.json')['structured_output']['verdict']=='reject')
    old_review=doc('git-command-binding-implementation-invocation.json')
    for name in ('main_git_context.py','check_git_command_binding.py','git-command-binding-source-pins.json','git-command-binding-source-delta.json'):
        check(sha(raw('git-binding-before-review.'+name+'.txt'))==old_review['source_before_sha256'][str((B/name).relative_to(R))])
    check(sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
    return dict(kind='Git_command_binding_source_evidence_readback',checks=COUNT,passed=True,native_execution=False,whole_main_approved=False,release_accepted=False)


if __name__=='__main__':print(json.dumps(main(),sort_keys=True,indent=2))
