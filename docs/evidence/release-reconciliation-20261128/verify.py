"""I validate my release audit and its evidence boundaries without executing products."""
import argparse
import collections
import copy
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

REVISION = '60def698d74e1538ee8721cda58c1a03e1df0fe4'
MANIFEST_SHA256 = '9963732e400111741d75a6e4f3cc8591150ba0f1b0261e4e9c56127ef82f49f3'
STATES = {'recorded_complete': 16, 'implemented_pending_qualification': 6,
          'mapped_locally_qualified': 2, 'partial': 20,
          'unresolved_historical': 1, 'release_gate': 10}
OPTIONAL = {'10661','10663','10664','10670','10671','10672','10673','10674'}
DEFERRED = {'9567','9568','9569','9570','10676'}
EXTRA = {'LITAI-001','NANOISA-NANOLANG-C-001'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scope_rows(source):
    result = {}
    closeouts = 0
    for line in source.splitlines():
        found = re.match(r'- \*\*(Done|Implemented|Required|Optional|Deferred-to-later|Obsolete)([^*]*)\*\*(.*)', line)
        if not found:
            continue
        status, suffix, text = found.groups()
        number = re.search(r'\((\d+)\)', suffix)
        if number:
            identity = number[1]
        else:
            closeouts += 1
            identity = 'closeout-' + str(closeouts)
        assert identity not in result
        result[identity] = status
    assert len(result) == 67 and closeouts == 3
    return result


def check_inventory(value, original):
    assert value['schema'] == 1 and value['audited_revision'] == REVISION
    assert value['audit_issue'] == 1276 and value['parent_issue'] == 976
    assert value['scope_changed'] is False and value['milestone_states_changed'] is False
    assert value['release_ready'] is False and value['baseline_is_current_acceptance'] is False
    rows = value['entries']
    by_id = {row['id']: row for row in rows}
    assert len(rows) == len(by_id) == 69
    assert set(by_id) == set(original) | EXTRA
    required = set(by_id) - OPTIONAL - DEFERRED - {'10656'}
    assert len(required) == 55
    for identity, status in original.items():
        assert by_id[identity]['baseline'] == status
    assert {k for k, r in by_id.items() if r['required']} == required
    assert {k for k, r in by_id.items() if r['classification'] == 'optional'} == OPTIONAL
    assert {k for k, r in by_id.items() if r['classification'] == 'deferred'} == DEFERRED
    assert {k for k, r in by_id.items() if r['classification'] == 'obsolete'} == {'10656'}
    counts = value['counts']
    assert {k:counts[k] for k in ['headline','required','optional','deferred','obsolete']} == dict(headline=69,required=55,optional=8,deferred=5,obsolete=1)
    observed = dict(collections.Counter(by_id[k]['current_state'] for k in required))
    assert observed == counts['current_states'] == STATES
    assert {k for k in required if by_id[k]['current_state']=='recorded_complete'} == {k for k in required if by_id[k]['baseline']=='Done'}
    assert {k for k in required if by_id[k]['current_state']=='implemented_pending_qualification'} == {k for k in required if by_id[k]['baseline']=='Implemented'}
    assert {k for k in required if by_id[k]['current_state']=='mapped_locally_qualified'} == {'10407','10409'}
    assert by_id['10494']['current_state'] == 'unresolved_historical'
    milestones = {m['id']:m for m in value['milestones']}
    assert set(milestones) == {'B0','M1','M2','M3','M4','M5','M6','M7'}
    assigned = []
    for identity, milestone in milestones.items():
        assert milestone['proposed'] is True and milestone['exit']
        assert set(milestone['depends_on']) <= set(milestones)
        expected = sorted(k for k in required if by_id[k]['milestone'] == identity)
        assert sorted(milestone['primary_requirements']) == expected
        assigned += milestone['primary_requirements']
    assert len(assigned) == len(set(assigned)) == 55 and set(assigned) == required
    visited, active = set(), set()
    def visit(identity):
        assert identity not in active, 'I reject a milestone dependency cycle.'
        if identity in visited:
            return
        active.add(identity)
        for parent in milestones[identity]['depends_on']:
            visit(parent)
        active.remove(identity)
        visited.add(identity)
    for identity in milestones:
        visit(identity)
    assert set(by_id['9538']['acceptance_milestones']) == {'M3','M4','M5','M7'}
    for row in rows:
        assert row['release_accepted'] is False
        assert row['proposed_disposition_approved'] is False and row['proposed_release_lane']
        assert row['requirement'] and row['implemented'] and row['remaining'] and row['evidence'] and row['issues']
        assert set(row['acceptance_milestones']) <= set(milestones)
        if row['required']:
            assert 'M7' in row['acceptance_milestones']
            assert row['milestone'] in milestones
        else:
            assert row['milestone'] is None and row['current_state'] == 'excluded'
        for record in row['evidence']:
            assert record['revision'] == REVISION
            assert record['path'] in value['source_records']
            assert record['sha256'] == value['source_records'][record['path']]['sha256']
    return by_id


def negative_controls(value, original):
    # I exercise false readiness and lost-scope errors, without changing acceptance inputs.
    mutants = []
    x=copy.deepcopy(value);x['entries'].pop();mutants.append(x)
    x=copy.deepcopy(value);next(r for r in x['entries'] if r['id']=='10672')['required']=True;mutants.append(x)
    x=copy.deepcopy(value);next(r for r in x['entries'] if r['id']=='NANOISA-NANOLANG-C-001')['current_state']='recorded_complete';mutants.append(x)
    x=copy.deepcopy(value);x['milestones'][0]['depends_on']=['M7'];mutants.append(x)
    x=copy.deepcopy(value);x['release_ready']=True;mutants.append(x)
    for mutant in mutants:
        try:
            check_inventory(mutant, original)
        except AssertionError:
            continue
        raise AssertionError('I accepted a changed inventory control.')
    return len(mutants)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--archive',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    root=args.archive
    raw=(root/'manifest.json').read_bytes()
    assert sha(raw)==MANIFEST_SHA256
    manifest=json.loads(raw)
    expected={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['manifest.json','verify.py']}
    assert set(manifest['files'])==expected
    for name, metadata in manifest['files'].items():
        path=Path(name)
        assert not path.is_absolute() and '..' not in path.parts
        data=(root/path).read_bytes()
        assert len(data)==metadata['bytes'] and sha(data)==metadata['sha256'],name
    value=json.loads((root/'inventory.json').read_text())
    def git(path):
        return subprocess.check_output(['git','show',REVISION+':'+path],cwd=args.repo)
    scope=git('docs/RELEASE_5.1_SCOPE.md')
    original=scope_rows(scope.decode())
    rows=check_inventory(value,original)
    for name,metadata in value['source_records'].items():
        data=git(name)
        assert len(data)==metadata['bytes'] and sha(data)==metadata['sha256'],name
    for name in ['RELEASE_5.1_SCOPE.md','RELEASE_5.1_STATUS.md','ROADMAP.md']:
        assert gzip.decompress((root/'snapshots'/(name+'.gz')).read_bytes())==git('docs/'+name)
    observations=json.loads((root/'source-observations.json').read_text())
    for observation in observations:
        data=git(observation['path']);lines=data.decode().splitlines();at=observation['line']-1
        assert sha(data)==observation['source_sha256']
        assert observation['needle'] in lines[at] and lines[at:at+len(observation['lines'])]==observation['lines']
    components=subprocess.check_output(['git','ls-tree','-r','--name-only',REVISION,'src_nano/nvm2c'],cwd=args.repo,text=True).splitlines()
    assert len(components)==65 and all(name.endswith('.nano') for name in components)
    issue_list=json.loads((root/'snapshots/open-issues.json').read_text())
    pr_list=json.loads((root/'snapshots/open-prs.json').read_text())
    assert len(issue_list)==138 and len({r['number'] for r in issue_list})==138
    assert len(pr_list)==19 and len({r['number'] for r in pr_list})==19
    details={int(p.stem):json.loads(p.read_text()) for p in (root/'snapshots/issues').glob('*.json')}
    all_issues={r['number'] for r in issue_list}|set(details)
    assert all(set(row['issues'])<=all_issues for row in rows.values())
    assert all(details[n]['state']=='OPEN' for n in [976,1142,1039,1252,1253])
    assert details[1275]['state']=='CLOSED'
    for number in [22,74]:
        assert json.loads((root/'snapshots'/f'literate-ai-{number}.json').read_text())['state']=='OPEN'
    index=json.loads((root/'github-scope-index.json').read_text())
    assert len(index)==157 and len({(r['kind'],r['number']) for r in index})==157
    assert {r['number'] for r in index if r['kind']=='issue' and r['classification']=='explicit_non_gate'}=={1089,1195}
    assert not any(r['classification']=='needs_linked_scope_review' for r in index)
    for row in index:
        assert set(row.get('required_entries',[]))<=set(rows)
    assert collections.Counter((r['kind'],r['classification']) for r in index)==collections.Counter({('issue','explicit_5.1_or_parent'):124,('issue','linked_required_dependency'):12,('issue','explicit_non_gate'):2,('pr','explicit_5.1_or_parent'):19})
    ci=json.loads((root/'snapshots/integration-ci.json').read_text())
    assert ci['headSha']==REVISION and ci['databaseId']==46156089538
    assert (ci['status'],ci['conclusion'])==('completed','failure')
    assert collections.Counter(j['conclusion'] for j in ci['jobs'])=={'success':3,'failure':1}
    failed=next(j for j in ci['jobs'] if j['conclusion']=='failure')
    assert failed['databaseId']==141012945848 and 'ubuntu-latest, bootstrap' in failed['name']
    assert [s['name'] for s in failed['steps'] if s['conclusion']=='failure']==['Execute the original native compiler and emitter suites']
    log=gzip.decompress((root/'snapshots/integration-failed.log.gz').read_bytes()).decode()
    assert 'subprocess.TimeoutExpired:' in log and 'selfhost_shadow_emitter.nano' in log
    assert 'timed out after 300 seconds' in log and 'Ran 0 tests in 340.482s' in log
    assert re.search(r'Ran 36 tests in [0-9.]+s',log)
    artifacts=json.loads((root/'snapshots/integration-artifacts.json').read_text())['artifacts']
    artifact=next(r for r in artifacts if r['id']==15269218761)
    assert artifact['size_in_bytes']==139831720 and artifact['digest']=='sha256:7308524fd3b8f1ea76deedae8c8a524f7bf69bae880d019c43b7d538b3caf547'
    assert artifact['workflow_run']['head_sha']==REVISION
    # I preserve the distinction between API/log retention and independent ZIP acceptance.
    assert not any(p.suffix=='.zip' for p in root.rglob('*'))
    ref=json.loads((root/'snapshots/integration-ref.json').read_text())
    assert ref['object']['sha']==REVISION
    checks=json.loads((root/'snapshots/pr-checks.json').read_text())
    assert collections.Counter(r['bucket'] for r in checks)=={'pass':7,'fail':1,'skipping':1}
    assert next(p for p in pr_list if p['number']==1168)['isDraft'] is True
    assert next(p for p in pr_list if p['number']==1168)['headRefOid']==REVISION
    plan=json.loads((root/'execution-milestones.json').read_text())
    assert plan['scope_changes_approved'] is False and plan['qualification_budgets_changed'] is False
    exits={r['id']:r for r in plan['milestones']}
    assert len(exits)==len(plan['milestones'])==22
    assert set(r['parent'] for r in exits.values())=={'M1','M2','M3','M4','M5','M6','M7'}
    visited,active=set(),set()
    def visit_exit(identity):
        assert identity not in active
        if identity in visited:return
        row=exits[identity];active.add(identity)
        assert row['status']=='proposed' and row['approved_scope_change'] is False
        assert row['exit'] and row['issues'] and set(row['issues'])<=all_issues
        assert set(row['depends_on'])<=set(exits)
        for parent in row['depends_on']:visit_exit(parent)
        active.remove(identity);visited.add(identity)
    for identity in exits:visit_exit(identity)
    restart=json.loads((root/'restart.json').read_text())
    assert restart['source_revision']==REVISION and restart['audit_issue']==1276
    assert restart['product_jobs_started_by_audit']==[] and restart['worker_reservation'] is None
    assert restart['foreign_ownership']==dict(issue=1252,file='src/module_builder.c',owner='Puck')
    assert restart['latest_original_run']['conclusion']=='failure'
    main_ref=json.loads((root/'snapshots/main-ref.json').read_text())
    result=subprocess.run(['git','merge-base','--is-ancestor',REVISION,main_ref['object']['sha']],cwd=args.repo)
    assert result.returncode==1
    controls=negative_controls(value,original)
    print(json.dumps(dict(headline=69,required=55,current_states=STATES,milestones=8,proposed_execution_exits=22,source_records=len(value['source_records']),negative_controls_refused=controls,release_ready=False,scope_changed=False,product_executions=0),sort_keys=True))


if __name__=='__main__':
    main()
