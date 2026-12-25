"""I verify the approved delivery allocation and tracking without product execution."""
import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

BASE='c3970b435df6e9bfa4ff8aa252fc4b7c464b1c32'
MARKER='<!-- approved-delivery-split-20261128 -->'
DELIVERIES={'v5.1.0':33,'v5.2.0':20,'v5.3.0':1,'Native lifecycle infrastructure':1}
MANIFEST_SHA256='409586514d0a2c4894ce9f5ebfefeb37ba3ac21cb3a28014725e4596e58db9ca'
NUMBERS={'v5.1.0':3,'v5.2.0':4,'v5.3.0':5,'Native lifecycle infrastructure':6}
OPTIONAL={'10661','10663','10664','10670','10671','10672','10673','10674'}
DEFERRED={'9567','9568','9569','9570','10676'}
MUST_STAY={976,1277,1279,1280,1252,1253,1262,1265,1053,1055,1179,1197,1199,978,979,980,981,985,986,987,1081}


def sha(data):return hashlib.sha256(data).hexdigest()


def check_plan(plan,audit):
    assert plan['schema']==1 and plan['source_revision']==BASE
    assert plan['approval']['approved'] is True
    assert plan['approval']['owner_message']=='I agree with the suggestions'
    assert plan['scope_changed'] is True and plan['release_ready'] is False
    assert plan['release_scope_gate_changed'] is True and plan['scope_regression_tests_added'] is True
    for name in ['product_code_changed','test_selections_changed','assertions_changed','timeouts_changed','ruleset_changed']:
        assert plan[name] is False
    rows=plan['entries'];by_id={r['id']:r for r in rows};old={r['id']:r for r in audit['entries']}
    assert len(rows)==len(by_id)==69 and set(by_id)==set(old)
    assert {r['id'] for r in rows if r['required']}=={r['id'] for r in old.values() if r['required']}
    assert {r['id'] for r in rows if r['classification']=='optional'}==OPTIONAL
    assert {r['id'] for r in rows if r['classification']=='deferred'}==DEFERRED
    assert {r['id'] for r in rows if r['classification']=='obsolete'}=={'10656'}
    for r in rows:
        source=old[r['id']]
        for name in ['requirement','classification','required','milestone','issues','current_state']:
            assert r[name]==source[name]
        assert r['completed_by_scope_change'] is False and r['shipped_5_1_correctness_waived'] is False
        if r['required']:
            expected='v5.1.0' if r['milestone'] in ['B0','M1','M7'] else 'v5.2.0' if r['milestone'] in ['M2','M3','M4'] else 'v5.3.0' if r['milestone']=='M5' else 'Native lifecycle infrastructure'
            assert r['delivery']==expected and r['milestone_number']==NUMBERS[expected] and r['primary_gate'] is True
        else:
            assert r['delivery']==r['classification'] and r['milestone_number'] is None and r['primary_gate'] is False
    assert dict(collections.Counter(r['delivery'] for r in rows if r['required']))==DELIVERIES
    assert plan['counts']==dict(historical_headline=69,required_program_commitments=55,primary_by_delivery=DELIVERIES,optional=8,deferred=5,obsolete=1)
    assignments={(a['kind'],a['number']):a for a in plan['github_assignments']}
    assert len(assignments)==len(plan['github_assignments'])==161
    for a in assignments.values():
        assert a['state_changed'] is False
        assert a['milestone_number']==NUMBERS.get(a['delivery'])
    for n in MUST_STAY:assert assignments[('issue',n)]['delivery']=='v5.1.0'
    for n in [1143,1144,1168]:assert assignments[('pr',n)]['delivery']=='v5.1.0'
    assert {n for (k,n),a in assignments.items() if k=='issue' and a['delivery']=='v5.2.0'}=={990,998,999,1001,1278}
    assert {n for (k,n),a in assignments.items() if k=='issue' and a['delivery']=='v5.3.0'}=={1142}
    assert {n for (k,n),a in assignments.items() if k=='issue' and a['delivery']=='Native lifecycle infrastructure'}=={1039,1041,1042,1043,1044,1054,1056}
    assert {n for (k,n),a in assignments.items() if k=='pr' and a['delivery']=='Native lifecycle infrastructure'}=={1040,1052}
    assert {n for (k,n),a in assignments.items() if a['delivery'] is None}=={1089,1195}
    exits={r['id']:r for r in plan['execution_milestones']};assert len(exits)==22
    visited,active=set(),set()
    def visit(identity):
        assert identity not in active
        if identity in visited:return
        row=exits[identity];assert row['status']=='approved-plan' and row['approved_scope_change'] is True and row['completion_claimed'] is False
        assert row['delivery'] in DELIVERIES and row['exit']
        assert set(row['depends_on'])<=set(exits);active.add(identity)
        for parent in row['depends_on']:visit(parent)
        active.remove(identity);visited.add(identity)
    for identity in exits:visit(identity)
    def ancestors(identity):
        result=set()
        for parent in exits[identity]['depends_on']:result|={parent}|ancestors(parent)
        return result
    assert exits['M7.1']['depends_on']==['M1.3']
    assert not (ancestors('M7.2') & {'T1','T2','T3','T4','T5','L1','L2','L3'})
    assert plan['final_gate_template_reapplies_to']==['v5.1.0','v5.2.0','v5.3.0']
    assert plan['restart']['foreign_owner']==dict(issue=1252,file='src/module_builder.c',owner='Puck')
    assert plan['restart']['owned_product_jobs_started']==[]
    return assignments


def check_remote(plan,issues,prs,milestones):
    assignments={(a['kind'],a['number']):a for a in plan['github_assignments']}
    actual={('issue',r['number']):r for r in issues}
    actual.update({('pr',r['number']):r for r in prs})
    assert set(assignments)<=set(actual)
    by_num={m['number']:m for m in milestones}
    for expected in plan['milestones']:
        found=by_num[expected['number']]
        assert found['title']==expected['title'] and found['description']==expected['description'] and found['state']=='open'
    for key,a in assignments.items():
        found=actual[key]
        if a['delivery'] is None:continue
        assert (found.get('milestone') or {}).get('number')==a['milestone_number'],key
        assert (found.get('milestone') or {}).get('title')==a['delivery'],key
        if a['update_current_disposition']:
            assert found['body'].startswith(MARKER),key
            assert '**Current delivery: '+a['delivery']+'**' in found['body'],key
        if a['delivery']!='v5.1.0':
            assert not any(x['name'].startswith(('release/v5.1','release/5.1')) for x in found.get('labels',[])),key
    return actual


def refusal_controls(plan,audit):
    mutants=[]
    x=copy.deepcopy(plan);x['entries'].pop();mutants.append(x)
    x=copy.deepcopy(plan);next(r for r in x['entries'] if r['id']=='10672')['required']=True;mutants.append(x)
    x=copy.deepcopy(plan);next(r for r in x['entries'] if r['id']=='NANOISA-NANOLANG-C-001')['delivery']='v5.1.0';mutants.append(x)
    x=copy.deepcopy(plan);next(r for r in x['github_assignments'] if r['kind']=='issue' and r['number']==1252).update(delivery='v5.3.0',milestone_number=5);mutants.append(x)
    x=copy.deepcopy(plan);next(r for r in x['execution_milestones'] if r['id']=='M7.1')['depends_on']=['T5','L3'];mutants.append(x)
    x=copy.deepcopy(plan);x['timeouts_changed']=True;mutants.append(x)
    x=copy.deepcopy(plan);x['release_ready']=True;mutants.append(x)
    for x in mutants:
        try:check_plan(x,audit)
        except AssertionError:continue
        raise AssertionError('I accepted a changed allocation, current-product waiver or false readiness control.')
    return len(mutants)


def live_state(plan):
    def call(args):return json.loads(subprocess.check_output(['gh']+args))
    issues=call(['issue','list','--repo','jordanhubbard/nanolang','--state','open','--limit','1000','--json','number,title,body,milestone,labels,url'])
    prs=call(['pr','list','--repo','jordanhubbard/nanolang','--state','open','--limit','1000','--json','number,title,body,milestone,labels,url'])
    milestones=call(['api','repos/jordanhubbard/nanolang/milestones?state=all&per_page=100'])
    known={('issue',r['number']) for r in issues}|{('pr',r['number']) for r in prs}
    for a in plan['github_assignments']:
        if (a['kind'],a['number']) not in known:
            row=call(['api','repos/jordanhubbard/nanolang/issues/'+str(a['number'])]);(issues if a['kind']=='issue' else prs).append(row)
    return issues,prs,milestones


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--archive',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--live',action='store_true');args=p.parse_args();root=args.archive
    manifest_raw=(root/'manifest.json').read_bytes()
    assert sha(manifest_raw)==MANIFEST_SHA256
    manifest=json.loads(manifest_raw)
    assert manifest['schema']==1
    for name,record in manifest['files'].items():
        path=Path(name);assert not path.is_absolute() and '..' not in path.parts
        data=(root/path).read_bytes();assert len(data)==record['bytes'] and sha(data)==record['sha256'],name
    plan=json.loads((root/'approved-plan.json').read_text())
    canonical=root.parents[1]/'RELEASE_DELIVERY_PLAN.json'
    if canonical.exists():assert canonical.read_bytes()==(root/'approved-plan.json').read_bytes()
    audit=json.loads(subprocess.check_output(['git','show',BASE+':docs/evidence/release-reconciliation-20261128/inventory.json'],cwd=args.repo))
    assignments=check_plan(plan,audit)
    before=json.loads((root/'snapshots/issues-before.json').read_text())+[json.loads((root/'snapshots/new-future-parent.json').read_text()),json.loads((root/'snapshots/new-gate-issue.json').read_text()),json.loads((root/'snapshots/new-handoff-issue.json').read_text())]
    before_pr=json.loads((root/'snapshots/prs-before.json').read_text())
    originals={('issue',r['number']):r for r in before};originals.update({('pr',r['number']):r for r in before_pr})
    issues=json.loads((root/'snapshots/issues-after.json').read_text());prs=json.loads((root/'snapshots/prs-after.json').read_text());milestones=json.loads((root/'snapshots/milestones-after.json').read_text())
    actual=check_remote(plan,issues,prs,milestones)
    req=json.loads((root/'tracking-requests.json').read_text())['requests'];assert len(req)==153
    for r in req:
        assert set(r['patch'])<={'milestone','body','title','labels'}
        key=(r['kind'],r['number']);found=actual[key];source=originals[key]
        assert sha((source.get('body') or '').encode())==r['before_body_sha256']
        for field,expected in r['patch'].items():
            observed=(found.get('milestone') or {}).get('number') if field=='milestone' else [x['name'] for x in found.get('labels',[])] if field=='labels' else found.get(field)
            assert observed==expected,(key,field)
        if 'body' in r['patch']:assert found['body'].endswith(source.get('body') or '')
    for n in [1089,1195]:
        for field in ['title','body','milestone','labels']:assert actual[('issue',n)][field]==originals[('issue',n)][field]
    before_ms=json.loads((root/'snapshots/milestones-before.json').read_text())
    for old in before_ms:
        if old['number'] in {1,2}:
            new=next(r for r in milestones if r['number']==old['number'])
            for field in ['title','description','state','due_on']:assert new[field]==old[field]
    proof=json.loads((root/'product-inputs.json').read_text());assert proof['source_revision']==BASE
    assert proof['before']==proof['application_index']
    assert proof['product_worktree_diff']==[]
    assert proof['release_scope_gate_changed'] is True and proof['original_release_gate_ast_preserved'] is True
    assert (proof['original_release_gate_methods'],proof['added_release_scope_methods'])==(9,16)
    assert proof['test_selections_changed'] is False and proof['assertions_changed'] is False and proof['timeouts_changed'] is False and proof['ruleset_changed'] is False
    for name,expected in proof['before'].items():
        observed=subprocess.check_output(['git','rev-parse',BASE+':'+name],cwd=args.repo,text=True).strip();assert observed==expected
    assert subprocess.check_output(['git','show',BASE+':docs/evidence/release-reconciliation-20261128/manifest.json'],cwd=args.repo)==(root/'original-audit-manifest.json').read_bytes()
    validation=json.loads((root/'validation.json').read_text())
    assert validation['final_full_gate']==dict(methods=25,failures=0,errors=0)
    testlog=(root/'release-gates.stderr').read_text()
    assert 'Ran 25 tests' in testlog and testlog.rstrip().endswith('OK')
    old=json.loads((root/'old-vs-current-controls.json').read_text())
    assert (old['old_future_history']['exit'],old['current_future_history']['exit'])==(1,0)
    assert (old['old_query_failure']['exit'],old['current_query_failure']['exit'])==(0,1)
    # I replay the captured pure classifier, not whichever implementation a later checkout contains.
    import importlib.util
    spec=importlib.util.spec_from_file_location('captured_release_scope',root/'release-control-inputs/skills/releasing/lib/scope.py')
    captured=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(captured)
    blocked=captured.blockers(issues,prs,'5.1.0',plan,plan['repository'])
    expected={key for key,a in assignments.items() if a['delivery']=='v5.1.0'}
    assert {(r['kind'],r['number']) for r in blocked}==expected
    controls=refusal_controls(plan,audit)
    unknown=[]
    if args.live:
        li,lp,lm=live_state(plan);check_remote(plan,li,lp,lm)
        unknown=[(kind,r['number']) for kind,rows in [('issue',li),('pr',lp)] for r in rows if (kind,r['number']) not in assignments]
        assert not unknown,('I require release-scope review of newly opened/unregistered work.',unknown)
    print(json.dumps(dict(required=55,primary_by_delivery=DELIVERIES,optional=8,deferred=5,obsolete=1,tracking_items_verified=len(assignments),reviewed_patches=len(req),bounded_execution_exits=22,refusal_controls_passed=controls,live_checked=args.live,release_ready=False),sort_keys=True))


if __name__=='__main__':main()
