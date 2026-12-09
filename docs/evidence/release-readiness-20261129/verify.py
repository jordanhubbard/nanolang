#!/usr/bin/env python3
"""I replay superseded-component comparisons against retained Git history."""
import hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PINS={'component-pr-review.json': 'fd3530fee73e11c0d94766a9ea6d4ae405bfbc367812ca41f10f44febddfaa7b', 'closures.json': '91d977b3626062569c76364dbee278fd31f3674aee71a8233c458f7e6d70d73c'}
for name,digest in PINS.items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
report=json.loads((HERE/'component-pr-review.json').read_text())
closed=json.loads((HERE/'closures.json').read_text())
assert report['canonical_head']=='061d72fa4fc8eeba116a430e8dc2b46983ed45fd'
assert report['qualified_stack']=='ddd3b5a4ff35678d1906c07c08fc6bbc39b041de'
assert report['source_recovery']=='099e8db9af1cd5baddecf3b0e531c4a5c837830f'
assert report['canonical_pr']==1168 and report['release_acceptance_claimed']is False and report['issue_closures']==[]
git=lambda *args:subprocess.check_output(['git',*args],cwd=ROOT)
assert {r['number']for r in report['reviewed']}=={1271,1272,1274}
expected={1271:7,1272:4,1274:4}
for row in report['reviewed']:
    assert len(row['source_and_test_blobs'])==expected[row['number']]
    for source in row['source_and_test_blobs']:
        path=source['path'];assert path.startswith(('src/','tests/'))
        qualified=git('rev-parse',report['qualified_stack']+':'+path).decode().strip()
        canonical=git('rev-parse',report['canonical_head']+':'+path).decode().strip()
        assert qualified==canonical==source['qualified_stack_blob']==source['canonical_blob']
    actual=next(r for r in closed if r['number']==row['number'])
    assert actual['state']=='CLOSED'and actual['headRefOid']==row['head']==actual['preserved_remote_head']
    assert actual['closedAt'] and actual['annotation']['body'].startswith('Stale for release v5.1.0: closing because')
    assert 'Reopen or reference https://github.com/jordanhubbard/nanolang/pull/1168'in actual['annotation']['body']
    assert '#1252'in actual['annotation']['body']and 'remain tracked'in actual['annotation']['body']
def recipe(text,target):
    out=[];active=False
    for line in text.splitlines(keepends=True):
        if re.match(re.escape(target)+r'\s*:',line):active=True;out.append(line);continue
        if active:
            if line.startswith(('\t',' '))or not line.strip():out.append(line)
            else:break
    return ''.join(out).rstrip()
a=git('show',report['qualified_stack']+':Makefile.gnu').decode()
c=git('show',report['canonical_head']+':Makefile.gnu').decode()
for target,row in report['original_make_recipes_preserved'].items():
    assert recipe(a,target)==recipe(c,target)==row['recipe']
    assert hashlib.sha256(row['recipe'].encode()).hexdigest()==row['sha256']
workflow=git('show',report['canonical_head']+':.github/workflows/c-repair-original-gates.yml')
assert hashlib.sha256(workflow).hexdigest()==report['canonical_original_c_gate_sha256']
assert all(target.encode()in workflow for target in report['original_make_recipes_preserved'])
changed=git('diff','--name-only',report['qualified_stack'],report['canonical_head'],'--','src').decode().splitlines()
assert changed==report['all_c_source_difference_from_qualified_stack']==['src/nanovirt/codegen.c']
print('I verify15 exact source/test blob matches,three original recipes and three annotated superseded PR closures. I claim no new test,platform,sanitizer or release acceptance.')
