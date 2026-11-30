#!/usr/bin/env python3
"""I verify my retained release-control repair without publishing anything."""
import argparse
import ast
import hashlib
import gzip
import json
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--check-current-source',action='store_true');args=parser.parse_args()
here=Path(__file__).resolve().parent;root=here.parents[2]
sha=lambda raw:hashlib.sha256(raw).hexdigest()
raw=(here/'manifest.json').read_bytes();assert sha(raw)=='82ee10f026329f95e7441fb50ad236dd5bdd34fd728b893ec6373a9bd2e41cf9'
m=json.loads(raw);assert m['qualification']is False and m['whole_release']is False
for name,row in m['files'].items():
    assert not Path(name).is_absolute()and '..'not in Path(name).parts
    raw=(here/name).read_bytes();assert len(raw)==row['bytes']and sha(raw)==row['sha256']
    if args.check_current_source and name.startswith('source/')and name!='source/test_release_gates-predecessor.py':
        logical=name.removeprefix('source/')
        if 'uncompressed_sha256'in row:
            decoded=gzip.decompress(raw);assert len(decoded)==row['uncompressed_bytes']and sha(decoded)==row['uncompressed_sha256']
            assert sha((root/logical.removesuffix('.gz')).read_bytes())==row['uncompressed_sha256']
        else:assert sha((root/logical).read_bytes())==row['sha256']
read=lambda name:(here/name).read_text()
assert 'missing release workflow step: gh issue list'in read('release-workflow-predecessor.stderr')
assert 'FileNotFoundError'in read('release-gates.stderr')
assert "'v5.1.0' not found"in read('release-gates-complete-inputs.stderr')
assert 'FileNotFoundError'in read('release-gates-version-reference.stderr')
final=read('release-gates-accepted.stderr')
assert 'Ran 6 tests'in final and 'Ran 17 tests'in final and 'Ran 41 tests'in final
assert 'FAILED'not in final and 'OK (skipped=1)'in final
assert read('release-gates-accepted.stdout').strip()=='release workflow checks passed'
mutations=json.loads(read('release-scope-mutations.json'))
assert [r['name']for r in mutations]==['original-inline-check-baseline','lower-query-limit','omit-pr-query','query-closed-work']
assert all(r['exit_code']==1 for r in mutations)
assert all(r['caught_by_complete_query_assertion']for r in mutations[1:])
for row in mutations[1:]:assert 'AssertionError'in read(row['name']+'.stderr')
def methods(source):
    return{c.name+'.'+f.name:ast.dump(f,include_attributes=False)for c in ast.parse(source).body if isinstance(c,ast.ClassDef)for f in c.body if isinstance(f,ast.FunctionDef)and f.name.startswith('test_')}
old=methods(read('source/test_release_gates-predecessor.py'));new=methods(read('source/tests/test_release_gates.py'))
assert all(new[k]==v for k,v in old.items())
assert set(new)-set(old)=={'ApprovedDeliveryScopeTest.test_delegated_shell_queries_complete_open_issues_and_prs'}
oldlines=read('release-workflow-predecessor.sh').splitlines();newlines=read('source/tests/test_release_workflow.sh').splitlines()
removed=[line for line in oldlines if line.startswith(('require_line ','reject_line '))and line not in newlines]
assert removed==['require_line \'gh issue list --repo "$repo" --state open\'','require_line \'gh pr list --repo "$repo" --state open\'']
assert 'python3 -m unittest tests.test_release_gates.ApprovedDeliveryScopeTest'in newlines
assert json.loads(read('preservation.json'))['real_publication_executed']is False
print('I verify the original release-control refusal,the registered6/17/41 checks,the existing authoring skip,unchanged original Python test methods and three caught query mutations. No release was published.')
