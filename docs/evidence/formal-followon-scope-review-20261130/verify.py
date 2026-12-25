#!/usr/bin/env python3
"""I replay only my approved formal-backlog disposition, never release acceptance."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise SystemExit("I require assertions for this evidence replay.")
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO / 'skills'))
from releasing.lib.scope import blockers


def main():
    raw = (REPO / 'docs/RELEASE_DELIVERY_PLAN.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '989aa8288e7a78ee733a2ef0e355e0b8228e3ef0c5d4a3d925703f5d5bac251f'
    plan = json.loads(raw)
    supplement = json.loads((REPO / 'docs/RELEASE_SCOPE_SUPPLEMENT.json').read_bytes())
    decision = json.loads((ROOT / 'owner-decision.json').read_bytes())
    assert supplement['approval'] == decision
    assert decision['approved'] is True
    assert decision['owner_message'] == 'Future formal backlog (Recommended)'
    assert decision['issue_numbers'] == [1286, 1287]
    items = [json.loads((ROOT / f'issue-{n}.json').read_bytes()) for n in decision['issue_numbers']]
    assert not blockers(items, [], '5.1.0', plan, plan['repository'], supplement, hashlib.sha256(raw).hexdigest())
    assert {r['number'] for r in blockers(items, [], '5.1.0', plan, plan['repository'])} == {1286, 1287}
    # I keep the 26 current-baseline methods byte-for-byte in the parsed AST.
    path = 'tests/test_release_gates.py'
    baseline = subprocess.check_output(['git', 'show', 'ba3309aa87a8ae7ba6815e8b4049e7a3553ca25f:' + path], cwd=REPO)
    def methods(source):
        tree = ast.parse(source)
        return {(c.name, f.name): ast.dump(f, include_attributes=False)
                for c in tree.body if isinstance(c, ast.ClassDef)
                for f in c.body if isinstance(f, ast.FunctionDef) and f.name.startswith('test_')}
    before, after = methods(baseline), methods((REPO / path).read_bytes())
    assert len(before) == 26 and len(after) == 34
    assert all(after.get(k) == v for k, v in before.items())
    log = (ROOT / 'release-gates.log').read_text()
    assert 'Ran 34 tests' in log and log.rstrip().endswith('OK')
    assert '1286' in (ROOT / 'historical-live.stderr').read_text()
    current = (ROOT / 'current-scope.stdout').read_text()
    assert 'issue #1286:' not in current and 'issue #1287:' not in current
    assert all(f'issue #{n}:' in current for n in [1252, 1280, 1289])
    review = json.loads((ROOT / 'claude-implementation.json').read_bytes())
    assert review['is_error'] is False and 'no blocking findings' in review['result']
    print(json.dumps(dict(formal_backlog=[1286, 1287], primary_allocation_changed=False,
                         original_methods_preserved=len(before), total_methods=len(after),
                         historical_live_passed=False, release_ready=False), sort_keys=True))


if __name__ == '__main__':
    main()
