"""I restore my parent selector without changing existing workflow behavior."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    name = '.github/workflows/packed-record-copy.yml'
    original = subprocess.check_output(['git', 'show', 'f9d29577e9b62bf3cd892abc77faa3b0c3d39e8e:' + name], cwd=args.repo)
    changed = (args.repo / name).read_bytes()
    old_line = b'    branches: [fix/5.1-sdk-memcpy-1332-20261203]'
    new_line = b'    branches: [work/5.1-current-packed-copy-1298-20261203, fix/5.1-sdk-memcpy-1332-20261203]'
    assert original.count(old_line) == changed.count(new_line) == 1
    assert changed.replace(new_line, old_line, 1) == original
    before = yaml.load(original, Loader=yaml.BaseLoader)
    after = yaml.load(changed, Loader=yaml.BaseLoader)
    parent = 'work/5.1-current-packed-copy-1298-20261203'
    fixture = 'fix/5.1-sdk-memcpy-1332-20261203'
    assert before['on']['push']['branches'] == [fixture]
    assert after['on']['push']['branches'] == [parent, fixture]
    normalized = copy.deepcopy(after)
    normalized['on']['push']['branches'] = [fixture]
    assert normalized == before
    assert 'workflow_dispatch' in after['on']
    paths = after['on']['push']['paths']
    assert all(not any(c in name for c in '*?[]!') for name in paths)
    checks = []
    for branch in (parent, fixture, 'main', 'work/unrelated'):
        for path in [*paths, 'README.md', 'docs/ROADMAP.md', 'src/unrelated.c']:
            matches = branch in after['on']['push']['branches'] and path in paths
            assert matches == (branch in (parent, fixture) and path in paths)
            checks.append(dict(branch=branch, path=path, schedules_component=matches))
    args.out.write_text(json.dumps(dict(workflow_sha256=hashlib.sha256(changed).hexdigest(),
        original='f9d29577e9b62bf3cd892abc77faa3b0c3d39e8e', only_parent_selector_added=True,
        all_other_workflow_bytes_unchanged=True, cases=checks, native_execution=False,
        accepted_exact_head_component=False, accepted_release=False), indent=2) + '\n')
    print(f'I check {len(checks)} branch/path combinations and preserve every other workflow byte.')


if __name__ == '__main__':
    main()
