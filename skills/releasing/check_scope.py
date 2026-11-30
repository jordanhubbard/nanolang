#!/usr/bin/env python3
"""I query complete release work and honor only approved, matching dispositions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from releasing.lib.scope import blockers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--supplement', type=Path,
                        help='I otherwise load RELEASE_SCOPE_SUPPLEMENT.json beside the base plan when present.')
    args = parser.parse_args()
    try:
        plan_raw = args.plan.read_bytes()
        plan = json.loads(plan_raw)
        supplement_path = args.supplement or args.plan.with_name('RELEASE_SCOPE_SUPPLEMENT.json')
        supplement = (json.loads(supplement_path.read_bytes())
                      if args.supplement or supplement_path.exists() else None)
        rows = []
        for command in ('issue', 'pr'):
            result = subprocess.run(
                ['gh', command, 'list', '--repo', args.repo, '--state', 'open', '--limit', '1000',
                 '--json', 'number,title,body,url,labels,milestone'],
                check=True, capture_output=True, text=True,
            )
            rows.append(json.loads(result.stdout))
        found = blockers(rows[0], rows[1], args.version, plan, args.repo,
                         supplement, hashlib.sha256(plan_raw).hexdigest())
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f'I could not verify release scope: {error}', file=sys.stderr)
        return 2
    for item in found:
        print(f"{item['kind']} #{item['number']}: {item['title']}\n{item['url']}\n{item['reason']}")
    return 1 if found else 0


if __name__ == '__main__':
    raise SystemExit(main())
