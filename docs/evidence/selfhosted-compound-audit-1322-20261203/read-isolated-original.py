"""I retain every frozen platform assertion on my isolated correctness source."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PRODUCT = '966cbd14d56e1cc74498427a3415103976a1a93c'
RUN = 47031216066
JOBS = {'linux-cache': 143996257921, 'linux-bootstrap': 143996258307,
        'darwin-cache': 143996258330, 'darwin-bootstrap': 143996258270}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', required=True, choices=JOBS)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    path = 'docs/evidence/packed-record-copy-1298-20261203/read-original-platform.py'
    source = subprocess.check_output(['git', 'show', PRODUCT + ':' + path], cwd=args.repo)
    scope = {'__name__': 'frozen_platform_reader'}
    exec(compile(source, path, 'exec'), scope)
    scope['HEAD'] = PRODUCT
    scope['RUN'] = RUN
    profiles = scope['PROFILES']
    scope['PROFILES'] = {name: (*row[:2], JOBS[name], *row[3:]) for name, row in profiles.items()}
    report = scope['read'](args)
    report.update(platform_reader_revision=PRODUCT, platform_reader_path=path,
                  platform_reader_sha256=hashlib.sha256(source).hexdigest())
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in
        ('cohort', 'run', 'job', 'artifact', 'legacy_assertions_retained')}))


if __name__ == '__main__':
    main()
