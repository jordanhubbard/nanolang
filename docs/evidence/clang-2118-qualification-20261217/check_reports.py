#!/usr/bin/env python3
"""I decode actual Ubuntu Clang 21.1.8 dry-run reports and execute the decoded argv.

Usage: check_reports.py CLANG CANDIDATE_PROBE PRODUCTION_PROBE OUT_DIR

I never execute report text through a shell. I require the candidate probe to
decode exactly one command matching shlex, the production probe to refuse the
same report, and the decoded command to produce bytes identical to the driver.
"""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

MODES = {'integrated': [], 'integrated-fpic': ['-fPIC'], 'integrated-debug': ['-g'],
         'external': ['-fno-integrated-as'], 'external-debug': ['-fno-integrated-as', '-g']}
SOURCE = '.text\n.globl f\nf: nop\nret\n'


def main():
    clang, candidate, production, out = sys.argv[1:]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    version = subprocess.run([clang, '--version'], capture_output=True, text=True, check=True).stdout
    if not version.startswith('Ubuntu clang version 21.1.8 (6ubuntu1)\n'):
        raise RuntimeError('I require the actual Ubuntu Clang 21.1.8 (6ubuntu1) driver.')
    record = {'clang': str(Path(clang).resolve()), 'clang_version': version,
              'candidate_probe_sha256': hashlib.sha256(Path(candidate).read_bytes()).hexdigest(),
              'production_probe_sha256': hashlib.sha256(Path(production).read_bytes()).hexdigest(),
              'modes': {}}
    with tempfile.TemporaryDirectory(prefix='nano clang2118 ') as tmp:
        work = Path(tmp)
        (work / 'unit.s').write_text(SOURCE)
        for mode, flags in MODES.items():
            base = [clang, *flags, '-c', '-x', 'assembler', 'unit.s']
            report = subprocess.run([*base, '-o', 'decoded object.o', '-###'], cwd=work,
                                    capture_output=True, text=True, check=True).stderr
            (out / f'{mode}.report').write_text(report)
            quoted = [line for line in report.splitlines() if line.lstrip().startswith('"')]
            expected = shlex.split(quoted[0]) if len(quoted) == 1 else None
            cand = subprocess.run([candidate, 'assembler-report', report], capture_output=True, text=True)
            prod = subprocess.run([production, 'assembler-report', report], capture_output=True, text=True)
            decoded = json.loads(cand.stdout) if cand.returncode == 0 else None
            identical = False
            if decoded:
                subprocess.run(decoded, cwd=work, check=True, timeout=60)
                subprocess.run([*base, '-o', 'driver.o'], cwd=work, check=True, timeout=60)
                identical = (work / 'decoded object.o').read_bytes() == (work / 'driver.o').read_bytes()
            entry = {'flags': flags, 'quoted_commands': len(quoted),
                     'candidate_returncode': cand.returncode, 'candidate_stderr': cand.stderr,
                     'production_returncode': prod.returncode, 'production_stderr': prod.stderr,
                     'decoded_argv': decoded, 'decoded_matches_shlex': decoded == expected,
                     'executed_object_identical_to_driver': identical}
            entry['passed'] = (len(quoted) == 1 and cand.returncode == 0 and not cand.stderr and
                               prod.returncode == 1 and decoded == expected and identical)
            record['modes'][mode] = entry
    record['passed'] = all(entry['passed'] for entry in record['modes'].values())
    (out / 'report-check.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({mode: entry['passed'] for mode, entry in record['modes'].items()}))
    return 0 if record['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
