#!/usr/bin/env python3
"""I retain the actual evaluator image before its unchanged recipe executes it."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    args = sys.argv[1:]
    if args and args[-1].strip() == './tests/test_eval':
        source = Path.cwd()/'tests/test_eval'
        output = Path(os.environ['NANO_PRIVATE_COPY_CAPTURE_ROOT'])
        output.mkdir(parents=True, exist_ok=True)
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        retained = output/'test_eval'
        shutil.copyfile(source, retained)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == before
        assert hashlib.sha256(retained.read_bytes()).hexdigest() == before
        report = {'schema': 1, 'source': str(source), 'retained': str(retained),
                  'sha256': before, 'bytes': retained.stat().st_size,
                  'shell_argv': args, 'delegated_shell': ['/usr/bin/env', 'bash'],
                  'captured_before_execution': True, 'release_accepted': False}
        temporary = output/'capture.json.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(output/'capture.json')
    # I preserve Makefile.gnu's /usr/bin/env bash and every .SHELLFLAGS argument.
    os.execv('/usr/bin/env', ['/usr/bin/env', 'bash', *args])


if __name__ == '__main__':
    main()
