"""I retain the current original Darwin failure with the frozen assertions."""
import argparse
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    assert metadata['id'] == 15677797485 and metadata['size_in_bytes'] == 73616968
    assert metadata['digest'] == 'sha256:cd71ff108c139e9101152508b7cc17c13fa710889af75ebccb7bd578a326876f'
    assert args.archive.stat().st_size == metadata['size_in_bytes']
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == metadata['digest'][7:]
    path = 'docs/evidence/short-record-names-1298-20261202/read-darwin-original-failure.py'
    source = subprocess.check_output(['git', 'show', 'b487ea329a1022c6c902b77a2767b9dc607edbe5:' + path], cwd=args.repo)
    replacements = {
        '1154eb21e70f6af78114aca5b7d5002bb1eac83d': 'bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4',
        '46965850616': '47013148082', '143766487969': '143935866518',
        '15657746393': '15677797485',
    }
    text = source.decode()
    for old, new in replacements.items():
        assert old in text
        text = text.replace(old, new)
    tree = ast.parse(text)
    assertions = sum(isinstance(n, ast.Assert) for n in ast.walk(tree))
    saved = sys.argv
    try:
        sys.argv = ['read-darwin-original-failure.py', str(args.archive), str(args.metadata),
                    str(args.job), '--repository', str(args.repo.resolve())]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(tree, 'read-darwin-original-failure.py', 'exec'), {'__name__': '__main__'})
    finally:
        sys.argv = saved
    report = json.loads(output.getvalue())
    assert report['original_emitter_gate_passed'] is False and report['emitter_methods_run'] == 0
    report.update(legacy_sha256=hashlib.sha256(source).hexdigest(), legacy_assertions_retained=assertions,
                  identity_substitutions=replacements)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('run', 'job', 'artifact', 'bootstrap_steps',
        'native_methods_passed', 'emitter_methods_run', 'diagnostic_shadows_completed')}))


if __name__ == '__main__':
    main()
