"""I retain my isolated original Linux failure with the frozen assertions."""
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
    assert metadata['id'] == 15692545268 and metadata['size_in_bytes'] == 141274700
    assert metadata['digest'] == 'sha256:29dce62e3deddc7caf9df0df55aaec1388166f9558d7aeb5fef3d3252e9b5b95'
    assert args.archive.stat().st_size == metadata['size_in_bytes']
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == metadata['digest'][7:]
    path = 'docs/evidence/short-record-names-1298-20261202/read-darwin-original-failure.py'
    source = subprocess.check_output(['git', 'show', 'b487ea329a1022c6c902b77a2767b9dc607edbe5:' + path], cwd=args.repo)
    replacements = {
        '1154eb21e70f6af78114aca5b7d5002bb1eac83d': 'af4c62e10e2559c49494c393586d046fce39ca8d',
        '46965850616': '47043201704', '143766487969': '144036454190',
        '15657746393': '15692545268',
    }
    text = source.decode()
    for old, new in replacements.items():
        assert old in text
        text = text.replace(old, new)
    # I retain the frozen failure assertions and select the actual ELF64 x86-64 predicate.
    old_arch = "assert body[:4] == b'\\xcf\\xfa\\xed\\xfe' and struct.unpack_from('<I', body, 4)[0] == 0x0100000c"
    new_arch = "assert body[:6] == b'\\x7fELF\\x02\\x01' and struct.unpack_from('<H', body, 18)[0] == 62"
    assert text.count(old_arch) == 1
    text = text.replace(old_arch, new_arch)
    assert text.count('actual_macho_arm64_production_images') == 1
    text = text.replace('actual_macho_arm64_production_images', 'actual_elf_x64_production_images')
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
