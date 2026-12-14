"""Unexecuted first-gate runner draft; consumes already emitted C only.

This is not registered as a passing/permanent gate. Building the owning-TU
emitter and running this script require the coordinator's disk-health release.
Each raw guest and each test-owned companion is reported independently.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess


SYNTHETIC = {
    'initializer-is-entry': 2, 'halt-return-reset': 0,
    'initializer-halt-order': 42, 'call-aggregate-halt': 0,
    'tail-aggregate-halt': 0, 'none-helper-global': 1,
    'u8-call': 231, 'u8-tail': 231, 'retained-old-alias': 42,
}
REJECTIONS = ('null', 'busy', 'root', 'depth', 'handlers', 'head',
              'floor', 'unwind', 'enter')
SANITIZER = (b'AddressSanitizer', b'UndefinedBehaviorSanitizer',
             b'runtime error:', b'LeakSanitizer')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--cc', required=True, help='explicit qualified compiler')
    parser.add_argument('--mode', choices=('originals', 'synthetic'), required=True)
    args = parser.parse_args()
    directory = args.directory.resolve()
    cc = shlex.split(args.cc)
    env = dict(os.environ)
    env['ASAN_OPTIONS'] = 'detect_leaks=0:abort_on_error=1'
    env['UBSAN_OPTIONS'] = 'halt_on_error=1:print_stacktrace=1'
    records = []

    def command(label, argv, expected=0, rejection=False):
        result = subprocess.run(argv, cwd=directory, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=180)
        (directory / (label + '.stdout')).write_bytes(result.stdout)
        (directory / (label + '.stderr')).write_bytes(result.stderr)
        record = dict(label=label, argv=argv, expected=expected,
                      actual=result.returncode)
        records.append(record)
        (directory / 'execution-draft-status.json').write_text(
            json.dumps(records, indent=2) + '\n')
        assert result.returncode == expected, record
        assert not any(s in result.stderr for s in SANITIZER), record
        if rejection:
            assert b'I stopped at a native invariant in nunion_invoke' in result.stderr
            assert result.stderr.endswith(b'pre-effect state preserved\n')
        else:
            assert not result.stderr, record
        print(json.dumps(record), flush=True)

    def build(source, label, optimization):
        executable = directory / label
        command(label + '-compile', cc + ['-std=c11', '-g', '-O' + optimization,
                '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                str(source), '-lm', '-o', str(executable)])
        return executable

    cases = ({'original-' + str(i): 0 for i in range(6)}
             if args.mode == 'originals' else SYNTHETIC)
    for name, expected in cases.items():
        source = directory / (name + '.c')
        text = source.read_text()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        needle = 'if (debt >= nmap_collection_budget) nmap_collect();'
        assert text.count(needle) == 1, name
        forced = directory / (name + '-force.c')
        forced.write_text(text.replace(needle, '(void)debt; nmap_collect();'))
        for optimization in ('0', '2'):
            for variant, actual_source in (('raw', source), ('forced', forced)):
                label = name + '-' + variant + '-O' + optimization
                executable = build(actual_source, label, optimization)
                command(label + '-guest', [str(executable)], expected)
                if args.mode == 'synthetic':
                    for suffix in ('-probe', '-reject-probe'):
                        companion = directory / (name + suffix + '.c')
                        if not companion.exists():
                            assert suffix == '-reject-probe', name
                            continue
                        companion_text = companion.read_text()
                        include = '#include "' + name + '.c"'
                        assert companion_text.count(include) == 1
                        derived = directory / (label + suffix + '.c')
                        derived.write_text(companion_text.replace(
                            include, '#include "' + actual_source.name + '"'))
                        probe = build(derived, label + suffix, optimization)
                        if suffix == '-probe':
                            command(label + suffix + '-run', [str(probe)])
                        else:
                            for case in REJECTIONS:
                                command(label + suffix + '-' + case,
                                        [str(probe), case], 86, rejection=True)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


if __name__ == '__main__':
    main()
