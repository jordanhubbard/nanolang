"""I preserve my default native helper and strict validators without native execution."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'repo', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    path = args.repo / 'scripts/ci_darwin_emitter_cpu.py'
    before = subprocess.check_output(['git', 'show',
        'cedb7316514a662f69fe633bb317caa3fbff86bb:scripts/ci_darwin_emitter_cpu.py'], cwd=args.repo).decode()
    after = path.read_text()
    def function(source, name):
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
        return ast.get_source_segment(source, node)
    validators = ('cpu_identity_records', 'validate_body', 'validate', 'communicate_observed')
    assert all(function(before, n) == function(after, n) for n in validators)
    spec = importlib.util.spec_from_file_location('cpu_source_control', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    raw = args.archive.read_bytes()
    assert len(raw) == 83264152 and hashlib.sha256(raw).hexdigest() == '3ab66a47c7d1d525590e9268c5e5e9c3322c543f8725708ddd633ad2bdc39749'
    with zipfile.ZipFile(args.archive) as z:
        assert z.testzip() is None
        ordinary = module.observer_source(args.repo)
        assert ordinary.encode() == z.read('cpu-observer.c')
        statement = 'if (snapshot(output, pid, parent, &identity) < 0) { result = 2; break; }'
        assert ordinary.count(statement) == 1
        expected = ordinary.replace(statement, 'if (now_ns() - start < UINT64_C(9000000000) &&\n'
            '            snapshot(output, pid, parent, &identity) < 0) { result = 2; break; }')
        watch = '    int observed = observe(child, getpid(), blocked ? 100 : 1000, output, trigger[0]);'
        assert expected.count(watch) == 1
        expected = expected.replace(watch, '    uint64_t clocks[2] = {0};\n'
            '    bool marked = blocked ? transfer(marker[0], clocks, sizeof clocks, false) : false;\n' + watch)
        after = '    uint64_t clocks[2] = {0};\n    bool marked = transfer(marker[0], clocks, sizeof clocks, false);'
        assert expected.count(after) == 1
        expected = expected.replace(after, '    if (!blocked) marked = transfer(marker[0], clocks, sizeof clocks, false);')
        assert module.observer_source(args.repo, 9000) == expected
        passed = ordinary[ordinary.index('    bool passed = '):ordinary.index('    fprintf(output, "{\\\"event\\\":\\\"control')]
        assert passed in expected
        assert expected.count('NOTE_EXIT') == ordinary.count('NOTE_EXIT')
        refused = []
        for value in (0, -1, 60001, 9.0, True):
            try:
                module.observer_source(args.repo, value)
            except AssertionError:
                refused.append(value)
            else:
                raise AssertionError(value)
        result = json.loads(z.read('result.json'))
        child = json.loads(z.read('cpu-sampling.json'))[0]['event']['pid']
        with tempfile.TemporaryDirectory(prefix='cpu-source-control-', dir=args.archive.parent) as tmp:
            directory = Path(tmp)
            for name in ('cpu.jsonl', 'command.stderr', 'cpu-sampling.json', 'cpu-workers.json', 'dispatch-start.sample.txt'):
                (directory / name).write_bytes(z.read(name))
            try:
                module.validate_body(directory, result['parent_pid'], child)
            except RuntimeError as error:
                assert str(error) == 'I refuse failed CPU identity reads before child exit.'
            else:
                raise AssertionError('I preserve the actual failed identity assertion.')
            assert not (directory / 'cpu-readback.json').exists()
    report = dict(default_helper_matches_actual_prior_native_source=True,
        strict_validator_bodies_unchanged=list(validators), bounded_window_ms=9000,
        bounded_c_changes=['I guard only the loop CPU query.', 'I wait for blocked-control readiness before its unchanged timed watch.'],
        invalid_windows_refused=refused, actual_failed_trace_still_refused=True,
        native_execution=False, accepted_observation=False, accepted_release=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
