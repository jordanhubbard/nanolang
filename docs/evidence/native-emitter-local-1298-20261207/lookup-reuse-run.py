"""I qualify one lookup-reuse candidate against its unchanged-source refusal."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204')
BASE = '9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
PINS = {
    'src/eval.c': '3358445f233dbf906105c01ecb40e3d36afdad053e7bf294bc5ddccfd270a377',
    'tests/test_eval_builtin_resolution.c': '6cefa4f493a0e49161c43defc2fe876bcdc06e2f8c6f6daa2b7cf4c3e6a6bd8a',
    'Makefile.gnu': '2e369204816cda278bf1dfe0c95e7bdb592e5c9ed1f31fe54557f2e2fe1116c5',
    'src/module_builder.c': 'bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc',
}
PATHS = ['src', 'src_nano', 'modules', 'std', 'stdlib', 'formal', 'scripts', 'tests',
         'Makefile.gnu', 'GNUmakefile', 'Makefile']
CHANGED = ['src/eval.c', 'tests/test_eval_builtin_resolution.c']


def main():
    assert len(sys.argv) == 2 and re.fullmatch('[0-9a-f]{40}', sys.argv[1])
    candidate = sys.argv[1]
    assert Path.cwd() == ROOT
    helper = Path(__file__).with_name('run.py')
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == '85cd9fd997e69c9c54228827e9eaf1cb7cae60f7ca9edcdb1f2f20a3317981bf'
    spec = importlib.util.spec_from_file_location('approved_lookup_helpers', helper)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    h.admit(h.OUTPUT, headroom=True)
    out = h.OUTPUT / ('lookup-reuse-' + str(time.time_ns()))
    out.mkdir(mode=0o700)
    env = dict(HOME=str(Path.home()), PATH='/usr/bin:/bin', LANG='C.UTF-8', LC_ALL='C.UTF-8',
               CC='/usr/bin/gcc', PYTHONDONTWRITEBYTECODE='1',
               GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0')

    def git(root, *args):
        return subprocess.check_output(['/usr/bin/git', *args], cwd=root,
            env=env, stdin=subprocess.DEVNULL, timeout=30).decode().strip()

    def source_state(root, baseline=False):
        assert git(root, 'rev-parse', 'HEAD') == candidate
        expected = ['src/eval.c'] if baseline else []
        assert git(root, 'diff', '--name-only', 'HEAD', '--').splitlines() == expected
        if root != ROOT:
            assert not (root / 'docs/evidence').exists()
        for name, digest in PINS.items():
            if baseline and name == 'src/eval.c':
                digest = baseline_sha
            assert h.sha(root / name) == digest

    def command(args, root, name, timeout, *, baseline=False, profile=None):
        h.admit(out, headroom=True)
        source_state(root, baseline)
        record = h.command(args, root, profile or env, out, name, timeout)
        source_state(root, baseline)
        return record

    def success(record):
        assert record['returncode'] == 0 and not record['timed_out']

    def clone(label):
        source = out / label
        h.admit(out, headroom=True)
        success(h.command(['/usr/bin/git', 'clone', '--shared', '--no-checkout', ROOT, source],
                          ROOT, env, out, 'clone-' + label, 120))
        git(source, 'config', 'core.sparseCheckout', 'true')
        git(source, 'config', 'core.sparseCheckoutCone', 'false')
        (source / '.git/info/sparse-checkout').write_text('/*\n!/docs/evidence/\n')
        success(h.command(['/usr/bin/git', 'checkout', '--detach', candidate],
                          source, env, out, 'checkout-' + label, 120))
        source_state(source)
        return source

    def profile(label, sanitizer=False):
        value = dict(env)
        for part in ('tmp', 'cache'):
            p = out / (label + '-' + part)
            p.mkdir(mode=0o700)
            value['TMPDIR' if part == 'tmp' else 'NANO_BUILD_CACHE'] = str(p)
        if sanitizer:
            value.update(ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',
                         UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        return value

    make = ['/usr/bin/make', '-f', 'Makefile.gnu', '-j2', 'CC=/usr/bin/gcc']
    san_flags = ['CFLAGS=-Wall -Wextra -Werror -std=c99 -O1 -g -fPIC -Isrc -D_GNU_SOURCE '
                 '-fsanitize=address,undefined -fno-omit-frame-pointer',
                 'LDFLAGS=-lm -lcrypto -fsanitize=address,undefined']
    baseline_bytes = subprocess.check_output(['/usr/bin/git', 'show', BASE + ':src/eval.c'],
        cwd=ROOT, env=env, stdin=subprocess.DEVNULL, timeout=30)
    baseline_sha = hashlib.sha256(baseline_bytes).hexdigest()
    candidate_bytes = (ROOT / 'src/eval.c').read_bytes()
    result = dict(candidate=candidate, baseline=BASE, baseline_eval_sha256=baseline_sha,
                  source_pins=PINS, profiles={}, qualification=False, release_accepted=False)
    primary = None
    for sig in h.SIGNALS:
        signal.signal(sig, h.interrupt)
    try:
        assert Path('/home/jkh/.local/share/fleet-migration/puck-volume').is_mount()
        source_state(ROOT)
        assert git(ROOT, 'diff', '--name-only', BASE, candidate, '--', *PATHS).splitlines() == CHANGED
        result['gcc_before_sha256'] = h.sha(Path('/usr/bin/gcc').resolve())
        o3 = clone('source-o3')
        o3env = profile('o3')
        (o3 / 'src/eval.c').write_bytes(baseline_bytes)
        baseline = command(make + ['test-eval-builtin-resolution'], o3, 'baseline-refusal',
                           600, baseline=True, profile=o3env)
        text = (out / 'baseline-refusal.stdout').read_text()
        rows = [json.loads(line) for line in text.splitlines() if line.startswith('{"case":')]
        ordinary = next(row for row in rows if row['case'] == 'ordinary-function')
        assert baseline['returncode'] == 2 and not baseline['timed_out']
        assert ordinary['evaluator_lookups'] == 3 and ordinary['value'] == 19
        assert 'ordinary_lookups <= 2' in (out / 'baseline-refusal.stderr').read_text()
        shutil.copyfile(o3 / 'obj/test_eval_builtin_resolution', out / 'baseline-resolver')
        result['baseline_refusal'] = baseline
        result['baseline_image_sha256'] = h.sha(out / 'baseline-resolver')
        (o3 / 'src/eval.c').write_bytes(candidate_bytes)
        success(command(make + ['test-eval-builtin-resolution'], o3, 'focused-o3', 600, profile=o3env))
        san = clone('source-san')
        sanenv = profile('san', True)
        success(command(make + san_flags + ['test-eval-builtin-resolution'], san,
                        'focused-san', 600, profile=sanenv))
        expected = re.findall(r'\bTEST\((\w+)\)',
            (o3 / 'tests/test_eval.c').read_text().rsplit('int main(void)', 1)[1])
        assert len(expected) == 134
        for label, source, exports, flags in [('o3', o3, o3env, []), ('san', san, sanenv, san_flags)]:
            records = []
            for line in (out / ('focused-' + label + '.stdout')).read_text().splitlines():
                if line.startswith('{"case":'):
                    records.append(json.loads(line))
            assert len(records) == 14
            assert next(r for r in records if r['case'] == 'ordinary-function')['evaluator_lookups'] <= 2
            mutation = records[-1]
            assert mutation['case'] == 'argument-time-function-table-growth' and mutation['value'] == 42
            assert mutation['evaluator_lookups'] <= 2
            full = command(make + flags + ['test-eval'], source, 'interpreter-' + label, 600, profile=exports)
            success(full)
            actual = re.findall(r'^  Testing (\w+)\.\.\.',
                (out / ('interpreter-' + label + '.stdout')).read_text(), re.MULTILINE)
            assert actual == expected
            result['profiles'][label] = dict(focused_cases=records, original_interpreter_cases=len(actual),
                environment=exports, flags=flags,
                focused_image_sha256=h.sha(source / 'obj/test_eval_builtin_resolution'))
        result['focused_controls_passed'] = True
    except BaseException as exc:
        primary = exc
        result['failure'] = dict(type=type(exc).__name__, message=str(exc))
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, h.SIGNALS)
        try:
            result['cleanup'] = h.stop_owned()
        except BaseException as exc:
            result['cleanup_failure'] = dict(type=type(exc).__name__, message=str(exc))
            if primary is None:
                primary = exc
        result['gcc_after_sha256'] = h.sha(Path('/usr/bin/gcc').resolve())
        result['compiler_unchanged'] = result.get('gcc_before_sha256') == result['gcc_after_sha256']
        if not result['compiler_unchanged'] and primary is None:
            primary = RuntimeError('I refuse changed compiler identity.')
        if primary is not None:
            result['focused_controls_passed'] = False
            result.setdefault('failure', dict(type=type(primary).__name__, message=str(primary)))
        h.write(out / 'result.json', result)
    print(json.dumps(dict(result=str(out / 'result.json'), focused_controls_passed=result.get('focused_controls_passed', False))), flush=True)
    if primary is not None:
        raise primary


if __name__ == '__main__':
    main()
