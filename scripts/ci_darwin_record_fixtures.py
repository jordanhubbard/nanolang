"""I qualify unchanged record fixtures with a demonstrated Darwin leak runtime."""
import argparse
import ast
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import time

import ci_selfhosted_compound_audit as guard

PRODUCT = '2863d2d7fb528d34746915265e4438c984458c48'
TARGETS = ['test-env-record-storage', 'test-record-name-copy', 'test-packed-record-copy']
CFLAGS = '-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
LDFLAGS = '-fsanitize=address,undefined -lm -lcrypto'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observer', required=True)
    args = parser.parse_args()
    assert (platform.system(), platform.machine()) == ('Darwin', 'arm64')
    assert os.environ['RUNNER_ENVIRONMENT'] == 'github-hosted'
    root = Path.cwd().resolve()
    out = root / '.test_output/darwin-record-fixtures'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == PRODUCT
    assert not list((root / 'obj').rglob('*.o'))
    assert not any((root / 'obj' / name).exists() for name in
        ('test_env_record_storage', 'test_record_name_copy', 'test_packed_record_copy'))
    guard.PRODUCT = PRODUCT
    sources = guard.source_guard(root)
    guard.save(out / 'sources-before.json', sources)
    compiler = Path(os.environ['NANO_COUNTER_CC']).resolve(strict=True)
    resource_command = [str(compiler), '-print-resource-dir']
    resource = subprocess.check_output(resource_command, text=True, timeout=30).strip()
    runtime = Path(resource) / 'lib/darwin/libclang_rt.asan_osx_dynamic.dylib'
    assert runtime.is_file()
    config = json.loads((root / '.test_output/retirement/capture-toolchain.json').read_text())
    guard.save(out / 'capture-provisioning.json', config)
    selected = {name: Path(shutil.which(name)).resolve(strict=True) for name in ('cc', 'make', 'python3', 'as', 'ld', 'nm')}
    selected.update({'compiler-' + name: Path(row['path']) for name, row in config['tools'].items()})
    selected.update({'sdk-settings': Path(config['sdk_root']) / 'SDKSettings.json',
                     'fixture-compiler': compiler, 'fixture-asan-runtime': runtime.resolve(strict=True)})
    guard.save(out / 'fixture-toolchain.json', dict(compiler=str(compiler), resource_command=resource_command,
        resource_dir=resource, runtime=str(runtime), resolved_runtime=str(runtime.resolve(strict=True))))
    def tool_guard():
        return {name: dict(path=str(path), size=path.stat().st_size, sha256=guard.sha(path.read_bytes()))
                for name, path in selected.items()}
    tools = tool_guard()
    guard.save(out / 'tools-before.json', tools)
    (out / 'selected-tools').mkdir()
    for name, path in selected.items():
        shutil.copyfile(path, out / 'selected-tools' / name)
    environment = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:abort_on_error=1',
        LSAN_OPTIONS='detect_leaks=1:exitcode=23', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1',
        NANO_RECORD_STORAGE_POISON_LOG=str(out / 'retired-slot-poison.stderr'))
    guard.save(out / 'environment.json', {name: environment[name] for name in
        ('ASAN_OPTIONS', 'LSAN_OPTIONS', 'UBSAN_OPTIONS', 'NANO_RECORD_STORAGE_POISON_LOG')})
    commands = []
    images = {}
    result = dict(product=PRODUCT, observer=args.observer, passed=False, accepted_release=False,
        complete_executed_host_or_sdk_closure=False)
    def run(label, argv, seconds, expect_success=True):
        guard.admission(root, out)
        shutil.copyfile(out / 'admission.json', out / (label + '-admission.json'))
        argv = list(map(str, argv))
        started = time.monotonic()
        process = subprocess.Popen(argv, cwd=root, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True)
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
        (out / (label + '.stdout')).write_bytes(stdout)
        (out / (label + '.stderr')).write_bytes(stderr)
        row = dict(label=label, argv=argv, pid=process.pid, seconds=seconds, timeout=timed_out,
            exit_code=process.returncode, elapsed_seconds=time.monotonic() - started)
        commands.append(row)
        guard.save(out / 'commands.json', commands)
        assert not timed_out, label
        if expect_success:
            assert process.returncode == 0, label
        return row
    def retain(path):
        body = path.read_bytes()
        guard.native_image(body, True)
        name = str(path.relative_to(root))
        images[name] = guard.sha(body)
        (out / 'images' / path.name).write_bytes(body)
    try:
        (out / 'images').mkdir()
        run('compiler-version', [compiler, '--version'], 30)
        source = ast.parse((out / 'ci_run_current_copy_census.py').read_text())
        assignment, = [node for node in source.body if isinstance(node, ast.Assign) and
            any(isinstance(target, ast.Name) and target.id == 'POSITIVE_LEAK_SOURCE' for target in node.targets)]
        probe = out / 'positive-leak.c'
        probe.write_text(ast.literal_eval(assignment.value))
        run('positive-leak-build', [compiler, '-std=c99', '-Wall', '-Wextra', '-Werror', '-D_GNU_SOURCE',
            '-Isrc', '-g', '-O0', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
            '-fno-omit-frame-pointer', probe, '-o', out / 'positive-leak'], 60)
        retain(out / 'positive-leak')
        positive = run('positive-leak-run', [out / 'positive-leak'], 60, False)
        diagnostic = (out / 'positive-leak-run.stderr').read_bytes()
        assert positive['exit_code'] in (1, 23, -signal.SIGABRT)
        assert b'LeakSanitizer: detected memory leaks' in diagnostic
        assert b'Direct leak of 1337 byte(s)' in diagnostic
        assert (out / 'positive-leak-run.stdout').read_bytes() == b''
        result['positive_leak_detected'] = True
        run('original-strict-fixtures', ['make', '-f', 'Makefile.gnu', '-j2', 'CC=' + str(compiler),
            'CFLAGS=' + CFLAGS, 'LDFLAGS=' + LDFLAGS] + TARGETS, 600)
        for name in ('test_env_record_storage', 'test_record_name_copy', 'test_packed_record_copy'):
            retain(root / 'obj' / name)
        poison = (out / 'retired-slot-poison.stderr').read_bytes()
        assert b'AddressSanitizer' in poison and b'use-after-poison' in poison
        result['passed'] = True
    finally:
        after_sources = guard.source_guard(root)
        after_tools = tool_guard()
        after_images = {name: guard.sha((root / name).read_bytes()) for name in images}
        guard.save(out / 'sources-after.json', after_sources)
        guard.save(out / 'tools-after.json', after_tools)
        guard.save(out / 'images-before.json', images)
        guard.save(out / 'images-after.json', after_images)
        result.update(terminal=True, sources_match=sources == after_sources, tools_match=tools == after_tools,
            images_match=images == after_images)
        result['passed'] = result['passed'] and all(result[name] for name in ('sources_match', 'tools_match', 'images_match'))
        guard.save(out / 'result.json', result)
        guard.save(out / 'artifacts.json', {str(path.relative_to(out)): dict(size=path.stat().st_size,
            sha256=guard.sha(path.read_bytes())) for path in sorted(out.rglob('*'))
            if path.is_file() and path.name not in ('artifacts.json', 'result.json')})
    assert result['passed']


if __name__ == '__main__':
    main()
