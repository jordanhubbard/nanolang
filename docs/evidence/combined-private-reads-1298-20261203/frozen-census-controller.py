"""I execute one source-pinned diagnostic census at the original shadow deadline."""
import argparse
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import time

import ci_prebound_copy_census as generator
import ci_selfhosted_compound_audit as guard

POSITIVE_LEAK_SOURCE = ('#include <stdlib.h>\n#include <pthread.h>\n'
    'static void *abandon(void *arg) { (void)arg; void *p = malloc(1337); '
    'if (!p) return (void *)1; ((volatile char *)p)[0] = 1; return NULL; }\n'
    'int main(void) { pthread_t thread; void *status = (void *)1; '
    'if (pthread_create(&thread, NULL, abandon, NULL) || pthread_join(thread, &status)) return 2; '
    'return status ? 2 : 0; }\n')


def events(raw):
    decoder = json.JSONDecoder()
    rows = []
    for line in raw.decode(errors='replace').splitlines():
        start = line.find('{"event":')
        if start >= 0:
            row, _ = decoder.raw_decode(line[start:])
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observer', required=True)
    p.add_argument('--controls-only', action='store_true')
    args = p.parse_args()
    darwin = not args.controls_only
    assert (platform.system(), platform.machine()) == (('Darwin', 'arm64') if darwin else ('Linux', 'x86_64'))
    root = Path.cwd().resolve()
    out = root / '.test_output/current-copy-census'
    out.mkdir(parents=True, exist_ok=True)
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == generator.PRODUCT
    assert all(n not in os.environ for n in ('NANO_SHADOW_TIMEOUT_SECONDS', 'NANO_SHADOW_TRACE', 'NANO_SHADOW_PHASE_TRACE'))
    guard.PRODUCT = generator.PRODUCT
    sources = guard.source_guard(root)
    guard.save(out / 'sources-original.json', sources)
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], check=True)
    cc = shlex.split(os.environ.get('CC', 'cc'))
    counter_cc = shlex.split(os.environ.get('NANO_COUNTER_CC', os.environ.get('CC', 'cc')))
    assert len(counter_cc) == 1
    selected = {name: Path(shutil.which(name)).resolve() for name in ('cc', 'make', 'python3', 'as', 'ld', 'nm')}
    if darwin:
        config = json.loads((root / '.test_output/retirement/capture-toolchain.json').read_text())
        guard.save(out / 'capture-provisioning.json', config)
        selected.update({'compiler-' + name: Path(row['path']) for name, row in config['tools'].items()})
        selected['sdk-settings'] = Path(config['sdk_root']) / 'SDKSettings.json'
    separate_counter_compiler = counter_cc != cc
    if separate_counter_compiler:
        assert darwin
        selected['counter-compiler'] = Path(shutil.which(counter_cc[0])).resolve(strict=True)
        counter_cc = [str(selected['counter-compiler'])]
        resource = subprocess.check_output(counter_cc + ['-print-resource-dir'], text=True, timeout=30).strip()
        runtime = Path(resource) / 'lib/darwin/libclang_rt.asan_osx_dynamic.dylib'
        assert runtime.is_file()
        selected['counter-asan-runtime'] = runtime.resolve(strict=True)
        guard.save(out / 'counter-toolchain.json', dict(compiler_argv=counter_cc,
            resource_command=counter_cc + ['-print-resource-dir'], resource_dir=resource,
            reported_runtime=str(runtime), resolved_runtime=str(selected['counter-asan-runtime'])))
    tools = {n: dict(path=str(path), size=path.stat().st_size, sha256=guard.sha(path.read_bytes())) for n, path in selected.items()}
    (out / 'selected-tools').mkdir()
    for name, path in selected.items():
        shutil.copyfile(path, out / 'selected-tools' / name)
    guard.save(out / 'tools-before.json', tools)
    commands = []

    def run(label, argv, seconds, env=None, expect_success=True):
        guard.admission(root, out)
        shutil.copyfile(out / 'admission.json', out / (label + '-admission.json'))
        argv = list(map(str, argv))
        start = time.monotonic()
        process = subprocess.Popen(argv, cwd=root, env=env, start_new_session=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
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
        row = dict(label=label, argv=argv, pid=process.pid, exit_code=process.returncode,
                   timeout=timed_out, seconds=seconds, elapsed_seconds=time.monotonic() - start)
        commands.append(row)
        guard.save(out / 'commands.json', commands)
        assert not timed_out, label
        if expect_success:
            assert process.returncode == 0, label
        return row

    patched = None
    images = {}
    host_before = {}
    result = dict(product=generator.PRODUCT, observer=args.observer, controls_only=args.controls_only,
                  passed=False, original_shadow_seconds=10, command_seconds=300,
                  run_count=0, accepted_original_emitter=False, accepted_release=False,
                  separate_counter_compiler=separate_counter_compiler,
                  explicit_lsan_options=True,
                  complete_executed_host_or_sdk_closure=False)
    try:
        make = ['make', '-f', 'Makefile.gnu', '-j2', 'CC=' + os.environ.get('CC', 'cc')]
        tool_targets = ['bin/nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa_dump', 'bin/nanoisa', 'nvm2c-runtime']
        control_targets = ['test-env-record-storage', 'test-record-name-copy', 'test-packed-record-copy']
        if darwin:
            run('original-tools', make + tool_targets, 600)
            run('original-boundary-controls', make + control_targets, 600)
            assert guard.source_guard(root) == sources
            (out / 'normal-images').mkdir()
            normal = [root / 'bin' / name for name in ['nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa', 'nano_aot_runtime.o']]
            normal += [root / 'obj' / name for name in ['test_env_record_storage', 'test_record_name_copy', 'test_packed_record_copy']]
            for path in normal:
                body = path.read_bytes()
                guard.native_image(body, True)
                retained = out / 'normal-images' / path.name
                retained.write_bytes(body)
                images[str(retained.relative_to(root))] = guard.sha(body)
        run('generate-overlay', [sys.executable, out / 'ci_prebound_copy_census.py', '--root', root,
                                '--out', out / 'overlay', '--apply'], 30)
        declaration = json.loads((out / 'overlay/overlay.json').read_text())
        assert set(declaration['changes']) == set(generator.PATHS)
        patched = {n: guard.sha((root / n).read_bytes()) for n in sources}
        changed = {n for n, row in sources.items() if patched[n] != row['sha256']}
        assert changed == set(generator.PATHS)
        for name in changed:
            assert sources[name]['sha256'] == declaration['changes'][name]['original_sha256']
            assert patched[name] == declaration['changes'][name]['instrumented_sha256']
        guard.save(out / 'sources-overlay-before.json', patched)
        common = counter_cc + ['-std=c99', '-Wall', '-Wextra', '-Werror', '-D_GNU_SOURCE', '-Isrc', '-g']
        sanitizer = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:abort_on_error=1',
                         LSAN_OPTIONS='detect_leaks=1:exitcode=23',
                         UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        guard.save(out / 'sanitizer-environment.json', {n: sanitizer[n] for n in ('ASAN_OPTIONS', 'LSAN_OPTIONS', 'UBSAN_OPTIONS')})
        if separate_counter_compiler:
            run('counter-compiler-version', counter_cc + ['--version'], 30)
            probe = out / 'positive-leak.c'
            probe.write_text(POSITIVE_LEAK_SOURCE)
            binary = out / 'positive-leak'
            run('positive-leak-build', common + ['-O0', '-fsanitize=address,undefined',
                '-fno-sanitize-recover=all', '-fno-omit-frame-pointer', probe, '-o', binary], 60)
            guard.native_image(binary.read_bytes(), darwin)
            images[str(binary.relative_to(root))] = guard.sha(binary.read_bytes())
            outcome = run('positive-leak-run', [binary], 60, sanitizer, expect_success=False)
            diagnostic = (out / 'positive-leak-run.stderr').read_bytes()
            assert outcome['exit_code'] in (1, 23, -signal.SIGABRT)
            assert b'LeakSanitizer: detected memory leaks' in diagnostic
            assert b'Direct leak of 1337 byte(s)' in diagnostic
            assert (out / 'positive-leak-run.stdout').read_bytes() == b''
            result['positive_leak_detected'] = True
        for profile, flags in [('normal', ['-O3']), ('san', ['-O1', '-fsanitize=address,undefined',
                '-fno-sanitize-recover=all', '-fno-omit-frame-pointer'])]:
            binary = out / ('control-' + profile)
            run('control-build-' + profile, common + flags + [out / 'overlay/control.c', '-o', binary], 60)
            run('control-run-' + profile, [binary], 60, sanitizer)
            body = binary.read_bytes()
            guard.native_image(body, darwin)
            run('control-symbols-' + profile, ['nm', '-a', binary], 30)
            symbols = (out / ('control-symbols-' + profile + '.stdout')).read_bytes()
            assert (b'__asan_init' in symbols) == (profile == 'san')
            assert (b'__ubsan_handle_' in symbols) == (profile == 'san')
            images[str(binary.relative_to(root))] = guard.sha(body)
            rows = events((out / ('control-run-' + profile + '.stderr')).read_bytes())
            terminals = [r for r in rows if r['event'] == 'copy-census-terminal']
            assert len(terminals) == 2 and all(r['reaped'] for r in terminals)
            assert len([r for r in rows if r['event'] == 'copy-census-fields']) == 2
        if darwin:
            run('instrumented-tools', make + tool_targets, 600)
            run('instrumented-boundary-controls', make + control_targets, 600)
            (out / 'images').mkdir()
            for name in ['nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa', 'nano_aot_runtime.o']:
                path = root / 'bin' / name
                body = path.read_bytes()
                guard.native_image(body, True)
                images[str(path.relative_to(root))] = guard.sha(body)
                (out / 'images' / name).write_bytes(body)
            for name in ['test_env_record_storage', 'test_record_name_copy', 'test_packed_record_copy']:
                path = root / 'obj' / name
                body = path.read_bytes()
                guard.native_image(body, True)
                images[str(path.relative_to(root))] = guard.sha(body)
                (out / 'images' / name).write_bytes(body)
            cache = root / 'obj/module_cache'
            cache.mkdir(parents=True, exist_ok=True)
            def hosts():
                return {str(path.relative_to(root)): guard.sha(path.read_bytes())
                        for base in (root / 'modules', cache) for path in sorted(base.rglob('*.dylib')) if path.is_file()}
            host_before = hosts()
            guard.save(out / 'hosts-before.json', host_before)
            env = dict(os.environ, NANO_SHADOW_PHASE_TRACE='1', NANO_BUILD_CACHE=str(cache))
            argv = [root / 'bin/nanoc_c', root / 'tests/selfhost_shadow_emitter.nano', '-o', out / 'emitter']
            guard.save(out / 'invocation.json', dict(argv=list(map(str, argv)), cwd=str(root),
                environment={n: env.get(n) for n in ('CC', 'PATH', 'SDKROOT', 'DEVELOPER_DIR',
                    'NANO_BUILD_CACHE', 'NANO_SHADOW_PHASE_TRACE', 'NANO_SHADOW_TIMEOUT_SECONDS', 'NANO_SHADOW_TRACE')}))
            result['run_count'] = 1
            command = run('census', argv, 300, env, expect_success=False)
            rows = events((out / 'census.stderr').read_bytes())
            guard.save(out / 'events.json', rows)
            phases = [r for r in rows if r['event'] == 'cseed-shadow-phase']
            starts = [r for r in phases if r['phase'] == 'dispatch-start']
            statuses = [r for r in phases if r['phase'] == 'supervisor-status']
            terminals = [r for r in rows if r['event'] == 'copy-census-terminal']
            assert len(starts) == len(statuses) == len(terminals) == 1
            start, status, terminal = starts[0], statuses[0], terminals[0]
            assert start['value'] == status['deadline_seconds'] == 10
            assert start['pid'] == status['child_pid'] == terminal['child_pid']
            assert command['pid'] == status['pid'] == terminal['pid']
            assert terminal['reaped'] and status['reaped'] and not status['clock_failure']
            assert sum(r['count'] for r in rows if r['event'] == 'copy-census-size' and r['kind'] == 'packed-characters') > 0
            after_hosts = hosts()
            assert all(after_hosts[n] == value for n, value in host_before.items())
            guard.save(out / 'hosts-after.json', after_hosts)
            (out / 'present-hosts').mkdir()
            for name, digest in after_hosts.items():
                body = (root / name).read_bytes()
                guard.native_image(body, True)
                (out / 'present-hosts' / (digest + '-' + Path(name).name)).write_bytes(body)
            result['command_exit_code'] = command['exit_code']
        result['passed'] = True
    finally:
        after_sources = {n: guard.sha((root / n).read_bytes()) for n in sources}
        after_tools = {n: dict(path=str(path), size=path.stat().st_size, sha256=guard.sha(path.read_bytes())) for n, path in selected.items()}
        after_images = {n: guard.sha((root / n).read_bytes()) for n in images}
        guard.save(out / 'sources-overlay-after.json', after_sources)
        guard.save(out / 'tools-after.json', after_tools)
        guard.save(out / 'images-before.json', images)
        guard.save(out / 'images-after.json', after_images)
        expected_sources = patched if patched is not None else {n: row['sha256'] for n, row in sources.items()}
        result.update(terminal=True, sources_match=expected_sources == after_sources,
                      tools_match=tools == after_tools, images_match=images == after_images)
        result['passed'] = result['passed'] and all(result[n] for n in ('sources_match', 'tools_match', 'images_match'))
        guard.save(out / 'result.json', result)
        guard.save(out / 'artifacts.json', {str(path.relative_to(out)): dict(size=path.stat().st_size, sha256=guard.sha(path.read_bytes()))
            for path in sorted(out.rglob('*')) if path.is_file() and path.name not in ('result.json', 'artifacts.json')})
    assert result['passed']
    print(json.dumps(result))


if __name__ == '__main__':
    main()
