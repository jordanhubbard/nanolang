"""I retain one instrumented allocation census, separate from qualification."""
import hashlib
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ci_record_storage_census import PRODUCT, STORAGE, PHASES

ROOT = Path.cwd()
OUT = ROOT / '.test_output/record-storage-census'


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def floor(label):
    rows = []
    for path in [ROOT, Path(tempfile.gettempdir()), Path(os.environ['RUNNER_TEMP'])]:
        d = shutil.disk_usage(path)
        rows.append(dict(path=str(path), free=d.free, total=d.total))
    save(label + '-storage.json', rows)
    assert all(r['free'] >= 20 * 1024**3 and r['free'] / r['total'] >= .10 for r in rows)


def execute(label, command, seconds, env=None):
    floor(label)
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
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
    (OUT / (label + '.stdout')).write_bytes(stdout)
    (OUT / (label + '.stderr')).write_bytes(stderr)
    result = dict(command=command, pid=process.pid, exit_code=process.returncode,
                  timeout=timed_out, limit_seconds=seconds,
                  elapsed_seconds=time.monotonic() - started, qualification=False)
    save(label + '.json', result)
    return result


def checked(label, command, seconds, env=None):
    result = execute(label, command, seconds, env)
    assert not result['timeout'] and result['exit_code'] == 0, label
    return result


def main():
    assert sys.argv[1:] in [[], ['--controls-only']]
    controls_only = sys.argv[1:] == ['--controls-only']
    if controls_only:
        assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    else:
        assert platform.system() == 'Darwin' and platform.machine() == 'arm64'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == PRODUCT
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], check=True)
    assert 'NANO_SHADOW_TIMEOUT_SECONDS' not in os.environ and 'NANO_SHADOW_TRACE' not in os.environ
    names = subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0')
    sources = {n: digest(ROOT / n) for n in names if n and (ROOT / n).is_file()}
    save('source-original.json', sources)
    cc = shlex.split(os.environ.get('CC', 'cc'))
    paths = [Path(shutil.which(n)).resolve() for n in [cc[0], 'make', 'python3']]
    if not controls_only:
        for name in ['clang', 'as', 'ld']:
            paths.append(Path(subprocess.check_output(['xcrun', '--find', name], text=True).strip()).resolve())
    tools = {str(p): digest(p) for p in dict.fromkeys(paths)}
    save('tools-before.json', tools)
    checked('compiler-version', cc + ['--version'], 30)
    tools_command = ['make', '-f', 'Makefile.gnu', '-j2', 'CC=' + os.environ.get('CC', 'cc'),
        'bin/nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa_dump', 'bin/nanoisa', 'nvm2c-runtime']
    storage_command = ['make', '-f', 'Makefile.gnu', '-j1', 'CC=' + os.environ.get('CC', 'cc'),
        'test-env-record-storage', 'test-record-name-copy']
    if not controls_only:
        checked('preselected-posix-macros', cc + ['-std=c99', '-D_GNU_SOURCE', '-Isrc',
            '-D_POSIX_C_SOURCE=200112L', '-dM', '-E', 'tests/test_record_name_copy.c'], 60)
        macros = (OUT / 'preselected-posix-macros.stdout').read_text().splitlines()
        assert '#define _POSIX_C_SOURCE 200112L' in macros
        assert '#define _DARWIN_C_SOURCE 1' in macros
        assert '#define MAP_ANONYMOUS MAP_ANON' in macros
        checked('normal-original-tools', tools_command, 600)
        checked('normal-original-storage-controls', storage_command, 600)
        after_normal = {n: digest(ROOT / n) for n in sources}
        save('source-normal-after.json', after_normal)
        tools_after_normal = {n: digest(Path(n)) for n in tools}
        save('tools-normal-after.json', tools_after_normal)
        assert sources == after_normal and tools == tools_after_normal
        normal = OUT / 'normal-inputs'
        normal.mkdir()
        normal_paths = [ROOT / 'bin' / n for n in ['nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa', 'nano_aot_runtime.o']]
        normal_paths += [ROOT / 'obj' / n for n in ['test_env_record_storage', 'test_record_name_copy']]
        normal_images = {str(p): digest(p) for p in normal_paths}
        save('normal-images.json', normal_images)
        for path in normal_paths:
            shutil.copyfile(path, normal / path.name)
            assert digest(normal / path.name) == normal_images[str(path)]
    checked('generate-overlay', [sys.executable, str(OUT / 'ci_record_storage_census.py'),
            '--root', str(ROOT), '--out', str(OUT / 'overlay'), '--apply'], 30)
    overlay = json.loads((OUT / 'overlay/overlay.json').read_text())
    changed = {n for n, h in sources.items() if digest(ROOT / n) != h}
    assert changed == {STORAGE, PHASES}
    for name in changed:
        assert sources[name] == overlay['changes'][name]['source_sha256']
        assert digest(ROOT / name) == overlay['changes'][name]['overlay_sha256']
    patched = {n: digest(ROOT / n) for n in sources}
    save('source-overlay-before.json', patched)
    control = str(OUT / 'overlay/control.c')
    common = cc + ['-std=c99', '-Wall', '-Wextra', '-Werror', '-D_GNU_SOURCE', '-Isrc', '-g']
    profiles = [('normal', ['-O3'])]
    if controls_only:
        profiles.append(('san', ['-O1', '-fsanitize=address,undefined', '-fno-omit-frame-pointer']))
    for profile, flags in profiles:
        binary = str(OUT / ('control-' + profile))
        checked('build-control-' + profile, common + flags + [control, '-o', binary], 60)
        env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
                   UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        checked('run-control-' + profile, [binary], 60, env)
    save('control-images.json', {p.name: digest(p) for p in OUT.glob('control-*') if p.is_file()})
    if controls_only:
        after = {n: digest(ROOT / n) for n in sources}
        tools_after = {n: digest(Path(n)) for n in tools}
        save('source-overlay-after.json', after)
        save('tools-after.json', tools_after)
        assert after == patched and tools == tools_after
        save('controls-result.json', dict(passed=True, qualification=False,
            product_revision=PRODUCT, observer_revision=os.environ['OBSERVER_REVISION'],
            profiles=['normal', 'san'], asan_options=env['ASAN_OPTIONS'], ubsan_options=env['UBSAN_OPTIONS']))
        return
    checked('instrumented-tools', tools_command, 600)
    checked('original-storage-controls', storage_command, 600)
    images = [ROOT / 'bin' / n for n in ['nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa', 'nano_aot_runtime.o']]
    identities = {str(p): digest(p) for p in images}
    save('images-before.json', identities)
    cache = ROOT / 'obj/module_cache'
    def cache_state():
        return {str(p.relative_to(cache)): dict(bytes=p.stat().st_size, sha256=digest(p))
                for p in cache.rglob('*') if p.is_file()}
    save('cache-before.json', cache_state())
    with tempfile.TemporaryDirectory(prefix='nano-native-shadows-') as tmp:
        output = Path(tmp) / 'nanoc_c'
        command = list(map(str, [ROOT / 'bin/nanoc_c', ROOT / 'tests/selfhost_shadow_emitter.nano', '-o', output]))
        env = dict(os.environ, TMPDIR=tmp, NANO_BUILD_CACHE=str(cache),
                   NANO_SHADOW_TIMEOUT_SECONDS='60', NANO_SHADOW_PHASE_TRACE='1')
        save('invocation.json', dict(product_revision=PRODUCT, observer_revision=os.environ['OBSERVER_REVISION'],
            command=command, cwd=str(ROOT), shadow_seconds=60, command_seconds=300, run_count=1,
            original_release_shadow_seconds=10, qualification=False,
            environment={n: env.get(n) for n in ['CC', 'CFLAGS', 'LDFLAGS', 'NANO_BUILD_CACHE', 'TMPDIR', 'PATH',
                'DEVELOPER_DIR', 'SDKROOT', 'NANO_SHADOW_TIMEOUT_SECONDS', 'NANO_SHADOW_PHASE_TRACE', 'NANO_SHADOW_TRACE']},
            limits='I execute a changed instrumented image with fresh hosted support/cache. I count nominal allocations including inherited fork state; I establish no historical-image, RSS, paired timing or original10 acceptance.'))
        result = execute('census-command', command, 300, env)
        if output.exists():
            shutil.copyfile(output, OUT / 'emitter')
        save('result.json', dict(result, original_release_gate_passed=False))
    save('cache-after.json', cache_state())
    after = {n: digest(ROOT / n) for n in sources}
    save('source-overlay-after.json', after)
    image_after = {str(p): digest(p) for p in images}
    save('images-after.json', image_after)
    tools_after = {n: digest(Path(n)) for n in tools}
    save('tools-after.json', tools_after)
    assert after == patched and identities == image_after and tools == tools_after
    hosts = {str(p): digest(p) for base in [ROOT / 'modules', cache] for p in base.rglob('*')
             if p.is_file() and p.suffix in ['.dylib', '.so']}
    save('present-host-libraries.json', hosts)
    copies = OUT / 'present-host-inputs'
    copies.mkdir()
    for name, h in hosts.items():
        target = copies / (h + '-' + Path(name).name)
        shutil.copyfile(name, target)
        assert digest(target) == h
    decoder = json.JSONDecoder()
    text = (OUT / 'census-command.stderr').read_text()
    events = []
    for line in text.splitlines():
        start = line.find('{"event":')
        if start >= 0:
            row, _ = decoder.raw_decode(line[start:])
            if row['event'] in ['cseed-shadow-phase', 'record-storage-census-arenas', 'record-storage-census-class']:
                events.append(row)
    save('events.json', events)
    phases = [r for r in events if r['event'] == 'cseed-shadow-phase']
    assert phases and phases[0]['phase'] == 'dispatch-start' and phases[0]['value'] == 60
    assert any(r['event'] == 'record-storage-census-arenas' and r['pid'] == phases[0]['pid'] for r in events)
    assert not result['timeout']
    print(json.dumps(dict(result, event_rows=len(events), qualification=False)))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    main()
