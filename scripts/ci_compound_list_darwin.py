"""I qualify a pinned Darwin list component without changing product bytes."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import subprocess
import time

PRODUCT = 'b956e74be777a2cbd1b8d788343a88c62b8b6ea6'
ROOT = Path.cwd()
OUT = ROOT / '.test_output/compound-list-darwin'


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def admission(label):
    disks = []
    for location in [ROOT, Path(os.environ['RUNNER_TEMP']), Path('/tmp')]:
        disk = shutil.disk_usage(location)
        disks.append(dict(path=str(location), free=disk.free, total=disk.total))
    raw = subprocess.check_output(['vm_stat'], text=True, timeout=30)
    (OUT / (label + '-vm-stat.txt')).write_text(raw)
    page = int(re.search(r'page size of (\d+) bytes', raw).group(1))
    pages = {}
    for line in raw.splitlines():
        if ':' in line:
            name, value = line.split(':', 1)
            if value.strip().rstrip('.').isdigit():
                pages[name] = int(value.strip().rstrip('.'))
    total = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=30))
    available = page * sum(pages[name] for name in ['Pages free', 'Pages inactive', 'Pages speculative'])
    save(label + '-admission.json', dict(disks=disks, physical_memory=total,
        page_size=page, free_inactive_speculative_bytes=available))
    assert all(row['free'] >= 20 * 1024**3 and row['free'] / row['total'] >= .10 for row in disks)
    assert available / total > .10


def sources():
    rows = {}
    raw = subprocess.check_output(['git', 'ls-tree', '-rz', PRODUCT],
                                  env={**os.environ, 'GIT_NO_REPLACE_OBJECTS': '1'})
    for entry in raw.split(b'\0'):
        if not entry:
            continue
        metadata, name = entry.split(b'\t', 1)
        mode, kind, expected = metadata.split()
        name = os.fsdecode(name)
        if name.startswith('docs/evidence/'):
            continue
        assert kind == b'blob'
        path = ROOT / name
        if mode == b'120000':
            assert path.is_symlink() and path.resolve().is_relative_to(ROOT)
            data = os.fsencode(os.readlink(path))
        else:
            assert path.is_file() and not path.is_symlink(), name
            data = path.read_bytes()
        actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        assert actual == expected.decode(), name
        rows[name] = dict(git_blob=actual, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert platform.system() == 'Darwin' and platform.machine() == 'arm64'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == PRODUCT
    assert 'NANO_SHADOW_TIMEOUT_SECONDS' not in os.environ
    assert 'CFLAGS' not in os.environ and 'LDFLAGS' not in os.environ
    env = dict(os.environ, NANO_COMPOUND_OUTPUT_ROOT=str(OUT / 'focused'), NANO_COMPOUND_NATIVE='1')
    (OUT / 'focused').mkdir()
    state = dict(product=PRODUCT, observer=os.environ['OBSERVER_REVISION'], terminal=False,
        targeted_component_passed=False, original_release_gate_passed=False,
        ordinary_shadow_seconds=10, fixture_compile_seconds=300, commands=[],
        full_sdk_or_host_library_closure=False)
    before = tools = images = None
    complete = False
    tool_paths = []

    def execute(label, command, seconds):
        admission(label)
        row = dict(label=label, argv=list(map(str, command)), limit_seconds=seconds, terminal=False)
        state['commands'].append(row)
        save('result.json', state)
        started = time.monotonic()
        process = subprocess.Popen(row['argv'], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, start_new_session=True)
        row['pid'] = process.pid
        row['timeout'] = False
        try:
            stdout, stderr = process.communicate(timeout=seconds)
        except subprocess.TimeoutExpired:
            row['timeout'] = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate(timeout=10)
        (OUT / (label + '.stdout')).write_bytes(stdout)
        (OUT / (label + '.stderr')).write_bytes(stderr)
        row.update(exit_code=process.returncode, terminal=True,
                   elapsed_seconds=time.monotonic() - started)
        save('result.json', state)
        assert row['exit_code'] == 0 and not row['timeout'], label

    try:
        admission('before-build')
        before = sources()
        save('sources-before.json', before)
        compiler = shlex.split(os.environ.get('CC', 'cc'))
        tool_paths = [Path(shutil.which(name)).resolve(strict=True) for name in [compiler[0], 'make', 'python3']]
        for name in ['clang', 'as', 'ld']:
            tool_paths.append(Path(subprocess.check_output(['xcrun', '--find', name], text=True, timeout=30).strip()).resolve(strict=True))
        asan = subprocess.check_output(compiler + ['-print-file-name=libclang_rt.asan_osx_dynamic.dylib'], text=True, timeout=30).strip()
        tool_paths.append(Path(asan).resolve(strict=True))
        sdk = Path(os.environ['SDKROOT']) / 'SDKSettings.json'
        tool_paths.append(sdk.resolve(strict=True))
        tool_paths = list(dict.fromkeys(tool_paths))
        tools = {str(path): digest(path) for path in tool_paths}
        save('tools-before.json', tools)
        (OUT / 'selected-tools').mkdir()
        copies = {}
        for index, path in enumerate(tool_paths):
            destination = OUT / 'selected-tools' / (str(index) + '-' + path.name)
            shutil.copyfile(path, destination)
            copies[str(path)] = dict(path=str(destination.relative_to(OUT)), sha256=digest(destination))
        save('selected-tool-copies.json', copies)
        shutil.copyfile(ROOT / '.test_output/retirement/capture-toolchain.json', OUT / 'capture-toolchain.json')
        save('invocation.json', dict(environment={name: env.get(name) for name in
            ['CC', 'CFLAGS', 'LDFLAGS', 'SDKROOT', 'DEVELOPER_DIR', 'PATH',
             'NANO_COMPOUND_OUTPUT_ROOT', 'NANO_COMPOUND_NATIVE', 'NANO_SHADOW_TIMEOUT_SECONDS']},
            system=platform.platform(), machine=platform.machine()))
        common = ['make', '-f', 'Makefile.gnu', '-j2', 'CC=' + os.environ.get('CC', 'cc')]
        execute('compiler-version', compiler + ['--version'], 30)
        execute('build', common + ['bin/nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa_dump'], 600)
        names = ['nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa']
        images = {str(ROOT / 'bin' / name): digest(ROOT / 'bin' / name) for name in names}
        save('images-before.json', images)
        (OUT / 'images').mkdir()
        for name in names:
            shutil.copyfile(ROOT / 'bin' / name, OUT / 'images' / name)
        execute('focused', ['python3', '-m', 'unittest', '-v', 'tests.test_compound_list_dispatch'], 1800)
        execute('contracts-and-neighbors', common + [
            'test-eval-legacy-record-lists', 'test-carrier-legacy-list-values',
            'test-eval-legacy-list-free', 'test-carrier-legacy-list-free',
            'test-carrier-scalar-list-values', 'test-eval-enum-list-values',
            'test-cseed-enum-lists', 'test-vm-list-intrinsics',
            'test-vm-heap-allocation-sanitizers'], 1800)
        for name in ['test_list_intrinsics', 'test_heap_allocation_sanitized']:
            shutil.copyfile(ROOT / 'obj/nanovm' / name, OUT / 'images' / name)
        shutil.copyfile(ROOT / 'tests/nl_types_bool_list.nano', OUT / 'original-boolean-source.nano')
        complete = True
    except BaseException as error:
        state['exception'] = repr(error)
        raise
    finally:
        try:
            after = sources()
            save('sources-after.json', after)
            state['sources_match'] = before is not None and before == after
            tools_after = {str(path): digest(path) for path in tool_paths}
            save('tools-after.json', tools_after)
            state['tools_match'] = tools is not None and tools == tools_after
            images_after = {path: digest(Path(path)) for path in images or {}}
            save('images-after.json', images_after)
            state['images_match'] = images is not None and images == images_after
        except BaseException as error:
            state['guard_exception'] = repr(error)
            complete = False
        state['terminal'] = True
        state['targeted_component_passed'] = bool(complete and state.get('sources_match')
            and state.get('tools_match') and state.get('images_match') and not state.get('exception'))
        artifacts = {str(path.relative_to(OUT)): dict(sha256=digest(path), size=path.stat().st_size)
                     for path in OUT.rglob('*') if path.is_file() and path not in [OUT / 'result.json', OUT / 'artifacts.json']}
        save('artifacts.json', artifacts)
        save('result.json', state)
        if not state.get('exception'):
            assert state['targeted_component_passed']


if __name__ == '__main__':
    main()
