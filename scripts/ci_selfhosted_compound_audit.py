#!/usr/bin/env python3
"""I audit unchanged self-hosted compound-list routes on a hosted worker."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import time
import unittest
import zipfile

PRODUCT = 'bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4'
RUN = 47013148082
JOB = 143935866843
SENTINEL = b'I retain my previous self-hosted compound-list module.\n'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def fixtures(root):
    """I enumerate existing fixture data; I do not count this as a test run."""
    sys.path.insert(0, str(root))
    cls = importlib.import_module('tests.test_compound_list_dispatch').CompoundListDispatch
    collected = {}
    for method in unittest.defaultTestLoader.getTestCaseNames(cls):
        if method in ('test_original_boolean_list_fixture', 'test_unreachable_list_imports'):
            continue
        case = cls(method)
        def collect(source, *, reject=None, assembly=False):
            assert not assembly
            key = sha(source.encode())
            row = collected.setdefault(key, dict(source=source, sha256=key,
                expected_refusal=bool(reject), origins=[], failing_shadow=False))
            assert row['expected_refusal'] == bool(reject)
            row['origins'].append(method)
            row['failing_shadow'] |= method == 'test_failing_declared_shadow_preserves_output'
        case.check = collect
        case.check_vm = collect
        getattr(case, method)()
        case.doCleanups()
    source = (root / 'tests/nl_types_bool_list.nano').read_text()
    key = sha(source.encode())
    assert key not in collected
    collected[key] = dict(source=source, sha256=key, expected_refusal=False,
        origins=['test_original_boolean_list_fixture'], failing_shadow=False,
        expected_shadow_count=6)
    rows = list(collected.values())
    assert len(rows) == 39 and sum(not row['expected_refusal'] for row in rows) == 31
    return rows


def native_image(raw, darwin=False):
    if darwin:
        assert raw[:4] == bytes.fromhex('cffaedfe') and struct.unpack_from('<I', raw, 4)[0] == 0x0100000c
    else:
        assert raw[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<H', raw, 18)[0] == 62


def memory_admission():
    if sys.platform != 'darwin':
        return {line.split(':')[0]: int(line.split()[1]) * 1024
                for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith(('MemTotal:', 'MemAvailable:'))}
    total = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=30))
    report = subprocess.check_output(['vm_stat'], text=True, timeout=30)
    page = int(re.search(r'page size of (\d+) bytes', report).group(1))
    pages = {m.group(1): int(m.group(2)) for m in re.finditer(r'^(Pages [^:]+):\s+(\d+)\.', report, re.M)}
    available = sum(pages[n] for n in ('Pages free', 'Pages inactive', 'Pages speculative')) * page
    return dict(MemTotal=total, MemAvailable=available, vm_stat=report, page_size=page)


def admission(root, out):
    disks = []
    for path in (root, Path(os.environ['RUNNER_TEMP']), Path('/tmp')):
        usage = shutil.disk_usage(path)
        disks.append(dict(path=str(path), free=usage.free, total=usage.total))
    memory = memory_admission()
    save(out / 'admission.json', dict(disks=disks, memory=memory))
    assert all(r['free'] >= 20 * 1024**3 and r['free'] / r['total'] >= .10 for r in disks)
    assert memory['MemAvailable'] / memory['MemTotal'] > .10


def source_guard(root):
    rows = {}
    tree = subprocess.check_output(['git', 'ls-tree', '-r', '-z', PRODUCT], cwd=root)
    for item in tree.split(b'\0'):
        if not item:
            continue
        metadata, raw_name = item.split(b'\t', 1)
        _, kind, oid = metadata.split()
        name = raw_name.decode()
        if kind != b'blob' or name.startswith('docs/evidence/'):
            continue
        raw = (root / name).read_bytes()
        assert hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest() == oid.decode(), name
        rows[name] = dict(git_blob=oid.decode(), sha256=sha(raw), size=len(raw))
    return rows


def api(path):
    return json.loads(subprocess.check_output(['gh', 'api', path], timeout=60))


def predecessor(out, darwin=False):
    events = []
    deadline = time.monotonic() + 45 * 60
    while True:
        try:
            job = api(f'repos/jordanhubbard/nanolang/actions/jobs/{JOB}')
            assert job['run_id'] == RUN and job['head_sha'] == PRODUCT
            events.append(dict(time=time.time(), status=job['status'], conclusion=job['conclusion']))
            save(out / 'predecessor-observations.json', events)
            if job['status'] == 'completed':
                save(out / 'predecessor-job.json', job)
                steps = {r['name']: r['conclusion'] for r in job['steps']}
                assert steps['Execute the original bootstrap with its default limits'] == 'success'
                assert steps['Verify source and selected tool guards'] == 'success'
                break
        except (subprocess.SubprocessError, json.JSONDecodeError) as error:
            events.append(dict(time=time.time(), observation_error=repr(error)))
            save(out / 'predecessor-observations.json', events)
        assert time.monotonic() < deadline, 'I stop observation without restarting the original job.'
        time.sleep(45)
    name = 'c-repair-original-' + ('xcode-27' if darwin else 'ubuntu-latest') + '-bootstrap-' + PRODUCT
    rows = api(f'repos/jordanhubbard/nanolang/actions/runs/{RUN}/artifacts?per_page=100')['artifacts']
    selected = [r for r in rows if r['name'] == name]
    assert len(selected) == 1 and not selected[0]['expired']
    metadata = selected[0]
    assert metadata['workflow_run']['id'] == RUN and metadata['workflow_run']['head_sha'] == PRODUCT
    save(out / 'predecessor-artifact.json', metadata)
    return job, metadata



def host_relative(root, receipt, name, darwin=False):
    """I restore only my recorded immutable module generations inside this checkout."""
    original = Path(receipt['root'])
    path = Path(name)
    assert original.is_absolute() and root == original and path.is_absolute()
    relative = path.relative_to(original)
    assert '..' not in relative.parts
    modules = {'compiler_support', 'nanoisa', 'std', 'file_source_inputs',
               'file_source_catalog', 'file_product'}
    suffix = '.dylib' if darwin else '.so'
    assert path.name in {'lib' + module + suffix for module in modules}
    assert path.parent.name.startswith('.nano-gen-')
    assert 'module_build_cache' in receipt
    if receipt['module_build_cache'] is None:
        module = path.name[3:-len(suffix)]
        base = original / 'modules' / module / '.build'
    else:
        base = Path(receipt['module_build_cache'])
        assert base.is_absolute()
        base_relative = base.relative_to(original)
        assert base_relative.parts and '..' not in base_relative.parts
    inside = path.relative_to(base)
    assert inside.parts and '..' not in inside.parts
    return relative


def main():
    global PRODUCT, RUN, JOB
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observer')
    parser.add_argument('--list-fixtures', action='store_true')
    parser.add_argument('--candidate')
    parser.add_argument('--native-driver', action='store_true')
    parser.add_argument('--retained-stage2', action='store_true')
    parser.add_argument('--provider-run', type=int)
    parser.add_argument('--provider-job', type=int)
    args = parser.parse_args()
    root = Path.cwd()
    if args.candidate:
        assert re.fullmatch('[0-9a-f]{40}', args.candidate)
        PRODUCT = args.candidate
    assert not args.native_driver or args.candidate
    if args.retained_stage2:
        assert args.candidate and args.provider_run and args.provider_job
        RUN, JOB = args.provider_run, args.provider_job
    else:
        assert not args.provider_run and not args.provider_job
    darwin = sys.platform == 'darwin'
    cases = fixtures(root)
    if args.list_fixtures:
        print(json.dumps(dict(cases=len(cases), positive=sum(not r['expected_refusal'] for r in cases),
                              negative=sum(r['expected_refusal'] for r in cases))))
        return
    assert os.environ['RUNNER_ENVIRONMENT'] == 'github-hosted'
    assert sys.platform.startswith('linux') or (darwin and args.retained_stage2)
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root).decode().strip() == PRODUCT
    assert not any(os.environ.get(k) for k in ('NANO_SHADOW_TIMEOUT_SECONDS', 'NANO_SHADOW_ROOT_ONLY',
        'NANO_SHADOW_TRACE', 'NANO_CFLAGS', 'NANO_LDFLAGS', 'CFLAGS', 'LDFLAGS'))
    out = root / '.test_output/selfhosted-compound-audit'
    out.mkdir(parents=True, exist_ok=True)
    admission(root, out)
    sources = source_guard(root); save(out / 'sources-before.json', sources)
    commands = []
    result = dict(product=PRODUCT, observer=args.observer, original_run=RUN, original_job=JOB,
        terminal=False, audit_passed=False, original_release_gate_passed=False,
        ordinary_shadow_seconds=10, compiler_command_seconds=300, platform=sys.platform,
        producer_kind='retained-stage2' if args.retained_stage2 else 'fresh-seed' if args.candidate else 'retained-stage2-baseline',
        role='I audit the supported self-hosted driver as raw NanoISA on current NanoVM.',
        complete_sdk_or_host_os_closure=False, expected_cases=len(cases), cases=[],
        consumer_leak_detection=True, consumer_sanitizers=['address', 'undefined'])
    selected = {n: Path(shutil.which(n)).resolve() for n in ('cc', 'make', 'python3', 'as', 'ld')}
    if darwin:
        provisioning = root / '.test_output/retirement/capture-toolchain.json'
        toolchain = json.loads(provisioning.read_text())
        for name, row in toolchain['tools'].items():
            selected['compiler-' + name] = Path(row['path'])
        selected['sdk-settings'] = Path(toolchain['sdk_root']) / 'SDKSettings.json'
        assert sha(selected['sdk-settings'].read_bytes()) == toolchain['sdk_settings_sha256']
        shutil.copyfile(provisioning, out / 'capture-provisioning.json')
    elif args.candidate:
        assembler = subprocess.check_output(['cc', '-print-prog-name=as'], text=True, timeout=30).strip()
        selected['compiler-as'] = Path(shutil.which(assembler)).resolve()
        selected['capture-helper'] = root / 'bin/nano_as_capture.so'
        provisioning = root / '.test_output/capture-assembler-ci/result.json'
        shutil.copyfile(provisioning, out / 'capture-provisioning.json')
    tools = {n: dict(path=str(p), sha256=sha(p.read_bytes())) for n, p in selected.items()}
    save(out / 'tools-before.json', tools)
    (out / 'selected-tools').mkdir()
    for name, path in selected.items():
        shutil.copyfile(path, out / 'selected-tools' / name)
    images = {}
    hosts = {}
    leak_detection = True
    def run(label, argv, seconds, env=None):
        argv = list(map(str, argv))
        row = dict(label=label, argv=argv, timeout_seconds=seconds, terminal=False)
        commands.append(row); save(out / 'commands.json', commands)
        print(json.dumps(dict(command=label, timeout_seconds=seconds)), flush=True)
        start = time.monotonic()
        with (out / (label + '.stdout')).open('wb') as stdout, (out / (label + '.stderr')).open('wb') as stderr:
            proc = subprocess.Popen(argv, cwd=root, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
            row['pid'] = proc.pid
            try:
                row['exit_code'] = proc.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                row['timed_out'] = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                row['exit_code'] = proc.wait(timeout=10)
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=10)
                row.update(terminal=True, elapsed_seconds=time.monotonic() - start)
                save(out / 'commands.json', commands)
        if label == 'compiler-seed' and row['exit_code'] != 0:
            print((out / (label + '.stderr')).read_text(errors='replace')[-12000:], flush=True)
        return row['exit_code'] == 0 and not row.get('timed_out')
    try:
        assert run('build', ['make', '-f', 'Makefile.gnu', '-j2', 'CC=cc',
            'bin/nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa_dump', 'bin/nano_aot_runtime.o'], 600)
        (out / 'images').mkdir()
        for name in ('nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa'):
            data = (root / 'bin' / name).read_bytes()
            native_image(data, darwin)
            images[name] = sha(data); shutil.copyfile(root / 'bin' / name, out / 'images' / name)
        save(out / 'images-before.json', images)
        if darwin:
            probe_source = out / 'leak-runtime-probe.c'
            probe_source.write_text('int main(void) { return 0; }\n')
            assert run('leak-runtime-build', ['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-pedantic-errors',
                '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer',
                probe_source, '-o', out / 'leak-runtime-probe'], 300)
            environment = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:abort_on_error=1',
                UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
            supported = run('leak-runtime-check', [out / 'leak-runtime-probe'], 10, environment)
            diagnostic = (out / 'leak-runtime-check.stderr').read_bytes()
            if not supported:
                assert not commands[-1].get('timed_out') and commands[-1]['exit_code'] in (1, -signal.SIGABRT)
                assert b'detect_leaks is not supported on this platform' in diagnostic
                leak_detection = False
                result['unsupported_leak_runtime_diagnostic'] = diagnostic.decode(errors='replace')
            else:
                assert diagnostic == b'' and (out / 'leak-runtime-check.stdout').read_bytes() == b''
            result['consumer_leak_detection'] = leak_detection
        if args.candidate and not args.retained_stage2:
            result['role'] = ('I audit a fresh C-produced self-hosted seed driver as ' +
                ('a translated native compiler.' if args.native_driver else 'raw NanoISA on current NanoVM.'))
            result['fresh_stage2_fixed_point_accepted'] = False
            seed_environment = dict(os.environ, NANO_SHADOW_TIMEOUT_SECONDS='30')
            assert run('compiler-seed', [root / 'bin/nano_virt', 'src_nano/nanoc_v06.nano',
                '--emit-nvm', '--strip-debug', '-o', out / 'compiler.nvm'], 1800, seed_environment)
            result['compiler_dependency_shadows_passed'] = True
            result['compiler_shadow_seconds'] = 30
            result['compiler_build_seconds'] = 1800
            assert run('compiler-dump', [root / 'bin/nanoisa', 'dump', out / 'compiler.nvm'], 300)
            libraries = sorted({shlex.split(line)[1] for line in (out / 'compiler-dump.stdout').read_text().splitlines()
                if line.startswith('.import ') and shlex.split(line)[1]})
            assert len(libraries) == 6
            assert {Path(n).name for n in libraries} == {'lib' + n + '.so' for n in
                ('compiler_support', 'nanoisa', 'std', 'file_source_inputs', 'file_source_catalog', 'file_product')}
            (out / 'hosts').mkdir()
            for index, name in enumerate(libraries):
                path = Path(name)
                assert path.is_absolute() and path.parent.name.startswith('.nano-gen-')
                assert '..' not in path.relative_to(root).parts
                data = path.read_bytes()
                native_image(data, darwin)
                copied = out / 'hosts' / (str(index) + '-' + path.name); copied.write_bytes(data)
                hosts[str(path)] = dict(sha256=sha(data), retained=str(copied.relative_to(out)))
            if args.native_driver:
                assert run('compiler-native-translate', [root / 'bin/nvm2c', out / 'compiler.nvm', '-o', out / 'compiler.c'], 1800)
                assert run('compiler-native-build', ['cc', '-std=c11', '-O1', out / 'compiler.c',
                    root / 'bin/nano_aot_runtime.o', '-lm', '-rdynamic', '-ldl', '-o', out / 'compiler'], 1800)
                for name, path in [('selfhosted-compiler', out / 'compiler'), ('nano_aot_runtime.o', root / 'bin/nano_aot_runtime.o')]:
                    images[name] = sha(path.read_bytes()); shutil.copyfile(path, out / 'images' / name)
                save(out / 'images-before.json', images)
        else:
            job, metadata = predecessor(out, darwin)
            result['original_job_conclusion'] = job['conclusion']
            archive = root / '.test_output/original-bootstrap-provider.zip'
            with archive.open('wb') as stream:
                subprocess.run(['gh', 'api', f"repos/jordanhubbard/nanolang/actions/artifacts/{metadata['id']}/zip"],
                               stdout=stream, check=True, timeout=900)
            assert archive.stat().st_size == metadata['size_in_bytes']
            assert 'sha256:' + sha(archive.read_bytes()) == metadata['digest']
            with zipfile.ZipFile(archive) as z:
                names = z.namelist()
                assert len(names) == len(set(names)) and z.testzip() is None
                assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
                markers = [n for n in names if n.endswith('/bin/nanoc_bootstrap.json')]
                assert len(markers) == 1
                prefix = markers[0][:-len('bin/nanoc_bootstrap.json')]
                q = json.loads(z.read(markers[0])); save(out / 'original-bootstrap.json', q)
                assert Path(q['root']).resolve() == root.resolve()
                assert q['phase'] == 'stage2' and q['raw_stage1_stage2_equal']
                assert q['stage_timeout_seconds'] == 1800 and q['shadow_timeout_seconds'] == 30
                assert len(q['steps']) == 17 and all(r['exit_code'] == 0 for r in q['steps'])
                one, two = (z.read(prefix + 'bin/' + n) for n in ('nanoc_stage1.nvm', 'nanoc_stage2.nvm'))
                assert one == two and sha(two) == q['artifacts']['nanoc_stage2.nvm']
                (out / 'compiler.nvm').write_bytes(two)
                if args.retained_stage2:
                    (out / 'compiler-stage1.nvm').write_bytes(one)
                    result['retained_stage2_fixed_point_checked'] = True
                    result['role'] = ('I audit genuine retained Stage2 as a native compiler.' if args.native_driver else
                                      'I audit genuine retained Stage2 as raw NanoISA on current NanoVM.')
                source_names = list(q['sources'])
                assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\n' not in n for n in source_names)
                data = subprocess.check_output(['git', 'cat-file', '--batch'], cwd=root,
                    input=''.join(PRODUCT + ':' + n + '\n' for n in source_names).encode())
                offset, generated = 0, []
                for name in source_names:
                    end = data.index(b'\n', offset); header = data[offset:end].split()
                    if len(header) == 2 and header[-1] == b'missing':
                        generated.append(name); raw = z.read(prefix + name); offset = end + 1
                        (out / 'generated-module-index.json').write_bytes(raw)
                    else:
                        assert len(header) == 3
                        size = int(header[-1]); raw = data[end + 1:end + 1 + size]; offset = end + size + 2
                    assert sha(raw) == q['sources'][name], name
                assert offset == len(data) and generated == ['modules/index.json']
                result['bootstrap_source_records_verified'] = len(source_names)
                assert len(q['hosts']) == 6
                assert {Path(n).name for n in q['hosts']} == {'lib' + n + ('.dylib' if darwin else '.so') for n in
                    ('compiler_support', 'nanoisa', 'std', 'file_source_inputs', 'file_source_catalog', 'file_product')}
                (out / 'hosts').mkdir()
                for index, (name, digest) in enumerate(q['hosts'].items()):
                    relative = host_relative(root, q, name, darwin)
                    data = z.read(prefix + str(relative))
                    assert sha(data) == digest
                    native_image(data, darwin)
                    path = root / relative
                    assert not path.exists() or sha(path.read_bytes()) == digest
                    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
                    copied = out / 'hosts' / (str(index) + '-' + path.name); copied.write_bytes(data)
                    hosts[str(path)] = dict(sha256=digest, retained=str(copied.relative_to(out)))
                if args.retained_stage2 and args.native_driver:
                    binary = z.read(prefix + 'bin/nanoc_stage2')
                    assert sha(binary) == q['artifacts']['nanoc_stage2']
                    native_image(binary, darwin)
                    (out / 'compiler').write_bytes(binary); (out / 'compiler').chmod(0o700)
                    (out / 'images/selfhosted-compiler').write_bytes(binary)
                    images['selfhosted-compiler'] = sha(binary)
                    save(out / 'images-before.json', images)
                guard = prefix + '.test_output/c-repair-original-gates/'
                assert z.read(guard + 'revision.txt').decode().strip() == PRODUCT
                assert z.read(guard + 'source-tree.txt') == subprocess.check_output(['git', 'ls-tree', '-r', PRODUCT], cwd=root)
                save(out / 'provider-archive.json', dict(size=archive.stat().st_size, sha256=sha(archive.read_bytes()),
                    members=len(names), raw_module_sha256=sha(two)))
        save(out / 'hosts-before.json', hosts)
        assert run('compiler-verify', [root / 'bin/nano_vm', '--verify-only', out / 'compiler.nvm'], 30)
        save(out / 'fixture-index.json', [{k: v for k, v in r.items() if k != 'source'} for r in cases])
        for index, case in enumerate(cases):
            directory = out / ('case-' + str(index)); directory.mkdir()
            source, module = directory / 'main.nano', directory / 'program.nvm'
            source.write_text(case['source']); module.write_bytes(SENTINEL)
            wrapper = directory / 'shadow-vm'
            wrapper.write_text('#!/bin/sh\nset -e\nif [ "$1" = "--check-shadows" ]; then\n  cp -- "$2" ' +
                shlex.quote(str(directory / 'shadows.nvm')) + '\nfi\nexec ' + shlex.quote(str(root / 'bin/nano_vm')) + ' "$@"\n')
            wrapper.chmod(0o700)
            environment = dict(os.environ, NANO_VM=str(wrapper),
                ASAN_OPTIONS=('detect_leaks=1' if leak_detection else 'detect_leaks=0') + ':halt_on_error=1:abort_on_error=1',
                UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
            driver = [out / 'compiler'] if args.native_driver else [root / 'bin/nano_vm', out / 'compiler.nvm', '--']
            passed = run(f'case-{index}-compile', [*driver, source, '--emit-nvm', '-o', module], 300, environment)
            compile_record = commands[-1]
            row = dict(index=index, sha256=case['sha256'], origins=case['origins'],
                expected_refusal=case['expected_refusal'], compile_passed=passed,
                compile_exit_code=compile_record['exit_code'], compile_timed_out=bool(compile_record.get('timed_out')),
                prior_output_preserved=module.is_file() and module.read_bytes() == SENTINEL, passed=False)
            shadow = directory / 'shadows.nvm'
            if shadow.exists():
                row['shadows_sha256'] = sha(shadow.read_bytes())
                row['shadows_verified'] = run(f'case-{index}-shadows-verify', [root / 'bin/nano_vm', '--verify-only', shadow], 10)
                dumped = run(f'case-{index}-shadows-dump', [root / 'bin/nanoisa', 'dump', shadow], 10)
                if dumped:
                    text = (out / f'case-{index}-shadows-dump.stdout').read_text()
                    row['selected_shadows'] = len(re.findall(r'^\.function __nanoisa_shadow_\d+\s', text, re.M))
            if case['expected_refusal']:
                row['passed'] = compile_record['exit_code'] == 1 and not compile_record.get('timed_out') and row['prior_output_preserved']
                if case['failing_shadow']:
                    diagnostic = ((out / f'case-{index}-compile.stdout').read_bytes() +
                                  (out / f'case-{index}-compile.stderr').read_bytes()).lower()
                    row['passed'] &= bool(row.get('shadows_verified') and row.get('selected_shadows') == 2
                        and b'assertion failed' in diagnostic and b'after 10 seconds' not in diagnostic)
            elif passed and module.is_file() and not row['prior_output_preserved']:
                steps = [([root / 'bin/nano_vm', '--verify-only', module], 10),
                         ([root / 'bin/nano_vm', module], 10),
                         ([root / 'bin/nvm2c', module, '-o', directory / 'program.c'], 300),
                         (['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-pedantic-errors',
                           '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer',
                           directory / 'program.c', '-lm', '-o', directory / 'program'], 300),
                         ([directory / 'program'], 10)]
                row['passed'] = bool(row.get('shadows_verified') and row.get('selected_shadows', 0) > 0)
                for position, (argv, limit) in enumerate(steps):
                    if not run(f'case-{index}-consumer-{position}', argv, limit, environment):
                        row['passed'] = False
                        break
                if 'expected_shadow_count' in case:
                    row['passed'] &= row.get('selected_shadows') == case['expected_shadow_count']
            result['cases'].append(row); save(out / 'result.json', result)
        result['matrix_passed'] = len(result['cases']) == result['expected_cases'] and all(r['passed'] for r in result['cases'])
    except BaseException as error:
        result['exception'] = repr(error)
        raise
    finally:
        after = source_guard(root); save(out / 'sources-after.json', after)
        tool_after = {n: dict(path=str(p), sha256=sha(p.read_bytes())) for n, p in selected.items()}
        save(out / 'tools-after.json', tool_after)
        image_after = {n: sha((out / 'compiler' if n == 'selfhosted-compiler' else root / 'bin' / n).read_bytes()) for n in images}
        save(out / 'images-after.json', image_after)
        host_after = {n: dict(sha256=sha(Path(n).read_bytes()), retained=r['retained']) for n, r in hosts.items()}
        save(out / 'hosts-after.json', host_after)
        result.update(sources_match=sources == after, tools_match=tools == tool_after,
            images_match=images == image_after, hosts_match=hosts == host_after, terminal=True)
        result['audit_passed'] = bool(result.get('matrix_passed') and all(result[n + '_match'] for n in ('sources', 'tools', 'images', 'hosts')))
        save(out / 'result.json', result)
        files = {str(p.relative_to(out)): dict(size=p.stat().st_size, sha256=sha(p.read_bytes()))
                 for p in out.rglob('*') if p.is_file() and p.name not in ('artifacts.json', 'result.json')}
        save(out / 'artifacts.json', files)
    assert result['audit_passed'], 'I retain the failed outcome matrix before proposing a correction.'


if __name__ == '__main__':
    main()
