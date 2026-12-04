"""I independently read a complete copy-census packet without executing its native images."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

PRODUCT = 'af4c62e10e2559c49494c393586d046fce39ca8d'
PREFIX = '.test_output/current-copy-census/'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    global PRODUCT
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--observer', required=True)
    p.add_argument('--run', type=int, required=True)
    p.add_argument('--job-id', type=int, required=True)
    p.add_argument('--platform', choices=['linux', 'darwin'], required=True)
    p.add_argument('--product', default=PRODUCT)
    refusal = p.add_mutually_exclusive_group()
    refusal.add_argument('--refused-atomic-bound', action='store_true')
    refusal.add_argument('--refused-sdk-macro', action='store_true')
    refusal.add_argument('--refused-leak-runtime', action='store_true')
    refusal.add_argument('--refused-positive-leak', action='store_true')
    args = p.parse_args()
    assert len(args.product) == 40 and all(c in '0123456789abcdef' for c in args.product)
    PRODUCT = args.product
    refused = args.refused_atomic_bound or args.refused_sdk_macro or args.refused_leak_runtime or args.refused_positive_leak
    darwin = args.platform == 'darwin'
    os_name = 'xcode-27' if darwin else 'ubuntu-latest'
    git = lambda *argv, **kw: subprocess.check_output(['git', *argv], cwd=args.repo, **kw)
    meta = json.loads(args.metadata.read_text())
    job = json.loads(args.job.read_text())
    assert meta['workflow_run']['id'] == job['run_id'] == args.run
    assert meta['workflow_run']['head_sha'] == job['head_sha'] == args.observer
    assert job['id'] == args.job_id and job['name'] == f'My source-bound copy census ({os_name})'
    assert job['status'] == 'completed' and job['conclusion'] == ('failure' if refused else 'success')
    assert meta['name'] == f'current-copy-census-{os_name}-{PRODUCT}-{args.observer}' and not meta['expired']
    packed = args.archive.read_bytes()
    assert len(packed) == meta['size_in_bytes'] and 'sha256:' + sha(packed) == meta['digest']
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) and archive.testzip() is None
        assert all(not Path(name).is_absolute() and '..' not in Path(name).parts for name in names)
        files = {name: archive.read(name) for name in names if not name.endswith('/')}
    load = lambda name: json.loads(files[name])
    result = load('result.json')
    assert result['terminal'] and result['product'] == PRODUCT and result['observer'] == args.observer
    assert result['controls_only'] is not darwin
    assert result['original_shadow_seconds'] == 10 and result['command_seconds'] == 300
    assert result['passed'] is not refused
    assert result['accepted_original_emitter'] is False and result['accepted_release'] is False
    index = load('artifacts.json')
    assert set(index) == set(files) - {'result.json', 'artifacts.json'}
    for name, row in index.items():
        assert row == dict(size=len(files[name]), sha256=sha(files[name]))
    for name, retained in [('ci_run_current_copy_census.py', 'observer.py'),
                           ('ci_current_copy_census.py', 'ci_current_copy_census.py'),
                           ('ci_selfhosted_compound_audit.py', 'ci_selfhosted_compound_audit.py')]:
        api = load(name + '.api.json')
        body = git('show', args.observer + ':scripts/' + name)
        assert files[retained] == base64.b64decode(api['content']) == body
        assert api['path'] == 'scripts/' + name and api['type'] == 'file' and api['size'] == len(body)
        assert api['sha'] == hashlib.sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()
    sources = load('sources-original.json')
    tree = {}
    for row in git('ls-tree', '-r', '-z', PRODUCT).split(b'\0'):
        if row:
            info, path = row.split(b'\t', 1)
            _, kind, oid = info.split()
            if kind == b'blob' and not path.startswith(b'docs/evidence/'):
                tree[path.decode()] = oid.decode()
    assert set(sources) == set(tree)
    raw = git('cat-file', '--batch', input=''.join(PRODUCT + ':' + name + '\n' for name in sources).encode())
    offset = 0
    originals = {}
    for name, declared in sources.items():
        end = raw.index(b'\n', offset)
        header = raw[offset:end].split()
        size = int(header[-1])
        body = raw[end + 1:end + 1 + size]
        offset = end + 2 + size
        assert header[0].decode() == tree[name]
        assert declared == dict(git_blob=tree[name], size=size, sha256=sha(body))
        if name in ('src/env.c', 'src/main.c'):
            originals[name] = body.decode()
    assert offset == len(raw)
    generator = {'__name__': 'frozen_copy_generator'}
    exec(compile(files['ci_current_copy_census.py'], 'frozen-generator.py', 'exec'), generator)
    assert generator['PRODUCT'] == PRODUCT and set(generator['PATHS']) == {'src/env.c', 'src/main.c'}
    overlay = {} if args.refused_sdk_macro else generator['overlay'](originals)
    expected = {name: row['sha256'] for name, row in sources.items()}
    if not args.refused_sdk_macro:
        declaration = load('overlay/overlay.json')
        assert declaration['product'] == PRODUCT and set(declaration['changes']) == set(overlay)
    for name, text in overlay.items():
        assert files['overlay/' + Path(name).name + '.original'] == originals[name].encode()
        assert files['overlay/' + Path(name).name + '.instrumented'] == text.encode()
        assert declaration['changes'][name] == dict(original_sha256=sha(originals[name].encode()), instrumented_sha256=sha(text.encode()))
        expected[name] = sha(text.encode())
    if args.refused_sdk_macro:
        assert not any(name.startswith('overlay/') for name in files)
        assert 'sources-overlay-before.json' not in files
        assert load('sources-overlay-after.json') == expected
    else:
        assert files['overlay/control.c'] == (generator['FEATURE'] + '#include "nanolang.h"\n' + generator['COUNTERS'] + generator['CONTROL']).encode()
        assert load('sources-overlay-before.json') == load('sources-overlay-after.json') == expected
    tools = load('tools-before.json')
    assert tools == load('tools-after.json')
    separate_counter = result.get('separate_counter_compiler', False)
    assert not separate_counter or darwin
    assert set(tools) == {'cc', 'make', 'python3', 'as', 'ld', 'nm'} | ({'compiler-clang', 'compiler-as', 'sdk-settings'} if darwin else set()) | ({'counter-compiler', 'counter-asan-runtime'} if separate_counter else set())
    for name, row in tools.items():
        body = files['selected-tools/' + name]
        assert row['size'] == len(body) and row['sha256'] == sha(body)
    if darwin:
        pins = {'__name__': 'frozen_capture_pins'}
        exec(compile(git('show', PRODUCT + ':scripts/ci_select_capture_clang.py'), 'frozen-pins.py', 'exec'), pins)
        config = load('capture-provisioning.json')
        assert config['sdk_root'] == str(pins['SDK']) and config['sdk_version'] == pins['SDK_VERSION']
        assert sha(files['selected-tools/sdk-settings']) == config['sdk_settings_sha256']
        assert load('selected-tools/sdk-settings')['Version'] == pins['SDK_VERSION']
        for name, digest in pins['PINS'].items():
            assert tools['compiler-' + name]['sha256'] == config['tools'][name]['sha256'] == digest
            assert tools['compiler-' + name]['path'] == config['tools'][name]['path']
        assert tools['cc']['sha256'] == config['wrappers']['cc']['sha256']
        assert files['selected-tools/cc'].decode().splitlines()[1:] == pins['wrapper_source'](Path(config['tools']['clang']['path'])).splitlines()[1:]
    assert result['tools_match'] and result['images_match']
    if args.refused_sdk_macro:
        # I preserve the unset-overlay provider flag while independently checking every original input above.
        assert result['sources_match'] is False
    else:
        assert result['sources_match']
    image_reader = {'__name__': 'frozen_image_reader'}
    image_source = git('show', PRODUCT + ':docs/evidence/compound-list-portable-1322-20261202/readback.py')
    exec(compile(image_source, 'frozen-image.py', 'exec'), image_reader)
    import ast
    image_node = next(n for n in ast.parse(image_source).body if isinstance(n, ast.FunctionDef) and n.name == 'image')
    feature_source = ast.get_source_segment(image_source.decode(), image_node)
    assert feature_source.count('return asan and ubsan') == 1
    feature_source = feature_source.replace('return asan and ubsan', 'return dict(asan=asan, ubsan=ubsan)')
    feature_reader = {'struct': image_reader['struct']}
    exec(compile(feature_source, 'frozen-image-features.py', 'exec'), feature_reader)
    positive_features = None
    images = load('images-before.json')
    assert images == load('images-after.json')
    for name, digest in images.items():
        member = name.removeprefix(PREFIX) if name.startswith(PREFIX) else 'images/' + Path(name).name
        body = files[member]
        assert sha(body) == digest
        if name.endswith('/positive-leak'):
            positive_features = feature_reader['image'](body, darwin)
            assert positive_features['asan']
        else:
            assert image_reader['image'](body, darwin) == name.endswith('/control-san')
    commands = load('commands.json')
    assert len({r['label'] for r in commands}) == len(commands)
    assert all(not r['timeout'] for r in commands)
    for command in commands:
        admission = load(command['label'] + '-admission.json')
        assert len(admission['disks']) == 3
        assert all(row['free'] >= 20 * 1024**3 and row['free'] / row['total'] >= .10 for row in admission['disks'])
        assert admission['memory']['MemAvailable'] / admission['memory']['MemTotal'] > .10
    by_name = {r['label']: r for r in commands}
    summaries = {}
    if args.refused_sdk_macro:
        assert darwin and not images and result['run_count'] == 0
        assert [r['label'] for r in commands] == ['original-tools', 'original-boundary-controls']
        assert commands[0]['exit_code'] == 0 and commands[1]['exit_code'] == 2
        assert b"'memcpy' macro redefined" in files['original-boundary-controls.stderr']
        assert b'[-Werror,-Wmacro-redefined]' in files['original-boundary-controls.stderr']
        assert b'I complete my binding storage controls.' in files['original-boundary-controls.stdout']
        assert b'I complete my record-name copy controls.' in files['original-boundary-controls.stdout']
        assert 'census.stderr' not in files and 'control-run-normal.stdout' not in files
    elif args.refused_atomic_bound:
        assert not darwin and not images and result['run_count'] == 0
        assert [r['label'] for r in commands] == ['generate-overlay', 'control-build-normal']
        assert commands[0]['exit_code'] == 0 and commands[1]['exit_code'] == 1
        assert '-std=c99' in commands[1]['argv'] and '-Werror' in commands[1]['argv']
        assert b'variably modified' in files['control-build-normal.stderr'] and b'NLCopyAtomic' in files['control-build-normal.stderr']
        assert 'control-normal' not in files and 'control-run-normal.stdout' not in files
    else:
        allowed_failures = {'census', 'control-run-san'} if args.refused_leak_runtime else {'census'}
        if separate_counter:
            allowed_failures.add('positive-leak-run')
        assert all(r['exit_code'] == 0 for r in commands if r['label'] not in allowed_failures)
        sanitizer = load('sanitizer-environment.json')
        expected_sanitizer = dict(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:abort_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        if result.get('explicit_lsan_options', False):
            expected_sanitizer['LSAN_OPTIONS'] = 'detect_leaks=1:exitcode=23'
        assert sanitizer == expected_sanitizer
        if separate_counter:
            toolchain = load('counter-toolchain.json')
            assert toolchain['compiler_argv'] == [tools['counter-compiler']['path']]
            assert toolchain['resource_command'] == toolchain['compiler_argv'] + ['-print-resource-dir']
            assert toolchain['reported_runtime'] == str(Path(toolchain['resource_dir']) / 'lib/darwin/libclang_rt.asan_osx_dynamic.dylib')
            assert toolchain['resolved_runtime'] == tools['counter-asan-runtime']['path']
            positive = by_name['positive-leak-run']
            assert positive['seconds'] == 60
            if args.refused_positive_leak:
                assert not result.get('positive_leak_detected', False)
                assert positive['exit_code'] == 0 and files['positive-leak-run.stderr'] == b''
            else:
                assert result['positive_leak_detected'] is True
                assert positive['exit_code'] in (1, 23, -6)
                assert b'LeakSanitizer: detected memory leaks' in files['positive-leak-run.stderr']
                assert b'Direct leak of 1337 byte(s)' in files['positive-leak-run.stderr']
            assert files['positive-leak-run.stdout'] == b''
            build = by_name['positive-leak-build']
            assert build['argv'][0] == tools['counter-compiler']['path']
            assert all(flag in build['argv'] for flag in ('-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer'))
            import ast
            assignments = [n for n in ast.parse(files['observer.py']).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'POSITIVE_LEAK_SOURCE' for t in n.targets)]
            assert len(assignments) == 1
            assert files['positive-leak.c'] == ast.literal_eval(assignments[0].value).encode()
        controller = {'__name__': 'frozen_census_events'}
        # I reuse only the frozen decoder, without importing or executing its controller.
        import ast
        node = next(n for n in ast.parse(files['observer.py']).body if isinstance(n, ast.FunctionDef) and n.name == 'events')
        controller['json'] = json
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'frozen-events.py', 'exec'), controller)
        decode = controller['events']
        expected_sizes = {n: 1 for n in (0, 1, 16, 17, 32, 33, 64, 65, 128, 129, 1024, 16384)}
        expected_sizes[16385] = 2
        profiles = () if args.refused_positive_leak else (('normal',) if args.refused_leak_runtime else ('normal', 'san'))
        for profile in profiles:
            build = by_name['control-build-' + profile]
            if separate_counter:
                assert build['argv'][0] == tools['counter-compiler']['path']
            assert build['seconds'] == by_name['control-run-' + profile]['seconds'] == 60
            assert '-std=c99' in build['argv'] and '-Werror' in build['argv'] and '-DNDEBUG' not in build['argv']
            assert build['argv'][-3].endswith('/' + PREFIX + 'overlay/control.c') and build['argv'][-2] == '-o'
            assert [build['argv'][-1]] == by_name['control-run-' + profile]['argv']
            if profile == 'san':
                assert all(flag in build['argv'] for flag in ('-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer'))
            rows = decode(files['control-run-' + profile + '.stderr'])
            groups = []
            for row in rows:
                if row['event'] == 'copy-census-terminal':
                    groups.append([row])
                else:
                    assert groups
                    groups[-1].append(row)
            assert len(groups) == 2
            for group in groups:
                terminal = group[0]
                assert terminal['reaped'] and terminal['exact_size_limit'] == 16384 and terminal['value_bytes'] == 32
                assert terminal['pid'] == by_name['control-run-' + profile]['pid'] and terminal['pid'] != terminal['child_pid']
                sizes = [r for r in group if r['event'] == 'copy-census-size']
                assert len(sizes) == 39
                for kind in ('packed-characters', 'ordinary-characters', 'private-requested'):
                    subset = [r for r in sizes if r['kind'] == kind]
                    assert len(subset) == 13 and {r['bytes']: r['count'] for r in subset} == expected_sizes
                    assert all(r['tail'] == (r['bytes'] > 16384) for r in subset)
                assert [r for r in group if r['event'] == 'copy-census-fields'] == [dict(event='copy-census-fields', raw=4, string=5, function=6, struct=7)]
            assert b'I retain exact histogram and field observations after normal and killed children.' in files['control-run-' + profile + '.stdout']
        if args.refused_positive_leak:
            assert darwin and separate_counter and result['run_count'] == 0 and len(images) == 10
            assert set(by_name) == {'original-tools', 'original-boundary-controls', 'generate-overlay',
                'counter-compiler-version', 'positive-leak-build', 'positive-leak-run'}
            assert 'census.stderr' not in files and 'control-run-normal.stdout' not in files
        elif args.refused_leak_runtime:
            assert darwin and result['run_count'] == 0 and len(images) == 10
            assert set(by_name) == {'original-tools', 'original-boundary-controls', 'generate-overlay',
                'control-build-normal', 'control-run-normal', 'control-symbols-normal', 'control-build-san', 'control-run-san'}
            command = by_name['control-run-san']
            assert command['exit_code'] == -6 and command['seconds'] == 60
            assert files['control-run-san.stdout'] == b''
            expected_error = f"=={command['pid']}==AddressSanitizer: detect_leaks is not supported on this platform."
            assert files['control-run-san.stderr'].decode().strip() == expected_error
            assert image_reader['image'](files['control-san'], True) is True
            assert all(flag in by_name['control-build-san']['argv'] for flag in
                ('-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer'))
            assert 'census.stderr' not in files
        elif darwin:
            assert result['run_count'] == 1 and by_name['census']['seconds'] == 300
            invocation = load('invocation.json')
            assert invocation['environment']['NANO_SHADOW_TIMEOUT_SECONDS'] is None and invocation['environment']['NANO_SHADOW_TRACE'] is None
            assert invocation['environment']['NANO_SHADOW_PHASE_TRACE'] == '1'
            assert invocation['argv'] == by_name['census']['argv']
            root = Path(invocation['cwd'])
            assert invocation['argv'] == [str(root / 'bin/nanoc_c'), str(root / 'tests/selfhost_shadow_emitter.nano'),
                '-o', str(root / PREFIX / 'emitter')]
            for name in ('original-boundary-controls', 'instrumented-boundary-controls'):
                assert by_name[name]['seconds'] == 600
                assert by_name[name]['argv'][-3:] == ['test-env-record-storage', 'test-record-name-copy', 'test-packed-record-copy']
            for name in ('original-tools', 'instrumented-tools', 'original-boundary-controls', 'instrumented-boundary-controls'):
                assert [argument for argument in by_name[name]['argv'] if argument.startswith('CC=')] == ['CC=' + (invocation['environment']['CC'] or 'cc')]
            rows = decode(files['census.stderr'])
            assert rows == load('events.json')
            start, = [r for r in rows if r['event'] == 'cseed-shadow-phase' and r['phase'] == 'dispatch-start']
            status, = [r for r in rows if r['event'] == 'cseed-shadow-phase' and r['phase'] == 'supervisor-status']
            terminal, = [r for r in rows if r['event'] == 'copy-census-terminal']
            assert status['reaped'] and terminal['reaped'] and not status['clock_failure']
            assert start['pid'] == status['child_pid'] == terminal['child_pid']
            assert terminal['pid'] == status['pid'] == by_name['census']['pid']
            assert start['value'] == status['deadline_seconds'] == 10 and terminal['value_bytes'] == 32
            assert terminal['exact_size_limit'] == 16384 and start['clock_ok']
            assert status['completed'] or (status['signal'] in (9, 14) and (status['parent_timeout'] or status['signal'] == 14))
            summaries['supervisor'] = status
            summaries['command_exit_code'] = by_name['census']['exit_code']
            for kind in ('packed-characters', 'ordinary-characters', 'private-requested'):
                bins = [r for r in rows if r['event'] == 'copy-census-size' and r['kind'] == kind]
                assert len({r['bytes'] for r in bins}) == len(bins)
                assert all(r['count'] > 0 and r['tail'] == (r['bytes'] > 16384) for r in bins)
                assert all(type(r['bytes']) is int and 0 < r['bytes'] <= 16385 and
                    type(r['count']) is int and r['count'] < 2**64 for r in bins)
                if kind == 'private-requested':
                    assert all(not r['tail'] for r in bins)
                summaries[kind] = dict(bins=bins, observations=sum(r['count'] for r in bins),
                    exact_bytes=sum(r['bytes'] * r['count'] for r in bins if not r['tail']),
                    larger_span_observations=sum(r['count'] for r in bins if r['tail']))
            assert summaries['packed-characters']['observations'] > 0
            summaries['fields'], = [r for r in rows if r['event'] == 'copy-census-fields']
            assert set(summaries['fields']) == {'event', 'raw', 'string', 'function', 'struct'}
            assert all(type(summaries['fields'][name]) is int and 0 <= summaries['fields'][name] < 2**64
                for name in ('raw', 'string', 'function', 'struct'))
            hosts = load('hosts-after.json')
            assert all(hosts[n] == value for n, value in load('hosts-before.json').items())
            for name, digest in hosts.items():
                body = files['present-hosts/' + digest + '-' + Path(name).name]
                assert sha(body) == digest and image_reader['image'](body, True) is False
        else:
            assert result['run_count'] == 0 and len(images) == 2
    report = dict(product=PRODUCT, observer=args.observer, run=args.run, job=args.job_id,
        platform=args.platform, artifact=meta['id'], zip_bytes=len(packed), zip_sha256=sha(packed),
        members=len(files), git_sources=len(sources), selected_tools=len(tools), images=len(images),
        commands=len(commands), census=summaries, retained_control_build_refusal=args.refused_atomic_bound,
        retained_sdk_macro_refusal=args.refused_sdk_macro,
        retained_leak_runtime_refusal=args.refused_leak_runtime,
        retained_positive_leak_refusal=args.refused_positive_leak,
        positive_probe_image_features=positive_features,
        accepted_counter_controls=not refused,
        accepted_census=darwin and not refused, accepted_original_emitter=False,
        accepted_speedup=False, accepted_physical_memory_or_faults=False,
        complete_executed_host_or_sdk_closure=False, accepted_release=False, native_execution=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('artifact', 'zip_bytes', 'git_sources', 'images', 'accepted_counter_controls', 'accepted_census', 'retained_control_build_refusal')}))


if __name__ == '__main__':
    main()
