"""I independently read my complete strict Darwin fixture packet without native execution."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

PRODUCT = '2863d2d7fb528d34746915265e4438c984458c48'
PREFIX = '.test_output/darwin-record-fixtures/'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def constants(raw):
    return {target.id: ast.literal_eval(node.value) for node in ast.parse(raw).body
        if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--observer', required=True)
    parser.add_argument('--run', required=True, type=int)
    parser.add_argument('--job-id', required=True, type=int)
    args = parser.parse_args()
    git = lambda *argv, **kw: subprocess.check_output(['git', *argv], cwd=args.repo, **kw)
    metadata = json.loads(args.metadata.read_text())
    job = json.loads(args.job.read_text())
    assert metadata['workflow_run']['id'] == job['run_id'] == args.run
    assert metadata['workflow_run']['head_sha'] == job['head_sha'] == args.observer
    assert job['id'] == args.job_id and job['name'] == 'My original strict record fixtures (Darwin arm64)'
    assert job['status'] == 'completed' and job['conclusion'] == 'success'
    assert metadata['name'] == f'darwin-record-fixtures-{PRODUCT}-{args.observer}' and not metadata['expired']
    packed = args.archive.read_bytes()
    assert len(packed) == metadata['size_in_bytes'] and 'sha256:' + sha(packed) == metadata['digest']
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) and archive.testzip() is None
        assert all(not Path(name).is_absolute() and '..' not in Path(name).parts for name in names)
        files = {name: archive.read(name) for name in names if not name.endswith('/')}
    load = lambda name: json.loads(files[name])
    result = load('result.json')
    assert result['product'] == PRODUCT and result['observer'] == args.observer
    assert result['terminal'] and result['passed'] and result['positive_leak_detected']
    assert all(result[name] for name in ('sources_match', 'tools_match', 'images_match'))
    assert result['accepted_release'] is False and result['complete_executed_host_or_sdk_closure'] is False
    index = load('artifacts.json')
    assert set(index) == set(files) - {'result.json', 'artifacts.json'}
    for name, row in index.items():
        assert row == dict(size=len(files[name]), sha256=sha(files[name]))
    for name, retained in [('ci_darwin_record_fixtures.py', 'observer.py'),
                           ('ci_run_current_copy_census.py', 'ci_run_current_copy_census.py'),
                           ('ci_selfhosted_compound_audit.py', 'ci_selfhosted_compound_audit.py')]:
        api = load(name + '.api.json')
        body = git('show', args.observer + ':scripts/' + name)
        assert files[retained] == base64.b64decode(api['content']) == body
        assert api['path'] == 'scripts/' + name and api['type'] == 'file' and api['size'] == len(body)
        assert api['sha'] == hashlib.sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()
    config_values = constants(files['observer.py'])
    assert config_values['PRODUCT'] == PRODUCT
    assert config_values['TARGETS'] == ['test-env-record-storage', 'test-record-name-copy', 'test-packed-record-copy']
    assert config_values['CFLAGS'] == '-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
    assert config_values['LDFLAGS'] == '-fsanitize=address,undefined -lm -lcrypto'
    sources = load('sources-before.json')
    assert sources == load('sources-after.json')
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
    for name, declared in sources.items():
        end = raw.index(b'\n', offset)
        header = raw[offset:end].split()
        size = int(header[-1])
        body = raw[end + 1:end + 1 + size]
        offset = end + 2 + size
        assert header[0].decode() == tree[name]
        assert declared == dict(git_blob=tree[name], size=size, sha256=sha(body))
    assert offset == len(raw)
    tools = load('tools-before.json')
    assert tools == load('tools-after.json')
    assert set(tools) == {'cc', 'make', 'python3', 'as', 'ld', 'nm', 'compiler-clang', 'compiler-as',
                         'sdk-settings', 'fixture-compiler', 'fixture-asan-runtime'}
    for name, row in tools.items():
        body = files['selected-tools/' + name]
        assert row['size'] == len(body) and row['sha256'] == sha(body)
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
    toolchain = load('fixture-toolchain.json')
    compiler = tools['fixture-compiler']['path']
    assert toolchain['compiler'] == compiler and toolchain['resource_command'] == [compiler, '-print-resource-dir']
    assert toolchain['runtime'] == str(Path(toolchain['resource_dir']) / 'lib/darwin/libclang_rt.asan_osx_dynamic.dylib')
    assert toolchain['resolved_runtime'] == tools['fixture-asan-runtime']['path']
    environment = load('environment.json')
    assert environment == dict(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:abort_on_error=1',
        LSAN_OPTIONS='detect_leaks=1:exitcode=23', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1',
        NANO_RECORD_STORAGE_POISON_LOG=environment['NANO_RECORD_STORAGE_POISON_LOG'])
    assert environment['NANO_RECORD_STORAGE_POISON_LOG'].endswith('/' + PREFIX + 'retired-slot-poison.stderr')
    image_source = git('show', PRODUCT + ':docs/evidence/compound-list-portable-1322-20261202/readback.py')
    image_reader = {'__name__': 'frozen_image_reader'}
    exec(compile(image_source, 'frozen-image.py', 'exec'), image_reader)
    node = next(node for node in ast.parse(image_source).body if isinstance(node, ast.FunctionDef) and node.name == 'image')
    feature_source = ast.get_source_segment(image_source.decode(), node)
    assert feature_source.count('return asan and ubsan') == 1
    feature_source = feature_source.replace('return asan and ubsan', 'return dict(asan=asan, ubsan=ubsan)')
    feature_reader = {'struct': image_reader['struct']}
    exec(compile(feature_source, 'frozen-features.py', 'exec'), feature_reader)
    images = load('images-before.json')
    assert images == load('images-after.json') and len(images) == 4
    assert set(Path(name).name for name in images) == {'positive-leak', 'test_env_record_storage', 'test_record_name_copy', 'test_packed_record_copy'}
    for name, digest in images.items():
        body = files['images/' + Path(name).name]
        assert sha(body) == digest
        if name.endswith('/positive-leak'):
            assert feature_reader['image'](body, True)['asan']
        else:
            assert image_reader['image'](body, True) is True
    commands = load('commands.json')
    assert [row['label'] for row in commands] == ['compiler-version', 'positive-leak-build', 'positive-leak-run', 'original-strict-fixtures']
    assert all(not row['timeout'] for row in commands)
    assert commands[0]['argv'] == [compiler, '--version'] and commands[0]['seconds'] == 30
    assert all(commands[index]['exit_code'] == 0 for index in (0, 1, 3))
    assert commands[1]['argv'] == [compiler, '-std=c99', '-Wall', '-Wextra', '-Werror', '-D_GNU_SOURCE',
        '-Isrc', '-g', '-O0', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
        '-fno-omit-frame-pointer', commands[1]['argv'][-3], '-o', commands[2]['argv'][0]]
    assert commands[1]['argv'][-3].endswith('/' + PREFIX + 'positive-leak.c')
    assert commands[1]['seconds'] == commands[2]['seconds'] == 60
    assert files['positive-leak.c'] == constants(files['ci_run_current_copy_census.py'])['POSITIVE_LEAK_SOURCE'].encode()
    assert commands[2]['exit_code'] in (1, 23, -6) and files['positive-leak-run.stdout'] == b''
    assert b'LeakSanitizer: detected memory leaks' in files['positive-leak-run.stderr']
    assert b'Direct leak of 1337 byte(s)' in files['positive-leak-run.stderr']
    assert commands[3]['seconds'] == 600
    assert commands[3]['argv'] == ['make', '-f', 'Makefile.gnu', '-j2', 'CC=' + compiler,
        'CFLAGS=' + config_values['CFLAGS'], 'LDFLAGS=' + config_values['LDFLAGS']] + config_values['TARGETS']
    output = files['original-strict-fixtures.stdout'].decode()
    rows = [json.loads(line) for line in output.splitlines() if line.startswith('{')]
    assert dict(full_page_reentry=True) in rows
    assert [row for row in rows if 'partial_page_detach' in row] == [dict(partial_page_detach=True, reverse=False), dict(partial_page_detach=True, reverse=True)]
    assert [row for row in rows if 'allocation_refusal' in row] == [dict(allocation_refusal=index, aborted=True, injection_observed=True) for index in range(4)]
    assert dict(poisoned_slot_control=True, expected_asan_detection=True) in rows
    assert b'AddressSanitizer' in files['retired-slot-poison.stderr'] and b'use-after-poison' in files['retired-slot-poison.stderr']
    assert [row for row in rows if 'layout_case' in row] == [dict(layout_case=index, canonical=index in (0, 1, 4), single_copy=int(index in (0, 1, 4))) for index in range(8)]
    for row in (dict(empty_and_oversized=2), dict(protected_packed_spans=16), dict(packed_record_copy=1),
                dict(protected_page_cases=129), dict(independent_public_names=129), dict(short_name_copy=1)):
        assert row in rows, row
    assert [row for row in rows if 'alignment_cases' in row] == [dict(alignment_cases=129 * 16 * 16)]
    storage, = [row for row in rows if 'storage_case' in row]
    assert storage['storage_case'] == '1000-wide-copies' and storage['private'] == 1
    assert type(storage['malloc_calls']) is int and 0 < storage['malloc_calls'] < 2000
    for marker in ('I complete my binding storage controls.', 'I complete my record-name copy controls.',
                   'I preserve independent packed record metadata and every fallback.'):
        assert output.count(marker) == 1
    report = dict(product=PRODUCT, observer=args.observer, run=args.run, job=args.job_id,
        artifact=metadata['id'], zip_bytes=len(packed), zip_sha256=sha(packed), members=len(files),
        git_sources=len(sources), selected_tools=len(tools), images=len(images), commands=len(commands),
        actual_direct_leak_detected=True, actual_retired_slot_poison_detected=True,
        accepted_strict_darwin_fixtures=True, accepted_original_emitter=False,
        complete_executed_host_or_sdk_closure=False, accepted_release=False, native_execution=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
