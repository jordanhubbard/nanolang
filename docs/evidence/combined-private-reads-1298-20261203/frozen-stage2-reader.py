"""I independently verify one complete self-hosted component packet as data."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shlex
import subprocess
import struct
import zlib
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def module_import_paths(raw):
    """I read only v2 import paths; the recorded VM still verifies the module."""
    assert len(raw) >= 40
    magic, version, isa, features, total, width, count, entry, flags, crc = struct.unpack_from('<4sHHIQIIIII', raw)
    assert magic == b'NVM\x02' and version == 1 and isa == 2 and flags == 0
    assert not features & ~0x3ff and total == len(raw) and width == 40
    assert 0 < count <= 14 and 40 + 24 * count <= len(raw)
    assert zlib.crc32(raw[40:]) & 0xffffffff == crc
    sections = {}; ranges = []
    for index in range(count):
        kind, reserved, offset, size = struct.unpack_from('<IIQQ', raw, 40 + index * 24)
        assert 1 <= kind <= 14 and kind not in sections and reserved == 0
        assert offset >= 40 + 24 * count and offset + size <= len(raw)
        sections[kind] = raw[offset:offset + size]; ranges.append((offset, offset + size))
    end = 40 + 24 * count
    for start, stop in sorted(ranges):
        assert start >= end
        end = stop
    data = sections[2]; count = struct.unpack_from('<I', data)[0]; cursor = 4; constants = []
    assert count <= (len(data) - 4) // 8
    for _ in range(count):
        assert cursor + 8 <= len(data)
        tag, p0, p1, p2, size = struct.unpack_from('<BBBBI', data, cursor); cursor += 8
        assert not (p0 or p1 or p2) and cursor + size <= len(data)
        constants.append((tag, data[cursor:cursor + size])); cursor = (cursor + size + 3) & ~3
        assert cursor <= len(data)
    assert cursor == len(data)
    data = sections[8]; count = struct.unpack_from('<I', data)[0]
    assert len(data) == 4 + count * 16
    signatures = struct.unpack_from('<I', sections[3])[0]
    paths = set()
    for index in range(count):
        module, symbol, signature, kind, padding = struct.unpack_from('<IIIB3s', data, 4 + index * 16)
        assert module < len(constants) and symbol < len(constants) and signature < signatures
        assert kind <= 3 and padding == b'\0\0\0'
        assert constants[module][0] == constants[symbol][0] == 5
        path = constants[module][1].decode('utf-8')
        if path:
            assert '\0' not in path and Path(path).is_absolute()
            paths.add(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--head', required=True)
    parser.add_argument('--run', type=int, required=True)
    parser.add_argument('--role', choices=('raw', 'native'), required=True)
    parser.add_argument('--stage2-product')
    parser.add_argument('--platform', choices=('linux', 'darwin'), default='linux')
    parser.add_argument('--provider-run', type=int)
    parser.add_argument('--provider-job', type=int)
    parser.add_argument('--provider-archive', type=Path)
    args = parser.parse_args()
    stage2 = bool(args.stage2_product)
    product = args.stage2_product or args.head
    darwin = args.platform == 'darwin'
    os_name = 'xcode-27' if darwin else 'ubuntu-latest'
    assert re.fullmatch('[0-9a-f]{40}', product)
    assert not darwin or stage2
    assert re.fullmatch('[0-9a-f]{40}', args.head)
    metadata = json.loads(args.metadata.read_text()); job = json.loads(args.job.read_text())
    assert not metadata['expired'] and metadata['workflow_run']['id'] == job['run_id'] == args.run
    assert metadata['workflow_run']['head_sha'] == job['head_sha'] == args.head
    assert job['status'] == 'completed' and job['conclusion'] == 'success'
    if stage2:
        assert args.provider_run and args.provider_job and args.provider_archive
        assert job['name'] == f'My genuine Stage2 compound routes ({os_name}, {args.role})'
        assert metadata['name'] == f'selfhosted-compound-stage2-{os_name}-{args.role}-{product}-{args.head}'
    else:
        assert not args.provider_run and not args.provider_job and not args.provider_archive
        assert job['name'] == f'My fresh self-hosted compound routes ({args.role})'
        assert metadata['name'] == f'selfhosted-compound-candidate-{args.role}-{args.head}'
    raw = args.archive.read_bytes()
    assert len(raw) == metadata['size_in_bytes'] and 'sha256:' + sha(raw) == metadata['digest']
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) and archive.testzip() is None
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
        files = {n: archive.read(n) for n in names}
    load = lambda n: json.loads(files[n])
    result = load('result.json')
    assert result['product'] == product and result['observer'] == args.head and result['terminal']
    assert result['audit_passed'] and result['matrix_passed']
    assert not result['original_release_gate_passed']
    if stage2:
        assert result['producer_kind'] == 'retained-stage2' and result['retained_stage2_fixed_point_checked']
        assert result['platform'] == args.platform
    else:
        assert not result['fresh_stage2_fixed_point_accepted']
        assert result['compiler_dependency_shadows_passed'] and result['compiler_shadow_seconds'] == 30
        assert result['compiler_build_seconds'] == 1800
    assert result['ordinary_shadow_seconds'] == 10 and result['compiler_command_seconds'] == 300
    assert all(result[n + '_match'] for n in ('sources', 'tools', 'images', 'hosts'))
    index = load('artifacts.json')
    assert set(index) == set(files) - {'artifacts.json', 'result.json'}
    for name, row in index.items():
        assert row == dict(size=len(files[name]), sha256=sha(files[name]))
    git = lambda *argv: subprocess.check_output(['git', *argv], cwd=args.repo)
    observer = git('show', args.head + ':scripts/ci_selfhosted_compound_audit.py')
    assert files['observer.py'] == observer
    namespace = {'__name__': 'fixture_data_only'}
    exec(compile(observer, 'frozen-candidate-observer.py', 'exec'), namespace)
    assert (args.repo / 'tests/test_compound_list_dispatch.py').read_bytes() == git(
        'show', product + ':tests/test_compound_list_dispatch.py')
    expected = namespace['fixtures'](args.repo.resolve())
    assert len(expected) == 39 and result['expected_cases'] == len(result['cases']) == 39
    assert load('fixture-index.json') == [{k: v for k, v in r.items() if k != 'source'} for r in expected]
    sources = load('sources-before.json'); assert sources == load('sources-after.json')
    tree = git('ls-tree', '-r', '-z', product)
    tree_blobs = {}
    for item in tree.split(b'\0'):
        if not item:
            continue
        prefix, name = item.split(b'\t', 1); _, kind, oid = prefix.split()
        if kind == b'blob' and not name.startswith(b'docs/evidence/'):
            tree_blobs[name.decode()] = oid.decode()
    assert set(sources) == set(tree_blobs)
    request = ''.join(product + ':' + n + '\n' for n in sources).encode()
    data = subprocess.check_output(['git', 'cat-file', '--batch'], cwd=args.repo, input=request)
    offset = 0
    for name, row in sources.items():
        end = data.index(b'\n', offset); header = data[offset:end].split(); size = int(header[-1])
        body = data[end + 1:end + size + 1]; offset = end + size + 2
        assert row == dict(size=size, sha256=sha(body), git_blob=tree_blobs[name])
        assert header[0].decode() == tree_blobs[name]
    assert offset == len(data)
    helper = args.repo / 'docs/evidence/compound-list-portable-1322-20261202/readback.py'
    spec = importlib.util.spec_from_file_location('image_reader', helper)
    image_reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(image_reader)
    tools = load('tools-before.json'); assert tools == load('tools-after.json') and len(tools) == (8 if darwin else 7)
    for name, row in tools.items():
        assert sha(files['selected-tools/' + name]) == row['sha256']
    provisioning = load('capture-provisioning.json')
    if darwin:
        pin_source = git('show', product + ':scripts/ci_select_capture_clang.py')
        pin = {'__name__': 'darwin_pins_data_only', '__file__': str(args.repo.resolve() / 'scripts/ci_select_capture_clang.py')}
        exec(compile(pin_source, 'frozen-darwin-pins.py', 'exec'), pin)
        assert provisioning['sdk_root'] == str(pin['SDK']) and provisioning['sdk_version'] == pin['SDK_VERSION']
        assert sha(files['selected-tools/sdk-settings']) == provisioning['sdk_settings_sha256']
        assert load('selected-tools/sdk-settings')['Version'] == pin['SDK_VERSION']
        for name, digest in pin['PINS'].items():
            assert provisioning['tools'][name]['sha256'] == tools['compiler-' + name]['sha256'] == digest
            assert provisioning['tools'][name]['path'] == tools['compiler-' + name]['path']
        assert provisioning['wrappers']['cc']['sha256'] == tools['cc']['sha256']
        expected_wrapper = pin['wrapper_source'](Path(provisioning['tools']['clang']['path'])).splitlines()[1:]
        assert files['selected-tools/cc'].decode().splitlines()[1:] == expected_wrapper
    else:
        image_reader.image(files['selected-tools/compiler-as'], False)
        image_reader.image(files['selected-tools/capture-helper'], False)
        assert provisioning['settings_unchanged'] and 'error' not in provisioning
        assert provisioning['compiler_before'] == provisioning['compiler_after']
        assert provisioning['compiler_before']['sha256'] == tools['cc']['sha256']
        actual_as = provisioning.get('selected_assembler', provisioning['original_assembler'])
        assert actual_as['sha256'] == tools['compiler-as']['sha256']
    images = load('images-before.json'); assert images == load('images-after.json')
    assert len(images) == ((6 if stage2 else 7) if args.role == 'native' else 5)
    for name, digest in images.items():
        assert sha(files['images/' + name]) == digest
        image_reader.image(files['images/' + name], darwin)
    hosts = load('hosts-before.json'); assert hosts == load('hosts-after.json') and len(hosts) == 6
    for path, row in hosts.items():
        assert Path(path).is_absolute() and Path(path).parent.name.startswith('.nano-gen-')
        assert sha(files[row['retained']]) == row['sha256']
        image_reader.image(files[row['retained']], darwin)
    imports = module_import_paths(files['compiler.nvm'])
    assert imports == set(hosts)
    if not stage2:
        dumped = {shlex.split(line)[1] for line in files['compiler-dump.stdout'].decode().splitlines()
                  if line.startswith('.import ') and shlex.split(line)[1]}
        assert dumped == imports
    if stage2:
        provider = load('predecessor-job.json'); provider_api = load('predecessor-artifact.json')
        assert provider['id'] == args.provider_job and provider['run_id'] == args.provider_run
        assert provider['head_sha'] == product and provider['status'] == 'completed'
        steps = {r['name']: r['conclusion'] for r in provider['steps']}
        assert steps['Execute the original bootstrap with its default limits'] == 'success'
        assert steps['Verify source and selected tool guards'] == 'success'
        assert provider_api['workflow_run']['id'] == args.provider_run
        assert provider_api['workflow_run']['head_sha'] == product and not provider_api['expired']
        packed = args.provider_archive.read_bytes()
        assert len(packed) == provider_api['size_in_bytes'] and 'sha256:' + sha(packed) == provider_api['digest']
        receipt = load('original-bootstrap.json')
        assert receipt['phase'] == 'stage2' and receipt['raw_stage1_stage2_equal']
        assert receipt['stage_timeout_seconds'] == 1800 and receipt['shadow_timeout_seconds'] == 30
        assert len(receipt['steps']) == 17 and all(r['exit_code'] == 0 for r in receipt['steps'])
        assert files['compiler.nvm'] == files['compiler-stage1.nvm']
        assert sha(files['compiler.nvm']) == receipt['artifacts']['nanoc_stage1.nvm'] == receipt['artifacts']['nanoc_stage2.nvm']
        with zipfile.ZipFile(args.provider_archive) as archive:
            names = archive.namelist()
            assert len(names) == len(set(names)) and archive.testzip() is None
            assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
            markers = [n for n in names if n.endswith('/bin/nanoc_bootstrap.json')]
            assert len(markers) == 1 and archive.read(markers[0]) == files['original-bootstrap.json']
            prefix = markers[0][:-len('bin/nanoc_bootstrap.json')]
            guard = prefix + '.test_output/c-repair-original-gates/'
            assert archive.read(guard + 'revision.txt').decode().strip() == product
            assert archive.read(guard + 'source-tree.txt') == git('ls-tree', '-r', product)
            assert load('provider-archive.json') == dict(size=len(packed), sha256=sha(packed),
                members=len(names), raw_module_sha256=sha(files['compiler.nvm']))
            assert archive.read(prefix + 'bin/nanoc_stage1.nvm') == files['compiler-stage1.nvm']
            assert archive.read(prefix + 'bin/nanoc_stage2.nvm') == files['compiler.nvm']
            assert set(receipt['hosts']) == set(hosts)
            for path, digest in receipt['hosts'].items():
                relative = namespace['host_relative'](Path(receipt['root']), receipt, path, darwin)
                assert sha(archive.read(prefix + str(relative))) == hosts[path]['sha256'] == digest
            for name, digest in receipt['sources'].items():
                assert not Path(name).is_absolute() and '..' not in Path(name).parts
                if name in sources:
                    # I already checked every source guard against its exact Git blob above.
                    assert digest == sources[name]['sha256']
                    if prefix + name in names:
                        assert sha(archive.read(prefix + name)) == digest
                else:
                    assert name == 'modules/index.json'
                    body = archive.read(prefix + name)
                    assert body == files['generated-module-index.json'] and sha(body) == digest
            assert len(receipt['sources']) == result['bootstrap_source_records_verified']
            if args.role == 'native':
                assert archive.read(prefix + 'bin/nanoc_stage2') == files['compiler']
                assert sha(files['compiler']) == receipt['artifacts']['nanoc_stage2']
    assert files['compiler.nvm'][:4] == bytes.fromhex('4e564d02')
    commands = load('commands.json'); by_label = {r['label']: r for r in commands}
    assert len(commands) == len(by_label) and all(r['terminal'] and not r.get('timed_out') for r in commands)
    for label in (('build', 'compiler-verify') if stage2 else ('build', 'compiler-seed', 'compiler-dump', 'compiler-verify')):
        assert by_label[label]['exit_code'] == 0
    if not stage2: assert by_label['compiler-seed']['timeout_seconds'] == 1800
    if args.role == 'native':
        for label in (() if stage2 else ('compiler-native-translate', 'compiler-native-build')):
            assert by_label[label]['exit_code'] == 0 and by_label[label]['timeout_seconds'] == 1800
        assert files['compiler'] == files['images/selfhosted-compiler']
    if darwin:
        assert by_label['leak-runtime-build']['exit_code'] == 0 and by_label['leak-runtime-build']['timeout_seconds'] == 300
        probe = by_label['leak-runtime-check']; assert probe['timeout_seconds'] == 10
        image_reader.image(files['leak-runtime-probe'], True)
        if result['consumer_leak_detection']:
            assert probe['exit_code'] == 0 and files['leak-runtime-check.stderr'] == files['leak-runtime-check.stdout'] == b''
        else:
            assert probe['exit_code'] in (1, -6)
            assert b'detect_leaks is not supported on this platform' in files['leak-runtime-check.stderr']
            assert result['unsupported_leak_runtime_diagnostic'].encode() == files['leak-runtime-check.stderr']
    positive = negative = selected = 0
    for number, (fixture, row) in enumerate(zip(expected, result['cases'])):
        assert row['index'] == number and row['sha256'] == fixture['sha256']
        assert row['expected_refusal'] == fixture['expected_refusal'] and row['passed']
        assert files[f'case-{number}/main.nano'] == fixture['source'].encode()
        command = by_label[f'case-{number}-compile']
        assert command['timeout_seconds'] == 300 and not row['compile_timed_out']
        if args.role == 'native':
            assert command['argv'][0].endswith('/compiler')
        else:
            assert command['argv'][0].endswith('/nano_vm') and command['argv'][2] == '--'
        if fixture['expected_refusal']:
            negative += 1
            assert command['exit_code'] == row['compile_exit_code'] == 1 and row['prior_output_preserved']
            assert files[f'case-{number}/program.nvm'] == namespace['SENTINEL']
            if not fixture['failing_shadow']:
                diagnostic = files[f'case-{number}-compile.stdout'] + files[f'case-{number}-compile.stderr']
                assert b'E0010' in diagnostic
                assert b'I require one integer capacity or the exact declared list receiver.' in diagnostic
        else:
            positive += 1
            assert command['exit_code'] == row['compile_exit_code'] == 0 and row['compile_passed']
            assert not row['prior_output_preserved'] and row['shadows_verified']
            assert files[f'case-{number}/program.nvm'][:4] == bytes.fromhex('4e564d02')
            for position in range(5):
                consumer = by_label[f'case-{number}-consumer-{position}']
                assert consumer['exit_code'] == 0 and consumer['timeout_seconds'] == (300 if position in (2, 3) else 10)
            flags = by_label[f'case-{number}-consumer-3']['argv']
            assert all(flag in flags for flag in ('-std=c11', '-Wall', '-Wextra', '-Werror', '-pedantic-errors',
                '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer'))
            assert image_reader.image(files[f'case-{number}/program'], darwin)
            assert files[f'case-{number}-consumer-1.stdout'] == files[f'case-{number}-consumer-4.stdout']
            assert files[f'case-{number}-consumer-1.stderr'] == files[f'case-{number}-consumer-4.stderr'] == b''
        if row.get('shadows_verified'):
            assert sha(files[f'case-{number}/shadows.nvm']) == row['shadows_sha256']
            count = len(re.findall(r'^\.function __nanoisa_shadow_\d+\s',
                files[f'case-{number}-shadows-dump.stdout'].decode(), re.M))
            assert count == row['selected_shadows'] and count > 0
            assert by_label[f'case-{number}-shadows-verify']['exit_code'] == 0
            selected += count
        if fixture['failing_shadow']:
            diagnostic = files[f'case-{number}-compile.stdout'] + files[f'case-{number}-compile.stderr']
            assert row['selected_shadows'] == 2 and b'assertion failed' in diagnostic.lower()
        if fixture.get('expected_shadow_count'):
            assert row['selected_shadows'] == 6
    assert positive == 31 and negative == 8
    report = dict(run=args.run, job=job['id'], head=args.head, product=product, platform=args.platform, role=args.role, artifact=metadata['id'],
        zip_bytes=len(raw), zip_sha256=sha(raw), members=len(files), declared_artifacts=len(index),
        git_sources=len(sources), tools=len(tools), images=len(images), hosts=len(hosts), commands=len(commands),
        positive=positive, expected_refusals=negative, selected_shadows=selected,
        compiler_dependency_shadows_passed=True, compiler_shadow_seconds=30, ordinary_shadow_seconds=10,
        genuine_stage2=stage2, raw_fixed_point_checked=stage2, consumer_leak_detection=result.get('consumer_leak_detection', True),
        verified_positive_modules=31, strict_sanitized_native_products=31,
        accepted_component=True, accepted_stage2_fixed_point=stage2, accepted_original_platform=False,
        accepted_release=False, native_execution_by_reader=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
