"""I independently verify one complete fresh self-hosted component packet as data."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shlex
import subprocess
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--head', required=True)
    parser.add_argument('--run', type=int, required=True)
    parser.add_argument('--role', choices=('raw', 'native'), required=True)
    args = parser.parse_args()
    assert re.fullmatch('[0-9a-f]{40}', args.head)
    metadata = json.loads(args.metadata.read_text()); job = json.loads(args.job.read_text())
    assert not metadata['expired'] and metadata['workflow_run']['id'] == job['run_id'] == args.run
    assert metadata['workflow_run']['head_sha'] == job['head_sha'] == args.head
    assert job['status'] == 'completed' and job['conclusion'] == 'success'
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
    assert result['product'] == result['observer'] == args.head and result['terminal']
    assert result['audit_passed'] and result['matrix_passed']
    assert not result['original_release_gate_passed'] and not result['fresh_stage2_fixed_point_accepted']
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
        'show', args.head + ':tests/test_compound_list_dispatch.py')
    expected = namespace['fixtures'](args.repo.resolve())
    assert len(expected) == 39 and result['expected_cases'] == len(result['cases']) == 39
    assert load('fixture-index.json') == [{k: v for k, v in r.items() if k != 'source'} for r in expected]
    sources = load('sources-before.json'); assert sources == load('sources-after.json')
    tree = git('ls-tree', '-r', '-z', args.head)
    tree_blobs = {}
    for item in tree.split(b'\0'):
        if not item:
            continue
        prefix, name = item.split(b'\t', 1); _, kind, oid = prefix.split()
        if kind == b'blob' and not name.startswith(b'docs/evidence/'):
            tree_blobs[name.decode()] = oid.decode()
    assert set(sources) == set(tree_blobs)
    request = ''.join(args.head + ':' + n + '\n' for n in sources).encode()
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
    tools = load('tools-before.json'); assert tools == load('tools-after.json') and len(tools) == 7
    for name, row in tools.items():
        assert sha(files['selected-tools/' + name]) == row['sha256']
    image_reader.image(files['selected-tools/compiler-as'], False)
    image_reader.image(files['selected-tools/capture-helper'], False)
    provisioning = load('capture-provisioning.json')
    assert provisioning['settings_unchanged'] and 'error' not in provisioning
    assert provisioning['compiler_before'] == provisioning['compiler_after']
    actual_as = provisioning.get('selected_assembler', provisioning['original_assembler'])
    assert actual_as['sha256'] == tools['compiler-as']['sha256']
    images = load('images-before.json'); assert images == load('images-after.json')
    assert len(images) == (7 if args.role == 'native' else 5)
    for name, digest in images.items():
        assert sha(files['images/' + name]) == digest
        image_reader.image(files['images/' + name], False)
    hosts = load('hosts-before.json'); assert hosts == load('hosts-after.json') and len(hosts) == 6
    for path, row in hosts.items():
        assert Path(path).is_absolute() and Path(path).parent.name.startswith('.nano-gen-')
        assert sha(files[row['retained']]) == row['sha256']
        image_reader.image(files[row['retained']], False)
    imports = {shlex.split(line)[1] for line in files['compiler-dump.stdout'].decode().splitlines()
               if line.startswith('.import ') and shlex.split(line)[1]}
    assert imports == set(hosts)
    assert files['compiler.nvm'][:4] == bytes.fromhex('4e564d02')
    commands = load('commands.json'); by_label = {r['label']: r for r in commands}
    assert len(commands) == len(by_label) and all(r['terminal'] and not r.get('timed_out') for r in commands)
    for label in ('build', 'compiler-seed', 'compiler-dump', 'compiler-verify'):
        assert by_label[label]['exit_code'] == 0
    assert by_label['compiler-seed']['timeout_seconds'] == 1800
    if args.role == 'native':
        for label in ('compiler-native-translate', 'compiler-native-build'):
            assert by_label[label]['exit_code'] == 0 and by_label[label]['timeout_seconds'] == 1800
        assert files['compiler'] == files['images/selfhosted-compiler']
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
            assert image_reader.image(files[f'case-{number}/program'], False)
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
    report = dict(run=args.run, job=job['id'], head=args.head, role=args.role, artifact=metadata['id'],
        zip_bytes=len(raw), zip_sha256=sha(raw), members=len(files), declared_artifacts=len(index),
        git_sources=len(sources), tools=len(tools), images=len(images), hosts=len(hosts), commands=len(commands),
        positive=positive, expected_refusals=negative, selected_shadows=selected,
        compiler_dependency_shadows_passed=True, compiler_shadow_seconds=30, ordinary_shadow_seconds=10,
        verified_positive_modules=31, strict_sanitized_native_products=31,
        accepted_component=True, accepted_stage2_fixed_point=False, accepted_original_platform=False,
        accepted_release=False, native_execution_by_reader=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
