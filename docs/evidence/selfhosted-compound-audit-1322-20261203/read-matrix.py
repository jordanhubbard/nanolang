"""I verify the complete unmodified self-hosted outcome matrix as data."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import zipfile

PRODUCT = 'bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4'
OBSERVER = 'b48253add2faa83493e896ed5b8d8e2d1feebcaf'
SENTINEL = b'I retain my previous self-hosted compound-list module.\n'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text()); job = json.loads(args.job.read_text())
    assert metadata['id'] == 15680640381 and not metadata['expired']
    assert metadata['workflow_run']['id'] == job['run_id'] == 47021588673
    assert metadata['workflow_run']['head_sha'] == job['head_sha'] == OBSERVER
    assert job['id'] == 143964360518 and job['status'] == 'completed' and job['conclusion'] == 'failure'
    raw = args.archive.read_bytes()
    assert len(raw) == metadata['size_in_bytes'] == 37883028
    assert sha(raw) == '7682c9f274c804a0fd4e006db448dbddc5e1860419467da6579e85e96ae1fe13'
    assert metadata['digest'] == 'sha256:' + sha(raw)
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == 293 and archive.testzip() is None
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
        files = {n: archive.read(n) for n in names}
    load = lambda name: json.loads(files[name])
    result = load('result.json')
    assert result['product'] == PRODUCT and result['observer'] == OBSERVER and result['terminal']
    assert not result['audit_passed'] and not result['matrix_passed'] and not result['original_release_gate_passed']
    assert result['expected_cases'] == len(result['cases']) == 39
    assert result['ordinary_shadow_seconds'] == 10 and result['compiler_command_seconds'] == 300
    assert all(result[n + '_match'] for n in ('sources', 'tools', 'images', 'hosts'))
    index = load('artifacts.json')
    assert len(index) == 291 and set(index) == set(files) - {'artifacts.json', 'result.json'}
    for name, row in index.items():
        assert row == dict(size=len(files[name]), sha256=sha(files[name]))
    observer = git(args.repo, 'show', OBSERVER + ':scripts/ci_selfhosted_compound_audit.py')
    assert files['observer.py'] == observer
    namespace = {'__name__': 'fixture_data_only'}
    exec(compile(observer, 'frozen-observer.py', 'exec'), namespace)
    test_source = git(args.repo, 'show', PRODUCT + ':tests/test_compound_list_dispatch.py')
    assert (args.repo / 'tests/test_compound_list_dispatch.py').read_bytes() == test_source
    expected = namespace['fixtures'](args.repo.resolve())
    fixture_index = load('fixture-index.json')
    assert fixture_index == [{k: v for k, v in r.items() if k != 'source'} for r in expected]
    sources = load('sources-before.json'); assert sources == load('sources-after.json')
    request = ''.join(PRODUCT + ':' + n + '\n' for n in sources).encode()
    data = subprocess.check_output(
        ['git', 'cat-file', '--batch'], cwd=args.repo, input=request)
    offset = 0
    for name, row in sources.items():
        end = data.index(b'\n', offset); header = data[offset:end].split(); assert len(header) == 3
        size = int(header[-1]); body = data[end + 1:end + 1 + size]; offset = end + size + 2
        assert row == dict(git_blob=header[0].decode(), sha256=sha(body), size=size)
        assert hashlib.sha1(b'blob ' + str(size).encode() + b'\0' + body).hexdigest() == row['git_blob']
    assert offset == len(data) and len(sources) == 5443
    tools = load('tools-before.json'); assert tools == load('tools-after.json') and len(tools) == 5
    for name, row in tools.items():
        assert sha(files['selected-tools/' + name]) == row['sha256']
    images = load('images-before.json'); assert images == load('images-after.json') and len(images) == 5
    hosts = load('hosts-before.json'); assert hosts == load('hosts-after.json') and len(hosts) == 6
    provider = load('original-bootstrap.json')
    assert provider['phase'] == 'stage2' and provider['raw_stage1_stage2_equal']
    assert provider['stage_timeout_seconds'] == 1800 and provider['shadow_timeout_seconds'] == 30
    assert len(provider['steps']) == 17 and all(r['exit_code'] == 0 for r in provider['steps'])
    assert sha(files['compiler.nvm']) == provider['artifacts']['nanoc_stage2.nvm']
    assert provider['artifacts']['nanoc_stage1.nvm'] == provider['artifacts']['nanoc_stage2.nvm']
    assert len(provider['sources']) == result['bootstrap_source_records_verified'] == 1395
    for path, row in hosts.items():
        assert sha(files[row['retained']]) == row['sha256'] == provider['hosts'][path]
        assert str(namespace['host_relative'](Path(provider['root']), provider, path))
    helper = args.repo / 'docs/evidence/compound-list-portable-1322-20261202/readback.py'
    spec = importlib.util.spec_from_file_location('image_reader', helper)
    image_reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(image_reader)
    product_images = []
    for name, digest in images.items():
        body = files['images/' + name]; assert sha(body) == digest
        image_reader.image(body, False); product_images.append('images/' + name)
    for row in hosts.values():
        image_reader.image(files[row['retained']], False); product_images.append(row['retained'])
    commands = load('commands.json'); assert len(commands) == 64
    assert all(r['terminal'] and not r.get('timed_out') for r in commands)
    by_label = {r['label']: r for r in commands}; assert len(by_label) == len(commands)
    positive, negative, undefined, enum_failures, shadows = [], [], [], [], []
    for i, (fixture, row) in enumerate(zip(expected, result['cases'])):
        assert row['index'] == i and row['sha256'] == fixture['sha256']
        assert row['expected_refusal'] == fixture['expected_refusal']
        assert files[f'case-{i}/main.nano'] == fixture['source'].encode()
        compile_row = by_label[f'case-{i}-compile']
        assert compile_row['timeout_seconds'] == 300 and compile_row['exit_code'] == row['compile_exit_code']
        assert row['compile_timed_out'] is False
        stdout = files[f'case-{i}-compile.stdout']; stderr = files[f'case-{i}-compile.stderr']
        module = files[f'case-{i}/program.nvm']
        assert row['prior_output_preserved'] == (module == SENTINEL)
        if fixture['expected_refusal']:
            assert row['passed'] and row['compile_exit_code'] == 1 and module == SENTINEL
            negative.append(i)
        elif row['passed']:
            assert row['compile_passed'] and row['compile_exit_code'] == 0
            assert module[:4] == bytes.fromhex('4e564d02')
            for j in range(5):
                command = by_label[f'case-{i}-consumer-{j}']; assert command['exit_code'] == 0
                assert command['timeout_seconds'] == (300 if j in (2, 3) else 10)
            flags = by_label[f'case-{i}-consumer-3']['argv']
            assert all(flag in flags for flag in ('-std=c11','-Wall','-Wextra','-Werror','-pedantic-errors',
                '-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer'))
            assert image_reader.image(files[f'case-{i}/program'], False)
            product_images.append(f'case-{i}/program')
            assert files[f'case-{i}-consumer-1.stdout'] == files[f'case-{i}-consumer-4.stdout']
            assert files[f'case-{i}-consumer-1.stderr'] == files[f'case-{i}-consumer-4.stderr'] == b''
            positive.append(i)
        else:
            assert row['compile_exit_code'] == 1 and module == SENTINEL
            text = stdout.decode()
            missing = re.search(r'undefined function (list_[A-Za-z_]+)', text)
            if missing:
                undefined.append(dict(case=i, name=missing.group(1)))
            else:
                assert 'I expected a value of type `Mode`, but found `Mode`.' in text
                enum_failures.append(i)
        if row.get('shadows_verified'):
            module = files[f'case-{i}/shadows.nvm']
            assert sha(module) == row['shadows_sha256'] and module[:4] == bytes.fromhex('4e564d02')
            text = files[f'case-{i}-shadows-dump.stdout'].decode()
            count = len(re.findall(r'^\.function __nanoisa_shadow_\d+\s', text, re.M))
            assert count == row['selected_shadows'] and by_label[f'case-{i}-shadows-verify']['exit_code'] == 0
            shadows.append(dict(case=i, count=count))
        if fixture['failing_shadow']:
            assert row['selected_shadows'] == 2 and b'assertion failed' in (stdout + stderr).lower()
        if fixture.get('expected_shadow_count'):
            assert row['passed'] and row['selected_shadows'] == 6
    assert len(positive) == 3 and len(negative) == 8 and len(undefined) == 27 and len(enum_failures) == 1
    assert len(shadows) == 4 and sum(r['count'] for r in shadows) == 15
    assert len(product_images) == 14
    report = dict(run=47021588673, job=143964360518, artifact=metadata['id'], observer=OBSERVER,
        product=PRODUCT, zip_bytes=len(raw), zip_sha256=sha(raw), members=len(files),
        declared_artifacts=len(index), git_sources=len(sources), copied_tools=len(tools),
        actual_elf_x64_products_and_hosts=len(product_images), source_bound_host_libraries=len(hosts),
        fixture_sources=39, expected_positive=31, expected_refusals=8,
        positive_routes_passed=positive, expected_refusals_passed=negative,
        undefined_compounds=undefined, enum_identity_refusals=enum_failures,
        captured_shadow_modules=shadows, successful_selected_shadows=13, expected_failed_shadows=2,
        verified_positive_modules=3, strict_sanitized_native_products=3, recorded_commands=len(commands),
        preserved_prior_modules=36, raw_compiler_sha256=sha(files['compiler.nvm']),
        accepted_outcome_matrix=True, accepted_product_corrections=False, accepted_release=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('fixture_sources','expected_positive','verified_positive_modules',
        'expected_refusals','preserved_prior_modules','accepted_product_corrections')}))


if __name__ == '__main__':
    main()
