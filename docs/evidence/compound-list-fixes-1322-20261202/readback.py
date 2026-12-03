"""I inspect retained component bytes without executing a product."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import zipfile

RUN = 47003456816
JOB = 143902091593
ARTIFACT = 15669783934
HEAD = 'b956e74be777a2cbd1b8d788343a88c62b8b6ea6'
SIZE = 4390816
DIGEST = '8c0771e4be0e7c15bb962f5219504917ef22af13841fe586903b8824bf867596'
PRODUCT_SENTINEL = b'I retain my previous compound-list product.\n'
MODULE_SENTINEL = b'I retain my previous compound-list module.\n'


def needed_libraries(data):
    """I read actual ELF64 dynamic dependencies for the sanitized products."""
    phoff = struct.unpack_from('<Q', data, 32)[0]
    width, count = struct.unpack_from('<HH', data, 54)
    assert width >= 56 and phoff + width * count <= len(data)
    loads, dynamic = [], []
    for i in range(count):
        kind, _, offset, address, _, size, _, _ = struct.unpack_from('<IIQQQQQQ', data, phoff + width * i)
        assert offset + size <= len(data)
        if kind == 1:
            loads.append((address, offset, size))
        if kind == 2:
            assert size % 16 == 0
            dynamic += [struct.unpack_from('<QQ', data, p) for p in range(offset, offset + size, 16)]
    tables = [value for tag, value in dynamic if tag == 5]
    assert len(tables) == 1
    positions = [offset + tables[0] - address for address, offset, size in loads
                 if address <= tables[0] < address + size]
    assert len(positions) == 1
    names = []
    for tag, value in dynamic:
        if tag == 1:
            start = positions[0] + value
            end = data.index(b'\0', start)
            names.append(data[start:end].decode('ascii'))
    return names


def read(args):
    metadata = json.loads(args.metadata.read_text())
    job = json.loads(args.job.read_text())
    assert metadata['id'] == ARTIFACT and not metadata['expired']
    assert metadata['workflow_run']['id'] == RUN
    assert metadata['workflow_run']['head_sha'] == HEAD
    assert metadata['size_in_bytes'] == SIZE and metadata['digest'] == 'sha256:' + DIGEST
    assert job['id'] == JOB and job['run_id'] == RUN and job['head_sha'] == HEAD
    assert job['status'] == 'completed' and job['conclusion'] == 'success'
    assert job['steps'] and all(row['conclusion'] == 'success' for row in job['steps'])
    assert args.archive.stat().st_size == SIZE
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == DIGEST
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == 810
        assert not any(Path(name).is_absolute() or '..' in Path(name).parts for name in names)
        assert archive.testzip() is None
        files = {name: archive.read(name) for name in names}
    assert b'Ran 11 tests' in files['methods.log'] and b'\nOK\n' in files['methods.log']
    reports = {name: json.loads(data) for name, data in files.items() if name.endswith('/shadows.json')}
    positive = {name: row for name, row in reports.items() if row.get('success') is True}
    failed = {name: row for name, row in reports.items() if row.get('success') is False}
    assert len(reports) == 25 and len(positive) == 24 and len(failed) == 1
    assert all(row.get('completed') is True and row['test_count'] > 0 for row in positive.values())
    assert sum(row['test_count'] for row in positive.values()) == 40
    for name, row in failed.items():
        assert name.startswith('test_failing_declared_shadow_preserves_output-')
        assert row['completed'] is True and row['test_count'] == 2 and row['failures']
        assert files[str(Path(name).parent / 'program')] == PRODUCT_SENTINEL
    original = subprocess.check_output(['git', 'show', HEAD + ':tests/nl_types_bool_list.nano'],
                                       cwd=args.repo, env={**os.environ, 'GIT_NO_REPLACE_OBJECTS': '1'})
    original_reports = [name for name in positive if name.startswith('test_original_boolean_list_fixture-')]
    assert len(original_reports) == 1
    assert positive[original_reports[0]]['test_count'] == 6
    assert files[str(Path(original_reports[0]).parent / 'main.nano')] == original
    commands = {name: json.loads(data) for name, data in files.items()
                if name.endswith('.json') and '/command-' in name}
    assert len(commands) == 163
    refusals = {name: row for name, row in commands.items() if row['exit_code'] != 0}
    assert len(refusals) == 7
    for name, row in refusals.items():
        assert name.startswith('test_compounds_refuse_wrong_arity_and_types-vm-')
        assert name.endswith('/command-0.json') and row['exit_code'] == 1
        assert files[str(Path(name).parent / 'program.nvm')] == MODULE_SENTINEL
    modules = [name for name, data in files.items()
               if name.endswith('/program.nvm') and data.startswith(bytes.fromhex('4e564d02'))]
    assert len(modules) == 26
    for name in modules:
        parent = Path(name).parent
        rows = [commands[str(parent / f'command-{i}.json')] for i in range(6)]
        assert all(row['exit_code'] == 0 for row in rows)
        assert '--verify-only' in rows[1]['argv']
        flags = rows[4]['argv']
        assert all(flag in flags for flag in ['-std=c11', '-Wall', '-Wextra', '-Werror',
            '-pedantic-errors', '-fsanitize=address,undefined', '-fno-sanitize-recover=all'])
    sentinels = [name for name, data in files.items() if data in (PRODUCT_SENTINEL, MODULE_SENTINEL)]
    assert len(sentinels) == 15
    images = []
    sanitized = []
    for name, data in files.items():
        if not data.startswith(b'\x7fELF'):
            continue
        assert len(data) >= 64 and data[4:6] == b'\x02\x01'
        assert struct.unpack_from('<H', data, 18)[0] == 62
        row = dict(path=name, size=len(data), sha256=hashlib.sha256(data).hexdigest())
        if name.endswith('/native-program'):
            libraries = needed_libraries(data)
            assert any(name.startswith('libasan.so') for name in libraries)
            assert any(name.startswith('libubsan.so') for name in libraries)
            row['needed'] = libraries
            sanitized.append(name)
        images.append(row)
    assert len(images) == 51 and len(sanitized) == 26
    return dict(run_id=RUN, job_id=JOB, head=HEAD, artifact_id=ARTIFACT, size=SIZE,
        sha256=DIGEST, members=len(files), focused_methods=11, images=images,
        positive_modules=len(modules), passed_cseed_reports=len(positive),
        passed_cseed_shadows=40, expected_failed_shadow_reports=len(failed),
        recorded_commands=len(commands), passed_commands=len(commands) - len(refusals),
        expected_frontend_refusals=len(refusals), preserved_sentinels=len(sentinels),
        source_byte_manifest_available=False, compiler_images_retained=False,
        scope='I verify a targeted hosted Linux component, not full source/tool custody or a release gate.',
        release_gate_passed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['metadata', 'archive', 'job', 'repo', 'out']:
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    result = read(args)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ['focused_methods', 'positive_modules',
        'passed_cseed_reports', 'passed_cseed_shadows', 'preserved_sentinels']}))


if __name__ == '__main__':
    main()
