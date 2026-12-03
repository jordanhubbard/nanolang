"""I verify the retained observer refusal without claiming route execution."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import zipfile

PRODUCT = 'bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4'
OBSERVER = '775c5aef90296decd8185e284220268521a61ad4'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text()); job = json.loads(args.job.read_text())
    assert metadata['id'] == 15677953234 and not metadata['expired']
    assert metadata['workflow_run']['id'] == job['run_id'] == 47019285033
    assert metadata['workflow_run']['head_sha'] == job['head_sha'] == OBSERVER
    assert job['id'] == 143956615453 and job['status'] == 'completed' and job['conclusion'] == 'failure'
    raw = args.archive.read_bytes()
    assert len(raw) == metadata['size_in_bytes'] == 36303719
    assert sha(raw) == 'b10daaf6d2965d761e0c6a64f86d5a5dc865c7f4e6c8577293e66bed90c08bdf'
    assert metadata['digest'] == 'sha256:' + sha(raw)
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == 31 and archive.testzip() is None
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
        files = {n: archive.read(n) for n in names}
    load = lambda name: json.loads(files[name])
    result = load('result.json')
    assert result['product'] == PRODUCT and result['observer'] == OBSERVER
    assert result['terminal'] and not result['audit_passed'] and not result['original_release_gate_passed']
    assert result['cases'] == [] and result['expected_cases'] == 39
    assert result['exception'] == 'AssertionError()'
    assert result['bootstrap_source_records_verified'] == 1395
    assert result['ordinary_shadow_seconds'] == 10 and result['compiler_command_seconds'] == 300
    index = load('artifacts.json')
    assert set(index) == set(files) - {'artifacts.json', 'result.json'}
    for name, row in index.items():
        assert row == dict(size=len(files[name]), sha256=sha(files[name]))
    observer = subprocess.check_output(['git', 'show', OBSERVER + ':scripts/ci_selfhosted_compound_audit.py'], cwd=args.repo)
    assert files['observer.py'] == observer
    sources = load('sources-before.json')
    assert sources == load('sources-after.json')
    request = ''.join(PRODUCT + ':' + name + '\n' for name in sources).encode()
    data = subprocess.check_output(['git', 'cat-file', '--batch'], cwd=args.repo, input=request)
    offset = 0
    for name, row in sources.items():
        end = data.index(b'\n', offset); header = data[offset:end].split(); assert len(header) == 3
        size = int(header[-1]); body = data[end + 1:end + 1 + size]; offset = end + size + 2
        assert row == dict(git_blob=header[0].decode(), sha256=sha(body), size=size)
        assert hashlib.sha1(b'blob ' + str(size).encode() + b'\0' + body).hexdigest() == row['git_blob']
    assert offset == len(data)
    tools = load('tools-before.json'); assert tools == load('tools-after.json')
    assert set(tools) == {'cc', 'make', 'python3', 'as', 'ld'}
    for name, row in tools.items():
        assert sha(files['selected-tools/' + name]) == row['sha256']
    images = load('images-before.json'); assert images == load('images-after.json')
    assert len(images) == 5
    for name, digest in images.items():
        image = files['images/' + name]
        assert sha(image) == digest and image[:6] == b'\x7fELF\x02\x01'
        assert struct.unpack_from('<H', image, 18)[0] == 62
    commands = load('commands.json')
    assert len(commands) == 1 and commands[0]['label'] == 'build'
    assert commands[0]['terminal'] and commands[0]['exit_code'] == 0 and not commands[0].get('timed_out')
    receipt = load('original-bootstrap.json')
    assert receipt['phase'] == 'stage2' and receipt['raw_stage1_stage2_equal']
    assert len(receipt['steps']) == 17 and all(r['exit_code'] == 0 for r in receipt['steps'])
    assert sha(files['compiler.nvm']) == receipt['artifacts']['nanoc_stage2.nvm']
    assert files['compiler.nvm'][:4] == bytes.fromhex('4e564d02')
    assert receipt['module_build_cache'] == receipt['root'] + '/obj/module_cache'
    assert all(Path(n).is_relative_to(receipt['module_build_cache']) for n in receipt['hosts'])
    report = dict(run=47019285033, job=143956615453, product=PRODUCT, observer=OBSERVER,
        artifact=metadata['id'], zip_bytes=len(raw), zip_sha256=sha(raw), members=len(names),
        declared_artifacts=len(index), git_sources=len(sources), copied_tools=len(tools),
        actual_elf_x64_tools=len(images), bootstrap_steps=17, raw_compiler_sha256=sha(files['compiler.nvm']),
        actual_fixture_executions=0, accepted_product_routes=False, accepted_release=False,
        diagnosis='I refused the recorded obj/module_cache layout because my observer assumed modules/.build.',
        scope='I verify this pre-execution observer refusal; I infer no self-hosted compound outcome.')
    args.out.write_text(json.dumps(report, indent=2) + '\n'); print(json.dumps(report))


if __name__ == '__main__':
    main()
