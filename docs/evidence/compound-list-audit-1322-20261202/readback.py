"""I verify a failed audit packet without accepting its failed controls."""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import zipfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--root', type=Path, required=True)
p.add_argument('--repo', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--metadata', type=Path)
a = p.parse_args()
PRODUCT = 'd75a8de3f121486a563e41e9b5bf1afee30667b5'
AUDIT = 'cd437b29bd44baf02d1d09b13b0294ddae783e34'
RUN, JOB, ARTIFACT = 46990280208, 143855100815, 15663499081
sha = lambda b: hashlib.sha256(b).hexdigest()
git_env = os.environ | {'GIT_NO_REPLACE_OBJECTS': '1'}
git = lambda *args: subprocess.check_output(['git', *args], cwd=a.repo, env=git_env)
metadata = json.loads((a.metadata or a.root / '15663499081.json').read_text())
assert metadata['id'] == ARTIFACT and metadata['workflow_run']['id'] == RUN
assert metadata['workflow_run']['head_sha'] == AUDIT and not metadata['expired']
assert metadata['name'] == 'compound-list-source-audit-' + AUDIT
raw = (a.root / '15663499081.zip').read_bytes()
assert len(raw) == metadata['size_in_bytes'] == 25750518
assert 'sha256:' + sha(raw) == metadata['digest'] == 'sha256:7e880cec2f272b13473c206b20817dd0673c75d5c924889fd84827be6481477a'
job = json.loads((a.root / 'job.json').read_text())
assert job['id'] == JOB and job['run_id'] == RUN and job['head_sha'] == AUDIT
assert job['conclusion'] == 'failure'
assert [s['name'] for s in job['steps'] if s['conclusion'] == 'failure'] == ['Collect each source and execution outcome once']
assert 'AssertionError: I retain failed primitive controls; I accept no generic-call conclusion from them.' in (a.root / 'job.log').read_text()
prefix = '.test_output/compound-list-audit/'
with zipfile.ZipFile(a.root / '15663499081.zip') as z:
    names = z.namelist()
    assert len(names) == len(set(names)) == 185 and z.testzip() is None
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
    load = lambda name: json.loads(z.read(prefix + name))
    assert z.read(prefix + 'ci_compound_list_audit.py') == git('show', AUDIT + ':scripts/ci_compound_list_audit.py')
    sources = load('sources-before.json')
    assert sources == load('sources-after.json')
    tracked = {n.decode() for n in git('ls-tree', '-rz', '--name-only', PRODUCT).split(b'\0')
               if n and not n.startswith(b'docs/evidence/')}
    assert set(sources) == tracked and len(sources) == 5430
    blobs = subprocess.check_output(['git', 'cat-file', '--batch'], cwd=a.repo, env=git_env,
        input=''.join(PRODUCT + ':' + name + '\n' for name in sources).encode())
    offset = 0
    for name, h in sources.items():
        end = blobs.index(b'\n', offset); header = blobs[offset:end].split()
        assert len(header) == 3, name
        size = int(header[2]); body = blobs[end + 1:end + 1 + size]
        assert sha(body) == h, name
        assert hashlib.sha1(b'blob ' + str(size).encode() + b'\0' + body).hexdigest().encode() == header[0]
        offset = end + size + 2
    assert offset == len(blobs)
    assert load('tools-before.json') == load('tools-after.json')
    images = load('images-before.json')
    assert images == load('images-after.json') and len(images) == 3
    invocation = load('invocation.json')
    assert invocation['product_revision'] == PRODUCT and invocation['audit_revision'] == AUDIT
    assert invocation['qualification'] is False and invocation['scope_change'] is False
    assert invocation['environment']['NANO_SHADOW_TIMEOUT_SECONDS'] == '10'
    assert invocation['environment']['NANO_SHADOW_TRACE'] == '1'
    result = load('result.json'); outcomes = load('outcomes.json')
    assert result['outcomes'] == outcomes and result['collection_completed'] is True
    assert result['controls'] == {'primitive-bool': False, 'primitive-int': False}
    assert result['refusals_preserved'] is True and result['generated_provider_exit_code'] == 0
    assert result['qualification'] is False and result['scope_change'] is False and result['original_release_gate_passed'] is False
    manifest = load('artifacts.json')
    assert len(manifest) == 180
    for name, h in manifest.items():
        assert sha(z.read(prefix + name)) == h, name
    commands = {}
    for name in names:
        if not name.startswith(prefix) or not name.endswith('.json'):
            continue
        value = json.loads(z.read(name))
        if isinstance(value, dict) and 'argv' in value and 'timeout_seconds' in value:
            assert not value['timeout'] and value['qualification'] is False
            commands[name[len(prefix):-5]] = value
        if name.endswith('-admission.json') or name == prefix + 'admission.json':
            assert all(r['free'] >= 20 * 1024**3 and r['free'] / r['total'] >= .10 for r in value['disks'])
            assert value['memory']['MemAvailable'] / value['memory']['MemTotal'] > .10
    assert len(commands) == 33
    for name, seconds in [('compiler-version', 30), ('build', 600), ('generate-provider', 20), ('build-provider', 60), ('run-provider', 10)]:
        assert commands[name]['exit_code'] == 0 and commands[name]['timeout_seconds'] == seconds
    image_count = 0
    def image(data):
        assert data[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<H', data, 18)[0] == 62
    root = invocation['environment']['NANO_BUILD_CACHE'].removesuffix('/obj/module_cache')
    for name, h in images.items():
        data = z.read(str(Path(name).relative_to(root)))
        assert sha(data) == h; image(data); image_count += 1
    image(z.read(prefix + 'generated-provider/driver')); image_count += 1
    expected_cases = {'primitive-bool', 'primitive-int', 'declared-compound'} | {
        element + '-' + operation for element in ['AuditPoint', 'Audit_Point'] for operation in ['neighbors', 'with_capacity', 'is_empty']}
    assert set(outcomes) == expected_cases
    matrix = {}
    for name, routes in outcomes.items():
        assert set(routes) == {'cseed', 'nanovirt'}
        source = z.read(prefix + name + '/fixture.nano').decode()
        assert source.count('fn probe()') == source.count('shadow probe ') == 1
        assert source.count('fn main()') == source.count('shadow main ') == 1
        matrix[name] = {}
        for route, row in routes.items():
            label = name + '-' + route + '-compile'; command = commands[label]
            assert all(row[k] == v for k, v in command.items()) and command['timeout_seconds'] == 300
            output = z.read(prefix + name + ('/product' if route == 'cseed' else '/product.nvm'))
            assert sha(output) == row['output_sha256']
            if row['exit_code']:
                assert row['exit_code'] == 1 and row['output_preserved'] is True
                assert output == b'I retain the prior output on refusal.\n' and 'execution' not in row
                status = 'compile-refused'
            else:
                assert row['output_preserved'] is False
                executed = row['execution']; assert executed['exit_code'] == 0 and not executed['timeout']
                assert executed['timeout_seconds'] == 10
                execute_label = name + ('-cseed-execute' if route == 'cseed' else '-vm-execute')
                assert executed == commands[execute_label]
                if route == 'cseed':
                    image(output); image_count += 1
                    report = json.loads(z.read(prefix + name + '/shadow-report.json'))
                    assert report == row['shadow_report'] and report['success'] and report['completed']
                    assert report['test_count'] == 2 and report['failures'] == []
                else:
                    assert row['verification'] == commands[name + '-vm-verify']
                    assert row['verification']['exit_code'] == 0 and row['verification']['timeout_seconds'] == 30
                status = 'executes-zero'
            matrix[name][route] = status
    for primitive in ['bool', 'int']:
        name = 'primitive-' + primitive
        assert matrix[name] == {'cseed': 'executes-zero', 'nanovirt': 'compile-refused'}
        assert "undefined function 'list_" + primitive + "_with_capacity'" in z.read(prefix + name + '-nanovirt-compile.stderr').decode()
    for element in ['AuditPoint', 'Audit_Point']:
        assert matrix[element + '-neighbors'] == {'cseed': 'executes-zero', 'nanovirt': 'executes-zero'}
        for operation, suffix in [('with_capacity', '_with'), ('is_empty', '_is')]:
            name = element + '-' + operation
            assert matrix[name] == {'cseed': 'compile-refused', 'nanovirt': 'compile-refused'}
            for route in ['cseed', 'nanovirt']:
                stderr = z.read(prefix + name + '-' + route + '-compile.stderr').decode()
                assert 'E026 UNDEFINED IDENTIFIER' in stderr and 'Unknown list element type `' + element + suffix + '`' in stderr
    assert matrix['declared-compound'] == {'cseed': 'compile-refused', 'nanovirt': 'executes-zero'}
    declared_report = json.loads(z.read(prefix + 'declared-compound/shadow-report.json'))
    assert declared_report == outcomes['declared-compound']['cseed']['shadow_report']
    assert not declared_report['success'] and not declared_report['completed'] and declared_report['test_count'] is None
    assert image_count == 8
report = dict(run=RUN, job=JOB, artifact=ARTIFACT, product_revision=PRODUCT, audit_revision=AUDIT,
    zip_bytes=len(raw), zip_members=len(names), zip_sha256=sha(raw), source_inputs_verified=len(sources),
    declared_artifacts_verified=len(manifest), terminal_commands=len(commands), actual_elf_x86_64_images=image_count,
    matrix=matrix, collection_gate_passed=all(result['controls'].values()), qualification=False,
    original_release_gate_passed=False, scope_change=False,
    limits='I verify a failed unmodified-source audit and its raw outcome matrix. Primitive with_capacity VM lowering fails before any VM runtime or separate is_empty lowering result. The incomplete declared-call C-seed shadow report supplies no signal/cause. I establish no full provider closure, sanitizer/custody guarantee, original Boolean List fixture failure or authorized delivery exclusion.')
a.out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: v for k, v in report.items() if k != 'matrix'}))
