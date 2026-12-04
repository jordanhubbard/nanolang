"""I independently read a complete retained-image CPU observation as data."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

PRODUCT = '08e38a2a83a6981ababd0f587c5d19676a07e0c6'
OBSERVER = 'e6ec2c54e954291724d3b3641576690896760f48'
RUN, JOB = 47181098539, 144520263650
PROVIDER_SHA = '05d2f7c7cfc613bf2714421f4ac2f23aed50a14dafaccdfea17e1d83caa72880'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'metadata', 'job', 'provider-archive', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument("--refused-identity", action="store_true")
    parser.add_argument("--observer", default=OBSERVER)
    parser.add_argument("--run", type=int, default=RUN)
    parser.add_argument("--job-id", type=int, default=JOB)
    args = parser.parse_args()
    observer, run, job_id = args.observer, args.run, args.job_id
    meta = json.loads(args.metadata.read_text()); job = json.loads(args.job.read_text())
    assert meta['workflow_run']['id'] == job['run_id'] == run and job['id'] == job_id
    assert meta['workflow_run']['head_sha'] == job['head_sha'] == observer
    assert meta['name'] == 'private-value-cpu-' + PRODUCT + '-' + observer and not meta['expired']
    assert job['status'] == 'completed' and job['conclusion'] == ('failure' if args.refused_identity else 'success')
    raw = args.archive.read_bytes()
    assert len(raw) == meta['size_in_bytes'] and 'sha256:' + sha(raw) == meta['digest']
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) and archive.testzip() is None
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
        files = {n: archive.read(n) for n in names}
    load = lambda n: json.loads(files[n])
    result = load('result.json'); index = load('artifacts.json')
    assert result['product'] == PRODUCT and result['observer'] == observer and result['terminal']
    assert result['observation_passed'] == (not args.refused_identity) and result['run_count'] == 1
    assert result['command_seconds'] == 300 and result['shadow_seconds'] == 10
    assert not any(result[n] for n in ('original_release_gate_passed', 'paired_speedup_accepted', 'complete_sdk_or_executed_host_closure'))
    assert set(index) == set(files) - {'result.json', 'artifacts.json'}
    for name, row in index.items():
        assert row == dict(size=len(files[name]), sha256=sha(files[name]))
    git = lambda *argv: subprocess.check_output(['git', *argv], cwd=args.repo)
    for name in ('ci_private_value_cpu.py', 'ci_current_emitter_cpu.py', 'ci_selfhosted_compound_audit.py', 'ci_darwin_emitter_cpu.py'):
        body = git('show', observer + ':scripts/' + name)
        assert files['observer.py' if name == 'ci_private_value_cpu.py' else name] == body
        api = load(name + '.api.json')
        assert api['path'] == 'scripts/' + name and api['type'] == 'file'
        assert base64.b64decode(api['content']) == body and api['size'] == len(body)
        assert api['sha'] == hashlib.sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()
    for kind in ('sources', 'tools', 'images', 'hosts'):
        assert result[kind + '_match'] and load(kind + '-before.json') == load(kind + '-after.json')
    sources = load('sources-before.json')
    tree = {}
    for item in git('ls-tree', '-r', '-z', PRODUCT).split(b'\0'):
        if not item:
            continue
        info, name = item.split(b'\t', 1); _, kind, oid = info.split()
        if kind == b'blob' and not name.startswith(b'docs/evidence/'):
            tree[name.decode()] = oid.decode()
    assert set(sources) == set(tree)
    data = subprocess.check_output(['git', 'cat-file', '--batch'], cwd=args.repo,
        input=''.join(PRODUCT + ':' + n + '\n' for n in sources).encode())
    pos = 0
    for name, row in sources.items():
        end = data.index(b'\n', pos); fields = data[pos:end].split(); size = int(fields[-1])
        body = data[end + 1:end + size + 1]; pos = end + size + 2
        assert fields[0].decode() == tree[name]
        assert row == dict(size=size, sha256=sha(body), git_blob=tree[name])
    assert pos == len(data)
    packed = args.provider_archive.read_bytes()
    assert len(packed) == result['provider_zip_bytes'] == 73685057
    assert sha(packed) == result['provider_zip_sha256'] == PROVIDER_SHA
    provider = load('provider-artifact.json'); provider_job = load('provider-job.json')
    assert provider['id'] == result['provider_artifact'] == 15761473180 and not provider['expired']
    assert provider['workflow_run']['id'] == provider_job['run_id'] == 47171708592
    assert provider['workflow_run']['head_sha'] == provider_job['head_sha'] == PRODUCT
    assert provider_job['id'] == 144486543324 and provider_job['conclusion'] == 'failure'
    assert provider['size_in_bytes'] == len(packed) and provider['digest'] == 'sha256:' + sha(packed)
    images = load('images-before.json'); hosts = load('hosts-before.json')
    assert len(images) == len(hosts) == 6
    helper = {'__name__': 'frozen_guard_data'}
    exec(compile(files['ci_selfhosted_compound_audit.py'], 'frozen-guard.py', 'exec'), helper)
    with zipfile.ZipFile(args.provider_archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
        markers = [n for n in z.namelist() if n.endswith('/bin/nanoc_bootstrap.json')]
        assert len(markers) == 1
        prefix = markers[0][:-len('bin/nanoc_bootstrap.json')]
        q = load('provider-bootstrap.json'); assert q == json.loads(z.read(markers[0]))
        assert q['phase'] == 'stage2' and q['raw_stage1_stage2_equal'] and len(q['steps']) == 17
        assert all(r['exit_code'] == 0 for r in q['steps'])
        assert q['stage_timeout_seconds'] == 1800 and q['shadow_timeout_seconds'] == 30
        assert z.read(prefix + 'bin/nanoc_stage1.nvm') == z.read(prefix + 'bin/nanoc_stage2.nvm')
        assert files['provider-source-tree.txt'] == git('ls-tree', '-r', PRODUCT)
        assert len(q['sources']) == 1395
        for name, digest in q['sources'].items():
            if name in sources: assert sources[name]['sha256'] == digest
            else: assert name == 'modules/index.json' and sha(z.read(prefix + name)) == digest
        for name, digest in images.items():
            assert files['images/' + name] == z.read(prefix + 'bin/' + name)
            assert sha(files['images/' + name]) == digest
            helper['native_image'](files['images/' + name], True)
        assert {str(Path(q['root']) / n) for n in hosts} == set(q['hosts'])
        for name, row in hosts.items():
            absolute = str(Path(q['root']) / name)
            assert str(helper['host_relative'](Path(q['root']), q, absolute, True)) == name
            assert files[row['retained']] == z.read(prefix + name)
            assert sha(files[row['retained']]) == row['sha256'] == q['hosts'][absolute]
            helper['native_image'](files[row['retained']], True)
    tools = load('tools-before.json'); assert len(tools) == 8
    for name, row in tools.items(): assert sha(files['selected-tools/' + name]) == row['sha256']
    config = load('capture-provisioning.json')
    pins = {'__name__': 'frozen_pins_data', '__file__': 'scripts/ci_select_capture_clang.py'}
    exec(compile(git('show', PRODUCT + ':scripts/ci_select_capture_clang.py'), 'frozen-pins.py', 'exec'), pins)
    assert config['sdk_root'] == str(pins['SDK']) and config['sdk_version'] == pins['SDK_VERSION']
    assert sha(files['selected-tools/sdk-settings']) == config['sdk_settings_sha256']
    assert load('selected-tools/sdk-settings')['Version'] == pins['SDK_VERSION']
    for name, digest in pins['PINS'].items():
        assert tools['compiler-' + name] == config['tools'][name]
        assert tools['compiler-' + name]['sha256'] == digest
    assert tools['cc']['sha256'] == config['wrappers']['cc']['sha256']
    assert files['selected-tools/cc'].decode().splitlines()[1:] == pins['wrapper_source'](Path(config['tools']['clang']['path'])).splitlines()[1:]
    invocation = load('invocation.json'); root = q['root']
    assert invocation['cwd'] == root
    assert invocation['argv'] == [root + '/bin/nanoc_c', root + '/tests/selfhost_shadow_emitter.nano', '-o', root + '/.test_output/current-emitter-cpu/emitter']
    assert invocation['environment']['NANO_SHADOW_TIMEOUT_SECONDS'] is None
    assert invocation['environment']['NANO_SHADOW_TRACE'] is None
    assert invocation['environment']['NANO_SHADOW_PHASE_TRACE'] == '1'
    assert all(r['returncode'] == 0 for r in load('cpu-controls.json').values())
    assert load('cpu-build.json')['returncode'] == 0
    for name, digest in load('cpu-observer-identity.json').items(): assert sha(files[name]) == digest
    helper['native_image'](files['cpu-observer'], True)
    original_c = git('show', PRODUCT + ':scripts/ci_darwin_shadow_lifecycle.c').decode()
    assert original_c.count('limit > 30000') == original_c.count('struct timespec timeout = {0, 1000000L};') == 1
    expected_c = original_c.replace('limit > 30000', 'limit > 60000').replace(
        'struct timespec timeout = {0, 1000000L};', 'struct timespec timeout = {0, 10000000L};')
    if result.get('cpu_sample_window_milliseconds') is not None:
        assert result['cpu_sample_window_milliseconds'] == 9000
        statement = 'if (snapshot(output, pid, parent, &identity) < 0) { result = 2; break; }'
        assert expected_c.count(statement) == 1
        expected_c = expected_c.replace(statement, 'if (now_ns() - start < UINT64_C(9000000000) &&\n'
            '            snapshot(output, pid, parent, &identity) < 0) { result = 2; break; }')
    if result.get('blocked_control_ready_handshake'):
        assert result['cpu_sample_window_milliseconds'] == 9000
        watch = '    int observed = observe(child, getpid(), blocked ? 100 : 1000, output, trigger[0]);'
        assert expected_c.count(watch) == 1
        expected_c = expected_c.replace(watch, '    uint64_t clocks[2] = {0};\n'
            '    bool marked = blocked ? transfer(marker[0], clocks, sizeof clocks, false) : false;\n' + watch)
        after = '    uint64_t clocks[2] = {0};\n    bool marked = transfer(marker[0], clocks, sizeof clocks, false);'
        assert expected_c.count(after) == 1
        expected_c = expected_c.replace(after, '    if (!blocked) marked = transfer(marker[0], clocks, sizeof clocks, false);')
    assert files['cpu-observer.c'] == expected_c.encode()
    cpu = {'__name__': 'frozen_cpu_data'}
    exec(compile(files['ci_darwin_emitter_cpu.py'], 'frozen-cpu.py', 'exec'), cpu)
    sampling = load('cpu-sampling.json')
    assert len(sampling) == 1 and sampling[0]['phase'] == 'dispatch-start'
    parent, child = result['parent_pid'], sampling[0]['event']['pid']
    readback = None if args.refused_identity else load('cpu-readback.json')
    refusal = None
    if readback: assert parent == readback['parent_pid'] and child == readback['child_pid']

    with tempfile.TemporaryDirectory(prefix='cpu-readback-', dir=args.archive.parent) as temporary:
        directory = Path(temporary)
        for name in ('cpu.jsonl', 'command.stderr', 'cpu-sampling.json', 'cpu-workers.json', 'dispatch-start.sample.txt'):
            (directory / name).write_bytes(files[name])
        if args.refused_identity:
            assert 'cpu-readback.json' not in files and not load('cpu-validation.json')['passed']
            assert result['error'] == "RuntimeError('I refuse failed CPU identity reads before child exit.')"
            try:
                cpu['validate_body'](directory, parent, child)
            except RuntimeError as error:
                assert str(error) == 'I refuse failed CPU identity reads before child exit.'
                refusal = str(error)
            else:
                raise AssertionError('I require the preserved identity refusal.')
            assert not (directory / 'cpu-readback.json').exists()
        else:
            cpu['validate_body'](directory, parent, child)
            assert json.loads((directory / 'cpu-readback.json').read_text()) == readback
    assert files['command.stderr.raw'].decode(errors='replace') == files['command.stderr'].decode()
    assert files['command.stdout.raw'].decode(errors='replace') == files['command.stdout'].decode()
    for name, digest in load('present-host-libraries.json').items():
        body = files['present-hosts/' + digest + '-' + Path(name).name]
        assert sha(body) == digest
        helper['native_image'](body, True)
    report = dict(product=PRODUCT, observer=observer, run=run, job=job_id, artifact=meta['id'],
        zip_bytes=len(raw), zip_sha256=sha(raw), members=len(files), git_sources=len(sources),
        images=len(images), provider_hosts=len(hosts), copied_tools=len(tools), cpu=readback,
        command_exit_code=result['command_exit_code'], identity_refusal=refusal, accepted_observation=not args.refused_identity,
        accepted_original_emitter=False, accepted_paired_speedup=False, accepted_release=False, native_execution=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
