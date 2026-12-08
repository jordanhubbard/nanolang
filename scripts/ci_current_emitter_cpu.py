"""I sample my exact current retained Darwin C seed once at its original limits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import zipfile

import ci_selfhosted_compound_audit as guard
import ci_darwin_emitter_cpu as cpu
import ci_shadow_cleanup_phases as phases

PRODUCT = '180f8a52c37bf2c0f99cdad4938fd8441705e24c'
RUN, JOB, ARTIFACT = 47976547797, 147175225654, 16131529512
ZIP_BYTES = 74193743
ZIP_SHA = '43ae1738873c0d7d8085f89326aea6fbf29721647cff25cc9aa5bfa008a80f4d'
IMAGES = {'nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa', 'nano_aot_runtime.o'}


def provider_bytes(archive, metadata, job, root, sources):
    """I validate retained data before restoring or executing any image."""
    assert metadata['id'] == ARTIFACT and not metadata['expired']
    assert metadata['workflow_run']['id'] == job['run_id'] == RUN
    assert metadata['workflow_run']['head_sha'] == job['head_sha'] == PRODUCT
    assert metadata['name'] == 'c-repair-original-xcode-27-bootstrap-' + PRODUCT
    assert job['id'] == JOB and job['status'] == 'completed' and job['conclusion'] == 'failure'
    steps = {r['name']: r['conclusion'] for r in job['steps']}
    assert steps['Execute the original bootstrap with its default limits'] == 'success'
    assert steps['Execute the original native compiler and emitter suites'] == 'failure'
    assert steps['Verify source and selected tool guards'] == 'success'
    packed = archive.read_bytes()
    assert len(packed) == metadata['size_in_bytes'] == ZIP_BYTES
    assert 'sha256:' + guard.sha(packed) == metadata['digest'] == 'sha256:' + ZIP_SHA
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == len(set(names)) and z.testzip() is None
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
        markers = [n for n in names if n.endswith('/bin/nanoc_bootstrap.json')]
        assert len(markers) == 1
        prefix = markers[0][:-len('bin/nanoc_bootstrap.json')]
        q = json.loads(z.read(markers[0]))
        assert Path(q['root']) == root and q['phase'] == 'stage2' and q['raw_stage1_stage2_equal']
        assert len(q['steps']) == 17 and all(r['exit_code'] == 0 for r in q['steps'])
        assert q['stage_timeout_seconds'] == 1800 and q['shadow_timeout_seconds'] == 30
        one, two = [z.read(prefix + 'bin/' + n) for n in ('nanoc_stage1.nvm', 'nanoc_stage2.nvm')]
        assert one == two and guard.sha(one) == q['artifacts']['nanoc_stage1.nvm'] == q['artifacts']['nanoc_stage2.nvm']
        generated = []
        for name, digest in q['sources'].items():
            if name in sources:
                assert digest == sources[name]['sha256']
            else:
                assert name == 'modules/index.json' and guard.sha(z.read(prefix + name)) == digest
                generated.append(name)
        assert generated == ['modules/index.json'] and len(q['sources']) == 1395
        directory = prefix + '.test_output/c-repair-original-gates/'
        assert z.read(directory + 'revision.txt').decode().strip() == PRODUCT
        hashes = json.loads(z.read(directory + 'images-before.json'))
        assert hashes == json.loads(z.read(directory + 'images-after.json')) and set(hashes) == IMAGES
        images = {n: z.read(prefix + 'bin/' + n) for n in hashes}
        for name, body in images.items():
            assert guard.sha(body) == hashes[name]
            guard.native_image(body, True)
        hosts = {}
        assert len(q['hosts']) == 6
        for name, digest in q['hosts'].items():
            relative = guard.host_relative(root, q, name, True)
            body = z.read(prefix + str(relative))
            assert guard.sha(body) == digest
            guard.native_image(body, True)
            hosts[str(relative)] = body
        tree = z.read(directory + 'source-tree.txt')
    return images, hosts, q, tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observer', required=True)
    args = parser.parse_args()
    assert platform.system() == 'Darwin' and platform.machine() == 'arm64'
    root = Path.cwd().resolve()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == PRODUCT
    assert all(n not in os.environ for n in ('NANO_SHADOW_TIMEOUT_SECONDS', 'NANO_SHADOW_TRACE', 'NANO_SHADOW_PHASE_TRACE'))
    out = root / '.test_output/current-emitter-cpu'
    out.mkdir(parents=True, exist_ok=True)
    guard.PRODUCT = PRODUCT
    guard.admission(root, out)
    sources = guard.source_guard(root)
    guard.save(out / 'sources-before.json', sources)
    metadata = guard.api(f'repos/jordanhubbard/nanolang/actions/artifacts/{ARTIFACT}')
    job = guard.api(f'repos/jordanhubbard/nanolang/actions/jobs/{JOB}')
    guard.save(out / 'provider-artifact.json', metadata)
    guard.save(out / 'provider-job.json', job)
    archive = root / '.test_output/current-cpu-provider.zip'
    with archive.open('wb') as stream:
        subprocess.run(['gh', 'api', f'repos/jordanhubbard/nanolang/actions/artifacts/{ARTIFACT}/zip'],
                       stdout=stream, check=True, timeout=900)
    images, hosts, receipt, tree = provider_bytes(archive, metadata, job, root, sources)
    assert tree == subprocess.check_output(['git', 'ls-tree', '-r', PRODUCT])
    # I admit retained images only with their exact recorded producer toolchain.
    with zipfile.ZipFile(archive) as retained:
        marker, = [name for name in retained.namelist() if name.endswith('/bin/nanoc_bootstrap.json')]
        prefix = marker[:-len('bin/nanoc_bootstrap.json')]
        producer_toolchain = json.loads(retained.read(prefix + '.test_output/retirement/capture-toolchain.json'))
    consumer_toolchain = json.loads((root / '.test_output/retirement/capture-toolchain.json').read_text())
    guard.save(out / 'provider-capture-toolchain.json', producer_toolchain)
    guard.save(out / 'consumer-capture-toolchain.json', consumer_toolchain)
    assert producer_toolchain == consumer_toolchain, 'I require the exact producer compiler, SDK and wrapper bindings.'
    guard.save(out / 'provider-bootstrap.json', receipt)
    (out / 'provider-source-tree.txt').write_bytes(tree)
    for folder in ('images', 'hosts', 'selected-tools', 'present-hosts'):
        (out / folder).mkdir()
    (root / 'bin').mkdir(exist_ok=True)
    for name, body in images.items():
        target = root / 'bin' / name
        assert not target.exists() or target.read_bytes() == body
        target.write_bytes(body); target.chmod(0o700)
        (out / 'images' / name).write_bytes(body)
    for number, (name, body) in enumerate(hosts.items()):
        target = root / name
        assert not target.exists() or target.read_bytes() == body
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(body)
        (out / 'hosts' / str(number)).write_bytes(body)
    image_guard = {n: guard.sha(body) for n, body in images.items()}
    host_guard = {n: dict(sha256=guard.sha(body), retained='hosts/' + str(i))
                  for i, (n, body) in enumerate(hosts.items())}
    guard.save(out / 'images-before.json', image_guard)
    guard.save(out / 'hosts-before.json', host_guard)
    toolchain = json.loads((root / '.test_output/retirement/capture-toolchain.json').read_text())
    guard.save(out / 'capture-provisioning.json', toolchain)
    selected = {n: Path(shutil.which(n)).resolve() for n in ('cc', 'make', 'python3', 'as', 'ld')}
    selected.update({'compiler-' + n: Path(r['path']) for n, r in toolchain['tools'].items()})
    selected['sdk-settings'] = Path(toolchain['sdk_root']) / 'SDKSettings.json'
    tools = {n: dict(path=str(p), sha256=guard.sha(p.read_bytes())) for n, p in selected.items()}
    guard.save(out / 'tools-before.json', tools)
    for n, p in selected.items():
        shutil.copyfile(p, out / 'selected-tools' / n)
    result = dict(product=PRODUCT, observer=args.observer, provider_artifact=ARTIFACT,
        provider_zip_bytes=ZIP_BYTES, provider_zip_sha256=ZIP_SHA, command_seconds=300, shadow_seconds=10,
        cpu_sample_window_milliseconds=9000, phase_windows=['dispatch-start', 'report-returned'], stack_sample_seconds=1, blocked_control_ready_handshake=True, run_count=0, observation_passed=False, original_release_gate_passed=False,
        paired_speedup_accepted=False, complete_sdk_or_executed_host_closure=False)
    # I finish provider API access before compiling or running any observer/product.
    for name in ('GH_TOKEN', 'GITHUB_TOKEN', 'ACTIONS_RUNTIME_TOKEN', 'ACTIONS_ID_TOKEN_REQUEST_TOKEN'):
        os.environ.pop(name, None)
    try:
        test_environment = phases.original_test_environment(root, out)
        cpu.prepare(root, out, sample_window_ms=9000)
        cache = root / 'obj/module_cache'; cache.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, NANO_SHADOW_PHASE_TRACE='1', TMPDIR=str(out))
        env.update(test_environment)
        for name in ('GH_TOKEN', 'GITHUB_TOKEN', 'ACTIONS_RUNTIME_TOKEN', 'ACTIONS_ID_TOKEN_REQUEST_TOKEN'):
            env.pop(name, None)
        command = [str(root / 'bin/nanoc_c'), str(root / 'tests/selfhost_shadow_emitter.nano'), '-o', str(out / 'emitter')]
        guard.save(out / 'invocation.json', dict(argv=command, cwd=str(root),
            environment={n: env.get(n) for n in ('CC', 'PATH', 'SDKROOT', 'DEVELOPER_DIR', 'NANO_SHADOW_TIMEOUT_SECONDS',
                'NANO_SHADOW_TRACE', 'NANO_SHADOW_PHASE_TRACE', 'NANO_BUILD_CACHE', 'TMPDIR')}))
        guard.admission(root, out)
        process = subprocess.Popen(command, cwd=root, env=env, start_new_session=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        result['run_count'] = 1
        result['parent_pid'] = process.pid
        try:
            cpu.communicate_observed(process, root, out, timeout=300, body_only=False, sample_seconds=1)
            result['observation_passed'] = True
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            result['command_exit_code'] = process.returncode
    except BaseException as error:
        result['error'] = repr(error)
        raise
    finally:
        after_sources = guard.source_guard(root)
        after_tools = {n: dict(path=str(p), sha256=guard.sha(p.read_bytes())) for n, p in selected.items()}
        after_images = {n: guard.sha((root / 'bin' / n).read_bytes()) for n in images}
        after_hosts = {n: dict(row, sha256=guard.sha((root / n).read_bytes())) for n, row in host_guard.items()}
        for n, value in [('sources', after_sources), ('tools', after_tools), ('images', after_images), ('hosts', after_hosts)]:
            guard.save(out / (n + '-after.json'), value)
        for n, before, after in [('sources', sources, after_sources), ('tools', tools, after_tools),
                                 ('images', image_guard, after_images), ('hosts', host_guard, after_hosts)]:
            result[n + '_match'] = before == after
        present = {}
        for base in (root / 'modules', root / 'obj/module_cache'):
            for path in sorted(base.rglob('*')):
                if path.is_file() and path.suffix == '.dylib':
                    body = path.read_bytes(); digest = guard.sha(body)
                    guard.native_image(body, True)
                    (out / 'present-hosts' / (digest + '-' + path.name)).write_bytes(body)
                    present[str(path)] = digest
        guard.save(out / 'present-host-libraries.json', present)
        result['terminal'] = True
        if not all(result[n + '_match'] for n in ('sources', 'tools', 'images', 'hosts')):
            result['observation_passed'] = False
        guard.save(out / 'result.json', result)
        guard.save(out / 'artifacts.json', {str(p.relative_to(out)): dict(size=p.stat().st_size, sha256=guard.sha(p.read_bytes()))
            for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('result.json', 'artifacts.json')})
    assert result['observation_passed']
    print(json.dumps(result))


if __name__ == '__main__':
    main()
