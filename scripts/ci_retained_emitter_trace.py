#!/usr/bin/env python3
"""I check one parser candidate with my retained C seed, at the original limits."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import time
import stat
import subprocess
import sys
import zipfile

import ci_selfhosted_compound_audit as guard
import ci_shadow_cleanup_phases as phases
import ci_select_capture_clang as pins
import ci_darwin_emitter_cpu as cpu

PRODUCT = '6147e876832708ee85c79d601ca8d0ca6970297f'
BASELINE = '74f613c604215736f66bcc6915d5a97eaddff2b0'
PRODUCER = 'f7f79a5cccf8c6274892fdae51b190404e4fff9e'
RUN, JOB, ARTIFACT = 48016920376, 147308110738, 16149461740
ZIP_BYTES = 48812530
ZIP_SHA = '26c86fc2dd143411dab5df8ae16c776ab0c1b53237fbc3df5a1cea58798e33f7'
IMAGE_SHA = '25174029896d3b6991297b43ef221bcdbbb6c7e45bf46b616d71fe707384ef96'
TOKENS = ('GH_TOKEN', 'GITHUB_TOKEN', 'ACTIONS_RUNTIME_TOKEN', 'ACTIONS_ID_TOKEN_REQUEST_TOKEN')


def provider_bytes(archive, metadata, job, sources):
    """I reuse the exact independently read comparison, then bind this consumer."""
    assert metadata['id'] == ARTIFACT and not metadata['expired']
    assert metadata['workflow_run']['id'] == job['run_id'] == RUN
    assert metadata['workflow_run']['head_sha'] == job['head_sha'] == PRODUCER
    assert metadata['name'] == 'cseed-source-comparison-macOS-cc-' + PRODUCER
    assert job['id'] == JOB and job['status'] == 'completed' and job['conclusion'] == 'failure'
    assert archive.stat().st_size == metadata['size_in_bytes'] == ZIP_BYTES
    assert 'sha256:' + guard.sha(archive.read_bytes()) == metadata['digest'] == 'sha256:' + ZIP_SHA
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == 64 and len(names) == len(set(names)) and z.testzip() is None
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
        assert all(not stat.S_ISLNK(i.external_attr >> 16) for i in z.infolist())
        prefix = 'native-emitter-pair/evidence/'
        load = lambda n: json.loads(z.read(prefix + n))
        result, plan = load('summary.json'), load('plan.json')
        assert result['terminal'] and result['guards_match'] and result['plan'] == plan
        assert plan['baseline'] == BASELINE and plan['observer'] == PRODUCER
        assert (plan['shadow_seconds'], plan['command_seconds']) == (10, 300)
        assert not plan['qualification'] and not plan['release_accepted']
        original = load('sources-before.json')['original']
        assert original == load('sources-after.json')['original']
        # My C-seed build inputs are unchanged; only loaded parser source differs.
        delta = {n for n in original.keys() | sources.keys()
                 if not n.startswith('docs/') and original.get(n) != sources.get(n)}
        assert delta == {'src_nano/parser.nano'}
        images = load('images-before.json')
        assert images == load('images-after.json') and images['original'] == IMAGE_SHA
        body = z.read(prefix + 'builds/original/nanoc_c')
        assert guard.sha(body) == result['builds']['original']['image_sha256'] == IMAGE_SHA
        guard.native_image(body, True)
        return body, load('capture-toolchain.json')


def observe_cpu(root, observer, out, exports):
    """I reuse my guarded CPU sampler for this failing dispatch only."""
    assert os.environ.get('NANO_SHADOW_TIMEOUT_SECONDS', '10') == '10'
    cpu.prepare(observer, out, sample_window_ms=9000)
    environment = dict(os.environ, **exports)
    for name in TOKENS + ('NANO_SHADOW_TRACE',):
        environment.pop(name, None)
    environment['NANO_SHADOW_PHASE_TRACE'] = '1'
    environment['TMPDIR'] = str(out/'scratch')
    (out/'scratch').mkdir()
    command = [str(root/'bin/nanoc_c'), str(root/'tests/selfhost_shadow_emitter.nano'),
               '-o', str(out/'emitter-diagnostic')]
    result = dict(argv=command, qualification=False, command_timeout_seconds=300,
                  shadow_seconds=10, terminal=False, phase_trace=True,
                  per_shadow_trace=False, module_build_evidence_trace=False,
                  census_required_for_observer=False, cpu_sampled=True,
                  original_test_make_exports=exports,
                  image_sha256=guard.sha((root/'bin/nanoc_c').read_bytes()))
    start = time.monotonic()
    process = subprocess.Popen(command, cwd=root, env=environment, start_new_session=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        result['pid'] = process.pid
        try:
            cpu.communicate_observed(process, root, out, timeout=300,
                                     body_only=True, sample_seconds=1)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
            result.update(terminal=True, elapsed_seconds=time.monotonic()-start,
                          exit_code=process.returncode, leader_exit=process.returncode)
            guard.save(out/'result.json', result)
    finally:
        process.stdout.close()
        process.stderr.close()
    for name in ('stdout', 'stderr'):
        shutil.copyfile(out/('command.'+name+'.raw'), out/('compiler.'+name))
    events = []
    for line in (out/'compiler.stderr').read_text().splitlines():
        if line.startswith('{"event":"cseed-shadow-phase"') or line.startswith('{"event":"cseed-shadow-supervisor"'):
            events.append(json.loads(line))
    guard.save(out/'phases.json', events)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observer', required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--trace', action='store_true', help='I retain per-case and phase progress; this is diagnostic only.')
    modes.add_argument('--cpu', action='store_true', help='I sample the failing dispatch with my existing guarded CPU observer.')
    args = parser.parse_args()
    assert platform.system() == 'Darwin' and platform.machine() == 'arm64'
    observer = Path(__file__).resolve().parents[1]
    root = Path.cwd().resolve()
    workspace = Path(os.environ['GITHUB_WORKSPACE']).resolve()
    assert root == workspace and observer == workspace / '.test_output/observer'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == PRODUCT
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=observer, text=True).strip() == args.observer
    forbidden = ('NANO_SHADOW_TIMEOUT_SECONDS', 'NANO_SHADOW_TRACE', 'NANO_SHADOW_PHASE_TRACE',
                 'NANO_SHADOW_ROOT_ONLY', 'NANO_CFLAGS', 'NANO_LDFLAGS', 'CFLAGS', 'CPPFLAGS', 'LDFLAGS')
    assert not any(n in os.environ for n in forbidden)
    out = workspace / '.test_output/current-emitter-trace'
    out.mkdir(parents=True)  # I refuse to overwrite a previous observation.
    guard.admission(root, out)
    guard.PRODUCT = PRODUCT
    sources = guard.source_guard(root)
    guard.PRODUCT = args.observer
    observer_sources = guard.source_guard(observer)
    guard.save(out/'sources-before.json', sources)
    guard.save(out/'observer-sources-before.json', observer_sources)
    metadata = guard.api(f'repos/jordanhubbard/nanolang/actions/artifacts/{ARTIFACT}')
    job = guard.api(f'repos/jordanhubbard/nanolang/actions/jobs/{JOB}')
    guard.save(out/'provider-artifact.json', metadata)
    guard.save(out/'provider-job.json', job)
    archive = workspace / '.test_output/trace-provider.zip.partial'
    with archive.open('xb') as stream:
        subprocess.run(['gh', 'api', f'repos/jordanhubbard/nanolang/actions/artifacts/{ARTIFACT}/zip'],
                       stdout=stream, check=True, timeout=339)
    body, config = provider_bytes(archive, metadata, job, sources)
    archive.rename(archive.with_suffix(''))
    consumer = json.loads((workspace/'.test_output/retirement/capture-toolchain.json').read_text())
    assert config == consumer, 'I require the exact producer compiler, SDK and wrapper bindings.'
    guard.save(out/'capture-toolchain.json', config)
    selected = {n: Path(shutil.which(n)).resolve(strict=True) for n in ('cc', 'make', 'python3', 'as', 'ld')}
    selected.update({'compiler-'+n: Path(r['path']) for n,r in config['tools'].items()})
    selected['sdk-settings'] = Path(config['sdk_root'])/'SDKSettings.json'
    if args.cpu:
        selected.update({'sample': Path('/usr/bin/sample'), 'ps': Path('/bin/ps')})
    tools = lambda: {n: dict(path=str(p), sha256=guard.sha(p.read_bytes())) for n,p in selected.items()}
    before = tools()
    assert config['sdk_root'] == str(pins.SDK) and config['sdk_version'] == pins.SDK_VERSION
    assert before['sdk-settings']['sha256'] == config['sdk_settings_sha256']
    assert before['cc'] == config['wrappers']['cc']
    assert selected['cc'].read_text() == pins.wrapper_source(Path(config['tools']['clang']['path']))
    assert os.environ.get('CC', 'cc') in ('cc', str(selected['cc']))
    assert os.environ.get('SDKROOT') == config['sdk_root'] and os.environ.get('DEVELOPER_DIR') == config['developer_dir']
    for n, digest in pins.PINS.items():
        assert before['compiler-'+n] == config['tools'][n] and before['compiler-'+n]['sha256'] == digest
    guard.save(out/'tools-before.json', before)
    (out/'selected-tools').mkdir()
    for n,p in selected.items():
        shutil.copyfile(p, out/'selected-tools'/n)
    image = root/'bin/nanoc_c'
    image.parent.mkdir(exist_ok=True)
    assert not image.exists() or image.read_bytes() == body
    image.write_bytes(body); image.chmod(0o700)
    (out/'nanoc_c').write_bytes(body)
    guard.save(out/'images-before.json', {'nanoc_c': IMAGE_SHA})
    for n in TOKENS:
        os.environ.pop(n, None)
    result = dict(product=PRODUCT, observer=args.observer, provider_artifact=ARTIFACT,
                  run_count=0, terminal=False, emitter_accepted=False, paired_gain_accepted=False,
                  complete_executed_host_closure=False, release_accepted=False)
    try:
        exports = phases.original_test_environment(root, out)
        guard.admission(root, out)
        result['run_count'] = 1
        if args.cpu:
            result['observation'] = observe_cpu(root, observer, out, exports)
        else:
            result['observation'] = phases.observe(root, out, exports, census_required=False,
                                                   per_shadow_trace=args.trace, absolute_fixture=True, phase_trace=args.trace)
        if result['observation']['exit_code'] == 0:
            guard.native_image((out/'emitter-diagnostic').read_bytes(), True)
    except BaseException as error:
        result['error'] = repr(error)
        raise
    finally:
        guard.PRODUCT = PRODUCT
        after = guard.source_guard(root)
        guard.PRODUCT = args.observer
        observer_after = guard.source_guard(observer)
        after_tools = tools()
        image_after = guard.sha(image.read_bytes())
        guard.save(out/'sources-after.json', after)
        guard.save(out/'observer-sources-after.json', observer_after)
        guard.save(out/'tools-after.json', after_tools)
        guard.save(out/'images-after.json', {'nanoc_c': image_after})
        result['guards_match'] = (sources == after and observer_sources == observer_after
                                  and before == after_tools and image_after == IMAGE_SHA)
        present = {}; (out/'present-hosts').mkdir()
        for base in (root/'modules', root/'obj/module_cache'):
            for path in sorted(base.rglob('*.dylib')):
                raw = path.read_bytes(); guard.native_image(raw, True)
                digest = guard.sha(raw)
                (out/'present-hosts'/(digest+'-'+path.name)).write_bytes(raw)
                present[str(path.relative_to(root))] = dict(sha256=digest, retained=digest+'-'+path.name)
        guard.save(out/'present-host-libraries.json', present)
        result['terminal'] = True
        guard.save(out/'trace-result.json', result)
        assert result['guards_match'], 'I refuse changed observation inputs.'
    # I preserve the compiler failure even when the diagnostic itself completed.
    return int(result['observation']['exit_code'] != 0)


if __name__ == '__main__':
    sys.exit(main())
