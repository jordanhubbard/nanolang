"""I run one local ARM original-native bootstrap leg at a frozen candidate."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import uuid

ROOT = Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204')
CANDIDATE = '9c1aad275c19bfe0f949423d4369d634235189fc'
UNIT_RESULTS = Path('/vol1/nanolang/qualification-sidecars/lookup-reuse-1796678375403975113')


def main():
    assert len(sys.argv) == 1 and Path.cwd() == ROOT and os.uname().machine == 'aarch64'
    assert all(n not in os.environ for n in ('NANO_SHADOW_TIMEOUT_SECONDS',
        'BOOTSTRAP_NANOISA_TIMEOUT', 'BOOTSTRAP_NANOISA_SHADOW_TIMEOUT', 'CMD_TIMEOUT'))
    helper = Path(__file__).with_name('run.py')
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == '85cd9fd997e69c9c54228827e9eaf1cb7cae60f7ca9edcdb1f2f20a3317981bf'
    spec = importlib.util.spec_from_file_location('original_native_helpers', helper)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    h.admit(h.OUTPUT, headroom=True)
    prior = h.OUTPUT / 'native-original-1796681615923501119'
    out = prior / 'resume-retained-closure'
    out.mkdir(mode=0o700)
    env = dict(HOME=str(Path.home()), PATH='/usr/bin:/bin', CC='/usr/bin/gcc',
        LANG='C.UTF-8', LC_ALL='C.UTF-8', TMPDIR=str(prior / 'tmp'),
        NANO_BUILD_CACHE=str(prior / 'cache'), PYTHONDONTWRITEBYTECODE='1',
        GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0',
        NANOLANG_QUALIFICATION_ARCHIVES=str(prior / 'archives'))
    runtime = Path('/run/user') / str(os.getuid())
    assert runtime.stat().st_uid == os.getuid() and stat.S_ISSOCK((runtime / 'bus').stat().st_mode)
    client = dict(env, XDG_RUNTIME_DIR=str(runtime), DBUS_SESSION_BUS_ADDRESS='unix:path=' + str(runtime / 'bus'))

    def read(args, cwd=ROOT):
        return subprocess.check_output(list(map(str, args)), cwd=cwd, env=client,
            stdin=subprocess.DEVNULL, timeout=30).decode().strip()

    manager = read(['/usr/bin/systemctl', 'show', f'user@{os.getuid()}.service', '-p', 'ControlGroup', '--value'])
    assert manager == f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service'
    groups = Path('/sys/fs/cgroup') / manager.lstrip('/') / 'app.slice'
    scopes = []
    source = prior / 'source'
    result = dict(candidate=CANDIDATE, host=os.uname().nodename, architecture='aarch64',
        local_worker=True, hosted_CI=False, release_accepted=False, steps={}, controller_pid=os.getpid())
    print(json.dumps(dict(event='native-original-started', output=str(out), pid=os.getpid())), flush=True)

    def populated(unit):
        try:
            return 'populated 1' in (groups / unit / 'cgroup.events').read_text().splitlines()
        except FileNotFoundError:
            return False

    def stop(unit):
        if not populated(unit):
            return
        subprocess.run(['/usr/bin/systemctl', '--user', 'stop', unit], env=client,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=6, check=True)
        assert not populated(unit)

    tools = [Path('/usr/bin/gcc').resolve(), Path('/usr/bin/make').resolve(),
             Path('/usr/bin/python3').resolve(), Path('/usr/bin/systemd-run'), Path('/usr/bin/systemctl'),
             Path(__file__).resolve(), helper.resolve()]
    for name in ('as', 'ld', 'cc1', 'collect2'):
        selected = read(['/usr/bin/gcc', '-print-prog-name=' + name])
        path = Path(selected) if '/' in selected else Path(shutil.which(selected, path=env['PATH']))
        tools.append(path.resolve(strict=True))

    def guard():
        assert read(['/usr/bin/git', 'rev-parse', 'HEAD'], source) == CANDIDATE
        assert read(['/usr/bin/git', 'diff', '--name-only', 'HEAD', '--'], source) == ''
        return dict(sources={name:h.sha(source / name) for name in tracked},
                    retained_inputs={name:h.sha(source / name) for name in retained},
                    tools={str(p):h.sha(p) for p in tools})

    def run(label, args, limit, exports=None):
        assert guard() == original
        h.admit(out, headroom=True)
        unit = 'nanolang-native-' + uuid.uuid4().hex[:16] + '-' + label + '.scope'
        scopes.append(unit)
        worker = exports or env
        argv = ['/usr/bin/systemd-run', '--user', '--scope', '--quiet', '--collect',
            '--slice=app.slice', '--unit=' + unit, '--property=RuntimeMaxSec=' + str(limit) + 's',
            '--property=TimeoutStopSec=2s', '/usr/bin/env', '-i',
            *[k + '=' + v for k,v in sorted(worker.items())], *map(str,args)]
        record = h.command(argv, source, client, out, label, limit + 15)
        record.update(worker_argv=list(map(str,args)), worker_environment=worker,
            worker_deadline_seconds=limit, observer_deadline_seconds=limit + 15, scope=unit)
        # I allow only bounded manager settling, not a surviving worker.
        for delay in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32):
            if not populated(unit):
                break
            time.sleep(delay)
        record['scope_empty'] = not populated(unit)
        result['steps'][label] = record
        h.write(out / (label + '-native.json'), record)
        assert record['scope_empty'] and guard() == original
        assert record['returncode'] == 0 and not record['timed_out'] and record['seconds'] < limit
        return record

    primary = None
    for sig in h.SIGNALS:
        signal.signal(sig, h.interrupt)
    try:
        assert Path('/home/jkh/.local/share/fleet-migration/puck-volume').is_mount()
        assert h.sha(UNIT_RESULTS / 'result.json') == '3eee67629a1f7611a2f9842d5e0b2535ec830f8650fa5ca42a1c2ac67998123e'
        previous = json.loads((UNIT_RESULTS / 'result.json').read_text())
        assert previous['candidate'] == CANDIDATE and previous['focused_controls_passed'] and previous['compiler_unchanged']
        assert h.sha(Path('/usr/bin/gcc').resolve()) == previous['gcc_after_sha256']
        unit_image = UNIT_RESULTS / 'source-o3/obj/test_eval_builtin_resolution'
        assert h.sha(unit_image) == previous['profiles']['o3']['focused_image_sha256']
        result['reused_component'] = dict(result=str(UNIT_RESULTS / 'result.json'),
            sha256=h.sha(UNIT_RESULTS / 'result.json'), cases=14, image=str(unit_image),
            image_sha256=h.sha(unit_image), scope='I retain its exact prior unit inputs; this is not producer-build provenance.')
        previous_native = json.loads((prior / 'result.json').read_text())
        assert previous_native['candidate'] == CANDIDATE and previous_native['scopes_empty']
        assert not previous_native['original_native_workloads_passed']
        assert previous_native['steps']['tools']['returncode'] == 0
        assert h.sha(prior / 'assembler-controls.stderr') == 'ed4ca11d05c5dd7c21994a1d9192d312e6fdf90de47b0127a8124858cca697eb'
        assert h.sha(prior / 'native-original-run-v1.py.txt') == '82b71584425019698ee194032bcfe9f1d43ef3766775808c13eadde154983770'
        prior_resume = prior / 'resume-missing-fixture'
        assert h.sha(prior_resume / 'assembler-controls-missing-inputs.stderr') == '7639107d2a6c6b352f2f99d870742196b6ff056009b16481675293eeb629e1a6'
        assert h.sha(prior_resume / 'native-original-run-fixture-v1.py.txt') == '4ed7c52214ec58c2a86fc2a749f141da1d78efa28ce866845d3378c9b8111710'
        result['reused_assembler_control'] = dict(
            name='tests.test_ci_select_capture_assembler.SelectCaptureAssembler.test_changed_producer_binding_never_materializes_or_exports',
            prior_stderr=str(prior_resume / 'assembler-controls-missing-inputs.stderr'),
            sha256=h.sha(prior_resume / 'assembler-controls-missing-inputs.stderr'))
        before_restore = json.loads((prior / 'source-tools-before.json').read_text())
        assert read(['/usr/bin/git', 'diff', '--name-only', 'HEAD', '--'], source) == ''
        # I restore only the retained data needed by the two failing controls.
        (source / '.git/info/sparse-checkout').write_text(
            '/*\n!/docs/evidence/*\n/docs/evidence/capture-complete-hosted-20261122/\n'
            '/docs/evidence/gas246-regression-20261121/\n'
            '/docs/evidence/gas246-identified-x86-20261121/\n')
        read(['/usr/bin/git', 'read-tree', '-mu', 'HEAD'], source)
        retained = read(['/usr/bin/git','ls-files',
            'docs/evidence/capture-complete-hosted-20261122',
            'docs/evidence/gas246-regression-20261121',
            'docs/evidence/gas246-identified-x86-20261121'], source).splitlines()
        assert retained and all((source / name).is_file() for name in retained)
        tracked = [n for n in read(['/usr/bin/git', 'ls-files'], source).splitlines()
                   if not n.startswith('docs/') and (source / n).is_file()]
        original = guard()
        assert original['sources'] == before_restore['sources']
        for name,digest in before_restore['tools'].items():
            assert original['tools'][name] == (h.sha(Path(__file__)) if name == str(Path(__file__).resolve()) else digest)
        assert all(h.sha(source / 'bin' / n) == digest for n,digest in previous_native['images'].items())
        result['reused_tools'] = dict(result=str(prior / 'result.json'), sha256=h.sha(prior / 'result.json'),
            tools_step=previous_native['steps']['tools'], images=previous_native['images'])
        for name,digest in previous['source_pins'].items():
            assert h.sha(source / name) == digest
        h.write(out / 'source-tools-before.json', original)
        make = ['/usr/bin/make', '-f', 'Makefile.gnu', '-j1', 'CC=/usr/bin/gcc']
        result['images'] = previous_native['images']
        run('assembler-control-retained-closure', ['/usr/bin/python3', '-m', 'unittest', '-v',
            'tests.test_capture_assembler_profile.CaptureAssemblerProfile.test_actual_native_archive_and_independent_drift_refusals'], 600)
        assembler = Path(read(['/usr/bin/gcc','-print-prog-name=as']))
        if not assembler.is_absolute():
            assembler = Path(shutil.which(str(assembler), path=env['PATH']))
        version = read([assembler, '--version'])
        result['assembler'] = dict(path=str(assembler.resolve()), sha256=h.sha(assembler.resolve()), version=version)
        run('assembler-admission', [source / 'obj/test_module_generation_probe','assembler-version',version], 30)
        run('regressions', make + ['test-env-string-binding-hint','test-env-symbol-index',
            'test-checker-rejected-declarations','test-checker-rejected-declaration-cli',
            'test-function-depth-batch','test-eval-string-split','test-gc-registry-working-set',
            'test-gc-registry-working-set-sanitizers','test-gc-shutdown-sanitizers',
            'test-eval-caller-root-handoff','test-native-root-insertion',
            'test-shape-flow-scaling','test-nvm2c-shapes'], 600)
        storage = ['/usr/bin/python3','scripts/ci_qualification_storage.py','run',
            '--output',str(prior / 'archives'),'--temp-parent',str(prior / 'tmp')]
        run('bootstrap', storage + ['--label','original-bootstrap','--',*make,'bootstrap3'], 8000)
        receipt = json.loads((source / 'bin/nanoc_bootstrap.json').read_text())
        assert receipt['phase'] == 'stage2' and receipt['raw_stage1_stage2_equal']
        assert receipt['stage_timeout_seconds'] == 1800 and receipt['shadow_timeout_seconds'] == 30
        assert len(receipt['steps']) == 17 and all(x['exit_code'] == 0 for x in receipt['steps'])
        assert (source / 'bin/nanoc_stage1.nvm').read_bytes() == (source / 'bin/nanoc_stage2.nvm').read_bytes()
        h.write(out / 'bootstrap-receipt.json', receipt)
        run('native-suites', storage + ['--label','original-native-suites','--',*make,
            'test-native-shadows','test-native-shadow-emitter'], 1800)
        log = (out / 'native-suites.stdout').read_text() + (out / 'native-suites.stderr').read_text()
        assert len(re.findall(r'^Ran 36 tests? in ', log, re.MULTILINE)) == 1
        assert len(re.findall(r'^Ran 12 tests? in ', log, re.MULTILINE)) == 1 and 'skipped=' not in log
        run('line-regression', storage + ['--label','compiler-line-splitting','--',*make,
            'test-compiler-line-splitting'], 600,
            dict(env, NANOLANG_TRANSLATOR_SOURCE_COMPILER=str(source / 'bin/nanoc_stage2')))
        assert all(h.sha(source / 'bin' / n) == digest for n,digest in result['images'].items())
        result['bootstrap_steps'] = 17
        result['native_cases'] = 36
        result['emitter_cases'] = 12
        result['original_native_workloads_passed'] = True
    except BaseException as exc:
        primary = exc
        result['failure'] = dict(type=type(exc).__name__, message=str(exc))
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, h.SIGNALS)
        try:
            for unit in scopes:
                stop(unit)
            result['cleanup'] = h.stop_owned()
            result['scopes_empty'] = all(not populated(unit) for unit in scopes)
        except BaseException as exc:
            result['cleanup_failure'] = dict(type=type(exc).__name__, message=str(exc))
            if primary is None:
                primary = exc
        if primary is not None:
            result['original_native_workloads_passed'] = False
        h.write(out / 'result.json', result)
    print(json.dumps(dict(result=str(out / 'result.json'), passed=result.get('original_native_workloads_passed',False))), flush=True)
    if primary is not None:
        raise primary


if __name__ == '__main__':
    main()
