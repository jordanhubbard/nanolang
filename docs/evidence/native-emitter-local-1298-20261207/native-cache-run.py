"""I run the unpassed original cache/worker leg with my qualified local producer."""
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
    out = prior / 'cache-workers'
    out.mkdir(mode=0o700)
    for name in ('tmp', 'cache', 'archives'):
        (out / name).mkdir(mode=0o700)
    env = dict(HOME=str(Path.home()), PATH='/usr/bin:/bin', CC='/usr/bin/gcc',
        LANG='C.UTF-8', LC_ALL='C.UTF-8', TMPDIR=str(out / 'tmp'),
        NANO_BUILD_CACHE=str(out / 'cache'), PYTHONDONTWRITEBYTECODE='1',
        GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0',
        NANOLANG_QUALIFICATION_ARCHIVES=str(out / 'archives'))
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
        local_worker=True, hosted_CI=False, release_accepted=False, kind='original_local_cache_workers', steps={}, controller_pid=os.getpid())
    print(json.dumps(dict(event='native-cache-started', output=str(out), pid=os.getpid())), flush=True)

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
                    producer_images={name:h.sha(source / 'bin' / name) for name in producer},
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
        completed = prior / 'resume-retained-closure'
        previous = json.loads((completed / 'result.json').read_text())
        assert previous['candidate'] == CANDIDATE and previous['original_native_workloads_passed']
        assert previous['scopes_empty'] and not previous['hosted_CI'] and not previous['release_accepted']
        committed = ROOT / 'docs/evidence/native-emitter-local-1298-20261207/native-original-result.json'
        assert (completed / 'result.json').read_bytes() == committed.read_bytes()
        before = json.loads((completed / 'source-tools-before.json').read_text())
        receipt = json.loads((completed / 'bootstrap-receipt.json').read_text())
        assert receipt == json.loads((source / 'bin/nanoc_bootstrap.json').read_text())
        assert receipt['phase'] == 'stage2' and receipt['raw_stage1_stage2_equal']
        assert len(receipt['steps']) == 17 and all(x['exit_code'] == 0 for x in receipt['steps'])
        assert receipt['stage_timeout_seconds'] == 1800 and receipt['shadow_timeout_seconds'] == 30
        producer = dict(previous['images'], **receipt['artifacts'])
        assert all(h.sha(source / 'bin' / n) == digest for n,digest in producer.items())
        tracked = list(before['sources'])
        retained = list(before['retained_inputs'])
        original = guard()
        assert original['sources'] == before['sources'] and original['retained_inputs'] == before['retained_inputs']
        for name,digest in before['tools'].items():
            assert h.sha(Path(name)) == digest
            if name in original['tools']:
                assert original['tools'][name] == digest
        result['reused_producer'] = dict(result=str(completed / 'result.json'),
            sha256=h.sha(completed / 'result.json'), bootstrap_receipt=str(completed / 'bootstrap-receipt.json'),
            bootstrap_receipt_sha256=h.sha(completed / 'bootstrap-receipt.json'), images=producer,
            scope='I reuse the exact qualified producer inputs and images; I do not rerun its passing bootstrap or suites.')
        h.write(out / 'source-tools-before.json', original)
        make = ['/usr/bin/make', '-f', 'Makefile.gnu', '-j1', 'CC=/usr/bin/gcc']
        run('array-regression', ['/usr/bin/python3', '-m', 'unittest', '-v',
            'tests.test_native_array_write_inference', 'tests.test_native_record_pointer_storage'], 600)
        storage = ['/usr/bin/python3', 'scripts/ci_qualification_storage.py', 'run',
            '--output', str(out / 'archives'), '--temp-parent', str(out / 'tmp')]
        run('cache-workers', storage + ['--label', 'original-cache-workers', '--', *make,
            'test-bytecode-shadows', 'test-module-assembly-workers'], 9000)
        result['worker_probe_sha256'] = h.sha(source / 'obj/test_module_assembly_workers')
        result['original_cache_workers_passed'] = True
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
            result['original_cache_workers_passed'] = False
        h.write(out / 'result.json', result)
    print(json.dumps(dict(result=str(out / 'result.json'), passed=result.get('original_cache_workers_passed',False))), flush=True)
    if primary is not None:
        raise primary


if __name__ == '__main__':
    main()
