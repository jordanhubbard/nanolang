"""I build one original Darwin seed and attempt its unchanged setup once."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import signal
import stat
import subprocess
import sys

TASK = Path('/Users/jkh/.local/state/nanolang/qualification/source-prep.Okuxyq')
SOURCE = Path('/Users/jkh/.worktrees/nanolang/mac-original-9d-Okuxyq')
COMMIT = '9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
TREE = 'b1c806d7b08aae74c908de94859d82bcddac6c2e'
CLANG = '/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang'
DEVELOPER = '/Applications/Xcode.app/Contents/Developer'


def main():
    sampling = sys.argv[1:] == ['--cold-cpu-diagnostic']
    cold = sampling or sys.argv[1:] == ['--cold-phase-diagnostic']
    phase = cold or sys.argv[1:] == ['--phase-diagnostic']
    assert (len(sys.argv) == 1 or phase) and platform.system() == 'Darwin' and platform.machine() == 'arm64'
    assert Path.cwd() == SOURCE and TASK == TASK.resolve(strict=True)
    helper = TASK / 'run.py'
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == '85cd9fd997e69c9c54228827e9eaf1cb7cae60f7ca9edcdb1f2f20a3317981bf'
    spec = importlib.util.spec_from_file_location('approved_native_helper', helper)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)  # Its checkout/build main is guarded by __main__.
    h.VOLUME = Path('/System/Volumes/Data')
    h.OUTPUT = TASK
    def admit(parent, *, headroom=False):
        # APFS firmlinks can put this mount and its apparent parent on one device.
        # Path.is_mount() then returns false; require the native mount-table row.
        table = subprocess.check_output(['/sbin/mount'], text=True, timeout=15,
                                        env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
        rows = [line for line in table.splitlines()
                if ' on /System/Volumes/Data (' in line]
        h.need(len(rows) == 1 and rows[0].startswith('/dev/') and
               rows[0].split(' on /System/Volumes/Data (', 1)[1].startswith('apfs,') and
               'read-only' not in rows[0] and not h.VOLUME.is_symlink() and
               parent == parent.resolve(strict=True) and
               (parent == TASK or TASK in parent.parents) and
               parent.stat().st_dev == h.VOLUME.stat().st_dev and
               os.statvfs(h.VOLUME).f_favail > 1000 and
               os.statvfs(parent).f_favail > 1000)
        if headroom:
            h.need(os.statvfs(parent).f_bavail * os.statvfs(parent).f_frsize >= 8 * 1024**3)
    h.admit = admit
    h.admit(TASK, headroom=True)
    out = TASK / ('focused-shadow-cpu-cold' if sampling else
                  'focused-shadow-phase-cold' if cold else
                  'focused-shadow-phase' if phase else 'focused-native-sdk-bound')
    out.mkdir(mode=0o700)  # Refuse a second invocation; retain every first outcome.
    for name in (('tmp',) if phase else ('tmp', 'cache')):
        (out / name).mkdir(mode=0o700)
    env = dict(HOME=str(Path.home()), PATH='/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin',
               LANG='C', LC_ALL='C', DEVELOPER_DIR=DEVELOPER, CC=CLANG,
               SDKROOT=DEVELOPER + '/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.0.sdk',
               TMPDIR=str(out / 'tmp'), NANO_BUILD_CACHE=str(out / 'cache'),
               PYTHONDONTWRITEBYTECODE='1', GIT_CONFIG_NOSYSTEM='1',
               GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0')

    def read(argv):
        return subprocess.check_output(argv, cwd=SOURCE, env=env, timeout=15, text=True).strip()

    def identity():
        assert read(['/usr/bin/git', 'rev-parse', 'HEAD']) == COMMIT
        assert read(['/usr/bin/git', 'rev-parse', 'HEAD^{tree}']) == TREE
        assert read(['/usr/bin/git', 'diff', '--exit-code', 'HEAD', '--']) == ''
        assert not (SOURCE / 'docs/evidence').exists()
        assert h.sha(SOURCE / 'tests/selfhost_shadow_emitter.nano') == '0540dbbddf2c22f444be65cd50140932e3b71ffbc0b212bb8eb0fc9aa3435f62'
        assert h.sha(SOURCE / 'src/module_builder.c') == 'bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc'
        value = dict(clang_sha256=h.sha(Path(CLANG)),
                     sdk=read(['/usr/bin/xcrun', '--sdk', 'macosx', '--show-sdk-path']),
                     sdk_version=read(['/usr/bin/xcrun', '--sdk', 'macosx', '--show-sdk-version']))
        if sampling:
            value.update(sampler_sha256=h.sha(Path('/usr/bin/sample')),
                         ps_sha256=h.sha(Path('/bin/ps')))
        return value

    def cache_identity(root):
        rows = []
        for p in sorted(root.rglob('*')):
            mode = p.lstat().st_mode
            if stat.S_ISLNK(mode):
                target = os.readlink(p)
                assert not Path(target).is_absolute() and root in p.resolve(strict=True).parents
                rows.append([str(p.relative_to(root)), 'symlink', target])
            elif stat.S_ISREG(mode):
                rows.append([str(p.relative_to(root)), 'file', h.sha(p)])
            else:
                assert stat.S_ISDIR(mode)
                rows.append([str(p.relative_to(root)), 'directory'])
        return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()

    def sampled_command(argv, cwd, environment, output, name, timeout):
        assert sampling and name == 'phase-probe' and timeout == 300
        h.admit(output, headroom=True)
        started = h.time.monotonic()
        observer = dict(started=False, timed_out=False, error=None)
        sampler = None
        seen_dispatch = False
        position = 0
        pending = b''

        def spawn(args, stdout, stderr):
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, h.SIGNALS)
            try:
                process = subprocess.Popen(list(map(str, args)), cwd=cwd,
                    env=environment, stdin=subprocess.DEVNULL, stdout=stdout,
                    stderr=stderr, start_new_session=True, preexec_fn=h.child_start)
                h.OWNED.append(process)
                return process
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)

        def stop(process):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            return process.wait(timeout=2)

        with (output / (name + '.stdout')).open('xb') as stdout, \
             (output / (name + '.stderr')).open('xb') as stderr, \
             (output / 'sample.stdout').open('xb') as sample_stdout, \
             (output / 'sample.stderr').open('xb') as sample_stderr:
            parent = spawn(argv, stdout, stderr)
            deadline = started + timeout
            expired = False
            while parent.poll() is None:
                if h.time.monotonic() >= deadline:
                    expired = True
                    stop(parent)
                    break
                with (output / (name + '.stderr')).open('rb') as stream:
                    stream.seek(position)
                    pending += stream.read(65536)
                    position = stream.tell()
                assert len(pending) <= 1024 * 1024
                while b'\n' in pending:
                    line, pending = pending.split(b'\n', 1)
                    if not line.startswith(b'{"event":"cseed-shadow-phase"'):
                        continue
                    event = json.loads(line)
                    if event['phase'] != 'dispatch-start':
                        continue
                    assert not seen_dispatch
                    seen_dispatch = True
                    try:
                        target = event['pid']
                        assert type(target) is int and target > 0 and target != parent.pid
                        assert event['clock_ok'] and event['value'] == 10
                        check = subprocess.run(['/bin/ps', '-p', str(target), '-o', 'ppid='],
                            env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'},
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=1, text=True, check=True)
                        assert check.stdout.strip() == str(parent.pid) and parent.poll() is None
                        observer.update(target_pid=target, verified_parent_pid=parent.pid,
                                        dispatch_event=event)
                        args = ['/usr/bin/sample', str(target), '3', '10', '-mayDie',
                                '-fullPaths', '-file', str(output / 'sample.txt')]
                        sampler = spawn(args, sample_stdout, sample_stderr)
                        observer.update(started=True, argv=args, pid=sampler.pid)
                        sample_deadline = h.time.monotonic() + 8
                    except Exception as exc:
                        observer['error'] = dict(type=type(exc).__name__, message=str(exc))
                if sampler is not None and sampler.poll() is None and h.time.monotonic() >= sample_deadline:
                    observer['timed_out'] = True
                    stop(sampler)
                try:
                    parent.wait(timeout=min(0.01, max(0.0001, deadline - h.time.monotonic())))
                except subprocess.TimeoutExpired:
                    pass
            product_seconds = h.time.monotonic() - started
            expired = expired or product_seconds >= timeout
            if sampler is not None:
                try:
                    sampler.wait(timeout=max(0.0001, sample_deadline - h.time.monotonic()))
                except subprocess.TimeoutExpired:
                    observer['timed_out'] = True
                    stop(sampler)
                observer['returncode'] = sampler.returncode
        for stream_name in ('stdout', 'stderr', 'txt'):
            p = output / ('sample.' + stream_name)
            if p.exists():
                observer[stream_name] = dict(bytes=p.stat().st_size, sha256=h.sha(p))
        observer['collected'] = (observer['started'] and observer['error'] is None and
            not observer['timed_out'] and observer.get('returncode') == 0 and
            observer.get('txt', {}).get('bytes', 0) > 0)
        h.write(output / 'sample.json', observer)
        record = dict(argv=list(map(str, argv)), cwd=str(cwd), pid=parent.pid,
            returncode=parent.returncode, timed_out=expired, seconds=product_seconds,
            timeout_seconds=timeout, sample_collected=observer['collected'])
        for stream_name in ('stdout', 'stderr'):
            p = output / (name + '.' + stream_name)
            record[stream_name] = dict(bytes=p.stat().st_size, sha256=h.sha(p))
        h.write(output / (name + '.json'), record)
        print(json.dumps(dict(event='sampled-command-completed', **record)), flush=True)
        return record

    old_cache = TASK / 'focused-native-sdk-bound/cache'
    for sig in h.SIGNALS:
        signal.signal(sig, h.interrupt)
    result = dict(kind=('one_original_darwin_shadow_phase_probe' if phase else
                        'one_original_darwin_seed_setup'), source=COMMIT, tree=TREE,
                  source_path=str(SOURCE), environment=env, full_emitter_12_passed=False,
                  release_accepted=False, image_reuse=phase, failure=None,
                  phase_diagnostic=phase, build_repeated=False)
    primary = None
    try:
        result['before'] = identity()
        assert result['before']['sdk_version'] == '27.0'
        assert result['before']['sdk'] == env['SDKROOT']
        seed = SOURCE / 'bin/nanoc_c'
        if phase:
            assert h.sha(seed) == '5ee698720cad83d84885b7cb0ae9b446bc1509e95dbebef4cc344e99bd00ef58'
            h.admit(old_cache)
            result['original_cache_before_sha256'] = cache_identity(old_cache)
            if cold:
                (out / 'cache').mkdir(mode=0o700)
                assert list((out / 'cache').iterdir()) == []
            else:
                result['cache_clone'] = h.command(['/bin/cp', '-cR', old_cache, out / 'cache'],
                                                  SOURCE, env, out, 'cache-clone', 30)
                assert result['cache_clone']['returncode'] == 0 and not result['cache_clone']['timed_out']
                assert cache_identity(out / 'cache') == result['original_cache_before_sha256']
            env.update(NANO_SHADOW_PHASE_TRACE='1', NANO_SHADOW_TRACE='1')
            result['cache_is_warm_clone'] = not cold
            result['cache_initially_empty'] = cold
        else:
            assert not seed.exists()
            result['build'] = h.command(['/usr/bin/make', '-f', 'Makefile.gnu', '-j2',
                                        'bin/nanoc_c', 'CC=' + CLANG],
                                       SOURCE, env, out, 'build', 900)
        if phase or (result['build']['returncode'] == 0 and not result['build']['timed_out']):
            result['seed_before_sha256'] = h.sha(seed)
            name = 'phase-probe' if phase else 'ordinary'
            h.admit(out, headroom=True)
            command = sampled_command if sampling else h.command
            result[name] = command([seed, SOURCE / 'tests/selfhost_shadow_emitter.nano',
                                      '-o', out / ('observed-emitter' if phase else 'ordinary-emitter')],
                                     SOURCE, env, out, name, 300)
            result['seed_after_sha256'] = h.sha(seed)
            assert result['seed_before_sha256'] == result['seed_after_sha256']
            if sampling:
                assert result[name]['sample_collected']
    except BaseException as exc:
        primary = exc
        result['failure'] = dict(type=type(exc).__name__, message=str(exc))
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, h.SIGNALS)
        result['cleanup'] = h.stop_owned()
        try:
            if phase and 'original_cache_before_sha256' in result:
                result['original_cache_after_sha256'] = cache_identity(old_cache)
                assert result['original_cache_before_sha256'] == result['original_cache_after_sha256']
            result['after'] = identity()
            assert result['before'] == result['after']
        except BaseException as exc:
            result['identity_failure'] = dict(type=type(exc).__name__, message=str(exc))
            if primary is None:
                primary = exc
        result['ordinary_setup_passed'] = (not phase and primary is None and
            result.get('ordinary', {}).get('returncode') == 0 and
            result.get('ordinary', {}).get('timed_out') is False)
        h.write(out / 'result.json', result)
    print(json.dumps(dict(result=str(out / 'result.json'),
                          ordinary_setup_passed=result['ordinary_setup_passed'])), flush=True)
    if primary is not None:
        raise primary
    if phase:
        raise SystemExit(0 if result.get('phase-probe', {}).get('returncode') == 0 else 1)
    if not result['ordinary_setup_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
