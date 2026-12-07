"""I run one pinned bounded cold batch on /vol1 after actual COMPLETE approval."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import types

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[5]
VOLUME = Path('/vol1')
OUTPUT = VOLUME / 'nanolang/qualification-sidecars'
SYSTEM_BASE = Path('/run/nanolang-reader-qualification')
MODES = (('py312-normal', '/usr/bin/python3.12', False),
         ('py315-normal', '/home/linuxbrew/.linuxbrew/Cellar/python@3.15/3.15.2/bin/python3.15', False),
         ('py312-optimized', '/usr/bin/python3.12', True),
         ('py315-optimized', '/home/linuxbrew/.linuxbrew/Cellar/python@3.15/3.15.2/bin/python3.15', True))
CLEANUP_SECONDS = 2
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)
ENVIRONMENT = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8'}


class Cancelled(BaseException):
    pass


def need(value):
    if not value:
        raise RuntimeError('I refuse my cold-control orchestration.')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, pin):
    need(type(pin) is dict and set(pin) == {'bytes', 'sha256'} and type(pin['bytes']) is int)
    raw = path.read_bytes()
    need(len(raw) == pin['bytes'] and sha(raw) == pin['sha256'])
    return raw


def admit(parent):
    need(VOLUME.is_mount() and parent.is_absolute() and parent == parent.resolve(strict=True) and
         (parent == OUTPUT or OUTPUT in parent.parents) and
         parent.stat().st_dev == VOLUME.stat().st_dev)
    need(os.statvfs(VOLUME).f_favail > 1000 and os.statvfs(parent).f_favail > 1000 and
         os.statvfs(ROOT).f_favail > 1000)


def write(path, raw):
    admit(path.parent)
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def record(path, value):
    write(path, (json.dumps(value, sort_keys=True, indent=2) + '\n').encode())


def sudo(*args):
    subprocess.run(['sudo', '-n', *map(str, args)], check=True, timeout=30, env=ENVIRONMENT)


def mount_state(target):
    rows = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields = line.split()
        if len(fields) >= 10 and fields[4] == str(target):
            separator = fields.index('-')
            rows.append(dict(mounted=True, mount_id=fields[0], device=fields[2],
                root=fields[3], target=fields[4], options=fields[5].split(','),
                fstype=fields[separator+1], source=fields[separator+2],
                super_options=fields[separator+3].split(','), raw=line))
    need(len(rows) <= 1)
    return rows[0] if rows else dict(mounted=False, target=str(target))


def child_limits():
    signal.pthread_sigmask(signal.SIG_SETMASK, [])
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
    # My original provider and tree exceed 8 MiB. This bounds each artifact
    # file; I separately check the two small worker logs below.
    resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024**2, 512 * 1024**2))


def interrupted(signum, frame):
    if signum == signal.SIGINT:
        raise KeyboardInterrupt()
    raise Cancelled(signum)


def package_directories(package, relative):
    parent = package
    for component in Path(relative).parts[:-1]:
        parent = parent / component
        if not parent.exists():
            admit(parent.parent)
            parent.mkdir(mode=0o755)
        parent.chmod(0o755)


def main():
    owner_focus = sys.argv[1:] == ['--owner-focus']
    projection_focus = sys.argv[1:] == ['--projection-focus']
    preparation_focus = sys.argv[1:] == ['--preparation-focus']
    registered_focus = sys.argv[1:] == ['--registered-focus']
    focus = owner_focus or projection_focus or preparation_focus or registered_focus
    focus_name = ('registered' if registered_focus else 'owner' if owner_focus else
                  'projection' if projection_focus else 'preparation')
    need(focus or not sys.argv[1:])
    modes_to_run = (MODES[0], MODES[2]) if registered_focus else MODES[:1] if focus else MODES
    need(BASE == ROOT / 'docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/postreport-descriptive/full-reader-integration-1298')
    # The external review receipt pins this file and cold-execution-pins.json.
    # These checks prevent accidentally staging different reviewed inputs.
    execution_raw = (BASE / 'cold-execution-pins.json').read_bytes()
    pins = json.loads(execution_raw)
    own_raw = checked(Path(__file__).resolve(), pins['driver'])
    original = checked(BASE / 'bootstrap.py', pins['bootstrap'])
    worker_raw = checked(BASE / 'cold_worker.py', pins['worker'])
    manifest_raw = checked(BASE / 'package-manifest.json', pins['package_manifest'])
    source_raw = checked(BASE / 'package-source-map.json', pins['source_map'])
    source_map = json.loads(source_raw)
    need(source_map['bootstrap']['bytes'] == len(original) and source_map['bootstrap']['sha256'] == sha(original))
    nonce = (focus_name + '-focus-' if focus else 'cold-') + str(time.time_ns())
    admit(OUTPUT)
    cohort = OUTPUT / ('fullreader-' + nonce)
    cohort.mkdir(mode=0o700)
    package = cohort / 'package'
    admit(cohort)
    package.mkdir(mode=0o755)
    package.chmod(0o755)
    for relative, ref in sorted(source_map['files'].items()):
        need(not Path(relative).is_absolute() and all(p not in ('', '.', '..') for p in Path(relative).parts))
        raw = checked(ROOT / ref['source'], {key: ref[key] for key in ('bytes', 'sha256')})
        package_directories(package, relative)
        destination = package / relative
        write(destination, raw)
        destination.chmod(0o644)
    write(package / 'package-manifest.json', manifest_raw)
    write(package / 'cold_worker.py', worker_raw)
    write(package / 'qualification-pins.json', execution_raw)
    for name, pin in sorted(pins['qualification'].items()):
        need(Path(name).name == name and name not in ('', '.', '..'))
        raw = checked(BASE / name, pin)
        relative = 'qualification/' + name
        package_directories(package, relative)
        write(package / relative, raw)
    model_map = json.loads(checked(BASE / 'model-source-map.json', pins['qualification']['model-source-map.json']))
    for name, ref in sorted(model_map['files'].items()):
        need(Path(name).name == name and name not in ('', '.', '..'))
        raw = checked(ROOT / ref['source'], {key: ref[key] for key in ('bytes', 'sha256')})
        relative = 'model-sources/' + name
        package_directories(package, relative)
        write(package / relative, raw)
    preparation_map = json.loads(checked(BASE / 'model-inputs.json', pins['qualification']['model-inputs.json']))['preparation_sources']
    for name, ref in sorted(preparation_map['files'].items()):
        need(Path(name).name == name and name not in ('', '.', '..'))
        raw = checked(ROOT / ref['source'], {key: ref[key] for key in ('bytes', 'sha256')})
        relative = 'preparation-model-sources/' + name
        package_directories(package, relative)
        write(package / relative, raw)
    target = SYSTEM_BASE / nonce / 'package'
    before = b"INSTALL_ROOT = '/usr/lib/nanolang/independent-reader-v1'"
    after = ('INSTALL_ROOT = ' + repr(str(target))).encode()
    need(original.count(before) == 1)
    variant = original.replace(before, after, 1)
    need(variant.replace(after, before, 1) == original)
    registration_variant = None
    if registered_focus:
        probe_pin = pins['qualification']['registration_probe.py']
        probe_raw = checked(BASE / 'registration_probe.py', probe_pin)
        probe = types.ModuleType('_registration_fixture_author')
        exec(compile(probe_raw, str(BASE / 'registration_probe.py'), 'exec', dont_inherit=True), probe.__dict__)
        fixture_inputs = json.loads(checked(BASE / 'registration-inputs.json',
            pins['qualification']['registration-inputs.json']))
        original_authority = checked(package / 'core/authority.py',
            {key: source_map['files']['core/authority.py'][key] for key in ('bytes', 'sha256')})
        need(source_map['files']['core/authority.py']['sha256'] == sha(original_authority))
        fixture = probe.prepare(manifest_raw, original_authority, variant, fixture_inputs, probe_pin, target)
        registration_variant = fixture['receipt']
        for relative, raw in (('package-manifest.json', fixture['manifest']), ('core/authority.py', fixture['authority'])):
            admit((package / relative).parent)
            with (package / relative).open('wb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        for relative, raw in fixture['files'].items():
            package_directories(package, relative)
            write(package / relative, raw)
        manifest_raw = fixture['manifest']
        variant = fixture['bootstrap']
        record(cohort / 'registration-variant.json', registration_variant)
    ast.parse(variant)
    write(package / 'bootstrap.py', variant)
    modes = {}
    for current, dirs, files in os.walk(package):
        for name in dirs:
            path = Path(current) / name
            path.chmod(0o755)
            need(not path.is_symlink() and path.stat().st_mode & 0o7777 == 0o755)
            modes[str(path.relative_to(package)) + '/'] = 0o755
        for name in files:
            path = Path(current) / name
            path.chmod(0o644)
            need(not path.is_symlink() and path.stat().st_mode & 0o7777 == 0o644 and path.stat().st_nlink == 1)
            modes[str(path.relative_to(package))] = 0o644
    volume = mount_state(VOLUME)
    need(volume['mounted'] and volume['fstype'] == 'ext4')
    record(cohort / 'plan.json', dict(kind='full_reader_cold_plan', package_sha256=sha(manifest_raw),
           driver_sha256=sha(own_raw), worker_sha256=sha(worker_raw),
           bootstrap_original_sha256=sha(original), bootstrap_variant_sha256=sha(variant),
           only_bootstrap_install_root_substituted=not registered_focus,
           registration_variant=registration_variant, mount_target=str(target),
           source_package=str(package), modes=modes_to_run, package_modes=modes, volume=volume,
           owner_focus_only=owner_focus, projection_focus_only=projection_focus,
           preparation_focus_only=preparation_focus, registered_focus_only=registered_focus,
           max_mode_seconds=300, cleanup_seconds=CLEANUP_SECONDS,
           whole_artifact_acceptance=False, native_execution=False))
    primary = None
    cleanup_errors = []
    children = []
    results = []
    complete = False
    previous_handlers = {}
    try:
        for number in SIGNALS:
            previous_handlers[number] = signal.signal(number, interrupted)
        sudo('chown', '-hR', '-P', 'root:root', '--', package)
        sudo('install', '-d', '-m', '0755', target)
        # Even a failed/timed-out mount call is followed by authoritative state
        # inspection in finally; a boolean return is never the custody source.
        sudo('mount', '--bind', package, target)
        sudo('mount', '-o', 'remount,bind,ro,nosuid,nodev,noexec', target)
        mounted = mount_state(target)
        need(mounted['mounted'] and mounted['fstype'] == 'ext4' and
             {'ro', 'nosuid', 'nodev', 'noexec'} <= set(mounted['options']))
        record(cohort / 'mounted.json', mounted)
        for mode, executable, optimized in modes_to_run:
            admit(cohort)
            folder = cohort / mode
            folder.mkdir(mode=0o700)
            executable_pin = dict(bytes=Path(executable).stat().st_size, sha256=sha(Path(executable).read_bytes()))
            interpreter_policy = json.loads(checked(BASE / 'interpreter-policy.json',
                {key: source_map['files']['interpreter-policy.json'][key] for key in ('bytes', 'sha256')}))
            identities = [row for row in interpreter_policy['interpreters']
                          if row['executable'] == os.path.realpath(executable)]
            need(len(identities) == 1 and identities[0]['files'][os.path.realpath(executable)] == executable_pin)
            argv = [executable, '-I', '-S', '-B'] + (['-O'] if optimized else [])
            argv += [str(target / 'cold_worker.py'), str(target), sha(variant), str(folder),
                     str(len(execution_raw)), sha(execution_raw)]
            if focus:
                argv.append(focus_name + '-focus')
            env = dict(ENVIRONMENT, TMPDIR=str(folder))
            started = time.monotonic()
            admit(folder)
            stdout = (folder / 'stdout.json').open('xb')
            try:
                admit(folder)
                stderr = (folder / 'stderr.txt').open('xb')
                try:
                    mask = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
                    try:
                        worker = subprocess.Popen(argv, stdout=stdout, stderr=stderr, env=env,
                            cwd=folder, start_new_session=True, preexec_fn=child_limits)
                        children.append(worker)
                    finally:
                        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                    timed_out = False
                    try:
                        code = worker.wait(timeout=300)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        os.killpg(worker.pid, signal.SIGKILL)
                        code = worker.wait(timeout=CLEANUP_SECONDS)
                finally:
                    stderr.close()
            finally:
                stdout.close()
            need((folder / 'stdout.json').stat().st_size <= 16 * 1024**2 and
                 (folder / 'stderr.txt').stat().st_size <= 16 * 1024**2)
            result = dict(mode=mode, argv=argv, interpreter=executable_pin, exit_code=code,
                          timed_out=timed_out, seconds=time.monotonic()-started,
                          stdout=sha((folder/'stdout.json').read_bytes()), stderr=sha((folder/'stderr.txt').read_bytes()))
            record(folder / 'receipt.json', result)
            results.append(result)
            record(cohort / ('progress-' + mode + '.json'), dict(results=results, complete=False))
            if code != 0 or timed_out:
                break
            body = json.loads((folder / 'stdout.json').read_bytes())
            if focus:
                need(body['complete'] is True and body[focus_name + '_probe_checked'] is True and
                     body['whole_artifact_graph_tested'] is False)
            else:
                need(body['complete'] is True and body['whole_artifact_graph_tested'] is True and
                     body['whole_artifact']['complete'] is True)
        complete = len(results) == len(modes_to_run) and all(r['exit_code'] == 0 and not r['timed_out'] for r in results)
    except BaseException as error:
        primary = error
    finally:
        cleanup_mask = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
        live = []
        for worker in children:
            try:
                if worker.poll() is None:
                    try:
                        os.killpg(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    worker.wait(timeout=CLEANUP_SECONDS)
            except BaseException as error:
                cleanup_errors.append(dict(stage='child-terminal', pid=worker.pid, error=repr(error)))
            if worker.poll() is None:
                live.append(worker.pid)
        final_mount = None
        try:
            current = mount_state(target)
            if current['mounted'] and not live:
                sudo('umount', target)
            final_mount = mount_state(target)
            if final_mount['mounted']:
                cleanup_errors.append(dict(stage='mount-retained', live_children=live, state=final_mount))
            else:
                for directory in (target, target.parent):
                    if directory.exists():
                        sudo('rmdir', directory)
        except BaseException as error:
            cleanup_errors.append(dict(stage='unmount', error=repr(error)))
            try:
                final_mount = mount_state(target)
            except BaseException as second:
                cleanup_errors.append(dict(stage='mount-state', error=repr(second)))
        cleanup = dict(children=[dict(pid=w.pid, returncode=w.poll()) for w in children],
                       live_children=live, mount=final_mount, errors=cleanup_errors)
        try:
            record(cohort / 'cleanup.json', cleanup)
        except BaseException as error:
            cleanup_errors.append(dict(stage='cleanup-receipt', error=repr(error)))
        try:
            signal.pthread_sigmask(signal.SIG_SETMASK, cleanup_mask)
        except BaseException as error:
            if primary is None:
                primary = error
            else:
                cleanup_errors.append(dict(stage='deferred-cancellation', error=repr(error)))
        for number, handler in previous_handlers.items():
            signal.signal(number, handler)
    result = dict(kind='full_reader_cold_batch', complete=complete and not cleanup_errors and primary is None,
        results=results, cleanup=cleanup, primary_error=None if primary is None else repr(primary),
        owner_focus_only=owner_focus, projection_focus_only=projection_focus,
        preparation_focus_only=preparation_focus, registered_focus_only=registered_focus,
        whole_artifact_graph_tested=complete and not focus, native_execution=False)
    try:
        record(cohort / 'result.json', result)
    except BaseException as error:
        if primary is None:
            primary = error
        else:
            primary.add_note('I also failed to write my final cold result: ' + repr(error))
        result['complete'] = False
        result['primary_error'] = repr(primary)
    try:
        print(json.dumps(dict(cohort=str(cohort), **result)))
    except BaseException as error:
        if primary is None:
            primary = error
        else:
            primary.add_note('I also failed to publish my cold summary: ' + repr(error))
    if primary is not None:
        primary.add_note('I retain my cold batch and cleanup receipt at ' + str(cohort))
        if cleanup_errors:
            primary.add_note('I also retain cleanup errors: ' + repr(cleanup_errors))
        raise primary
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
