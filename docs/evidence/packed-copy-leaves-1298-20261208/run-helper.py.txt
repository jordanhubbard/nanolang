"""I build one pinned original seed locally and diagnose its original setup once.

I preserve the original shadow10/command300 limits. My optional second command
changes only existing trace switches after a failure; it is no timing comparison.
"""
import hashlib
import json
import os
import resource
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
SOURCE = '9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
VOLUME = Path('/vol1')
OUTPUT = VOLUME / 'nanolang/qualification-sidecars'
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)
OWNED = []


class Cancelled(BaseException):
    pass


def need(value):
    if not value:
        raise RuntimeError('I refuse my source-pinned local emitter diagnostic.')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while raw := stream.read(1024 * 1024):
            digest.update(raw)
    return digest.hexdigest()


def admit(parent, *, headroom=False):
    need(VOLUME.is_mount() and parent == parent.resolve(strict=True) and
         (parent == OUTPUT or OUTPUT in parent.parents) and
         parent.stat().st_dev == VOLUME.stat().st_dev and
         os.statvfs(VOLUME).f_favail > 1000 and os.statvfs(parent).f_favail > 1000)
    if headroom:
        need(os.statvfs(parent).f_bavail * os.statvfs(parent).f_frsize >= 8 * 1024**3)


def write(path, value):
    admit(path.parent)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def stop_owned():
    records = []
    for child in OWNED:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=2)
        records.append(dict(pid=child.pid, returncode=child.returncode))
    return records


def interrupt(signum, frame):
    if signum == signal.SIGINT:
        raise KeyboardInterrupt()
    raise Cancelled(signum)


def child_start():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 * 1024**3, 2 * 1024**3))
    signal.pthread_sigmask(signal.SIG_SETMASK, [])


def command(argv, cwd, env, output, name, timeout):
    admit(output, headroom=name in ('clone', 'checkout', 'build', 'ordinary', 'trace'))
    started = time.monotonic()
    with (output / (name + '.stdout')).open('xb') as stdout, \
         (output / (name + '.stderr')).open('xb') as stderr:
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
        try:
            child = subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env,
                stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                start_new_session=True, preexec_fn=child_start)
            OWNED.append(child)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        expired = False
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            expired = True
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            code = child.wait(timeout=2)
    record = dict(argv=list(map(str, argv)), cwd=str(cwd), pid=child.pid,
        returncode=code, timed_out=expired, seconds=time.monotonic()-started,
        timeout_seconds=timeout,
        stdout=dict(bytes=(output/(name+'.stdout')).stat().st_size, sha256=sha(output/(name+'.stdout'))),
        stderr=dict(bytes=(output/(name+'.stderr')).stat().st_size, sha256=sha(output/(name+'.stderr'))))
    write(output / (name + '.json'), record)
    print(json.dumps(dict(event='command-completed', name=name, returncode=code,
                         timed_out=expired, seconds=record['seconds'])), flush=True)
    return record


def main():
    need(len(sys.argv) == 1 and ROOT == Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204'))
    admit(OUTPUT)
    output = OUTPUT / ('original-emitter-local-' + str(time.time_ns()))
    output.mkdir(mode=0o700)
    env = {key: os.environ[key] for key in ('HOME', 'USER', 'LOGNAME') if key in os.environ}
    env.update(PATH='/usr/bin:/bin', LANG='C.UTF-8', LC_ALL='C.UTF-8', CC='/usr/bin/gcc',
        GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0')
    for directory in ('tmp', 'cache'):
        admit(output)
        (output / directory).mkdir(mode=0o700)
    env.update(TMPDIR=str(output/'tmp'), NANO_BUILD_CACHE=str(output/'cache'))
    write(output/'plan.json', dict(kind='single_original_source_local_setup_diagnosis',
        source=SOURCE, host=os.uname().nodename, machine=os.uname().machine,
        original_shadow_seconds=10, original_setup_budget_seconds=300,
        build_budget_seconds=1500, build_parallelism=2,
        core_limit_bytes=0, per_child_file_limit_bytes=2 * 1024**3,
        ordinary_cache_initially_cold=True, cache=str(output/'cache'), tmpdir=str(output/'tmp'),
        ordinary_attempts=1, trace_attempts_at_most=1, trace_only_after_failure=True,
        source_clone_shared_objects_read_only=True, output_root=str(output),
        historical_evidence_only_excluded='docs/evidence',
        runner_sha256=sha(Path(__file__).resolve()), full_suite_run=False,
        full_native_platform_accepted=False, release_accepted=False))
    previous = {n: signal.signal(n, interrupt) for n in SIGNALS}
    primary = None
    records = {}
    try:
        records['clone'] = command(['/usr/bin/git','clone','--shared','--no-checkout',str(ROOT),str(output/'source')],
            ROOT, env, output, 'clone', 120)
        need(records['clone']['returncode'] == 0 and not records['clone']['timed_out'])
        source = output/'source'
        # I exclude only historical evidence, not compiler/test/library inputs.
        patterns = b'/*\n!/docs/evidence/\n'
        admit(source/'.git/info')
        with (source/'.git/info/sparse-checkout').open('xb') as stream:
            stream.write(patterns)
        records['sparse_config'] = command(['/usr/bin/git','config','core.sparseCheckout','true'],
            source, env, output, 'sparse-config', 20)
        records['sparse_mode'] = command(['/usr/bin/git','config','core.sparseCheckoutCone','false'],
            source, env, output, 'sparse-mode', 20)
        need(records['sparse_config']['returncode'] == records['sparse_mode']['returncode'] == 0)
        write(output/'source-layout.json', dict(excluded_only='docs/evidence',
            patterns=patterns.decode('ascii'), pattern_sha256=hashlib.sha256(patterns).hexdigest(),
            compiler_test_library_inputs_excluded=False))
        records['checkout'] = command(['/usr/bin/git','checkout','--detach',SOURCE], source, env, output, 'checkout', 120)
        need(records['checkout']['returncode'] == 0 and not records['checkout']['timed_out'])
        records['tree'] = command(['/usr/bin/git','rev-parse','HEAD^{tree}'], source, env, output, 'tree', 20)
        records['clean_before'] = command(['/usr/bin/git','diff','--exit-code','HEAD','--'], source, env, output, 'clean-before', 30)
        need(records['tree']['returncode'] == records['clean_before']['returncode'] == 0)
        need((output/'tree.stdout').read_text().strip() == 'b1c806d7b08aae74c908de94859d82bcddac6c2e')
        need(not (source/'docs/evidence').exists() and
             all((source/name).exists() for name in ('src', 'src_nano', 'modules', 'std', 'stdlib',
                 'tests/selfhost_shadow_emitter.nano', 'Makefile.gnu', 'GNUmakefile', 'scripts')))
        records['git_version'] = command(['/usr/bin/git','--version'], source, env, output, 'git-version', 20)
        need(records['git_version']['returncode'] == 0 and not records['git_version']['timed_out'])
        records['compiler'] = command(['/usr/bin/gcc','--version'], source, env, output, 'compiler', 20)
        need(records['compiler']['returncode'] == 0 and not records['compiler']['timed_out'])
        write(output/'tool.json', dict(compiler_path=str(Path('/usr/bin/gcc').resolve()),
            compiler_sha256=sha(Path('/usr/bin/gcc').resolve()), make_sha256=sha(Path('/usr/bin/make')),
            git_path='/usr/bin/git', git_sha256=sha(Path('/usr/bin/git'))))
        records['build'] = command(['/usr/bin/make','-f','Makefile.gnu','-j2','CC=/usr/bin/gcc','bin/nanoc_c'],
            source, env, output, 'build', 1500)
        need(records['build']['returncode'] == 0 and not records['build']['timed_out'])
        binary = source/'bin/nanoc_c'
        write(output/'seed.json', dict(path=str(binary), bytes=binary.stat().st_size, sha256=sha(binary),
            fixture_sha256=sha(source/'tests/selfhost_shadow_emitter.nano'),
            main_sha256=sha(source/'src/main.c'), env_sha256=sha(source/'src/env.c')))
        fixture = source/'tests/selfhost_shadow_emitter.nano'
        records['ordinary'] = command([binary, fixture, '-o', output/'ordinary-emitter'], source, env, output, 'ordinary', 300)
        if records['ordinary']['returncode'] != 0 or records['ordinary']['timed_out']:
            trace_env = dict(env, NANO_SHADOW_TRACE='1', NANO_SHADOW_PHASE_TRACE='1')
            records['trace'] = command([binary, fixture, '-o', output/'trace-emitter'], source,
                trace_env, output, 'trace', 300)
            # I preserve all raw trace bytes; these are only bounded summaries.
            phases = []
            last_shadow = None
            with (output/'trace.stderr').open(errors='replace') as trace:
                for line in trace:
                    if line.startswith('{"event":') and len(line) <= 16384:
                        try:
                            value = json.loads(line)
                        except ValueError:
                            continue
                        if value.get('event') in ('cseed-shadow-phase', 'cseed-shadow-status'):
                            phases.append(value)
                        elif value.get('event') in ('shadow-start', 'shadow-end'):
                            last_shadow = value
            write(output/'trace-summary.json', dict(phases=phases, last_shadow=last_shadow,
                timing_comparison_claimed=False, warmed_cache_possible=True))
        records['clean_after'] = command(['/usr/bin/git','diff','--exit-code','HEAD','--'],
            source, env, output, 'clean-after', 30)
        need(records['clean_after']['returncode'] == 0)
        need(sha(binary) == json.loads((output/'seed.json').read_text())['sha256'])
    except BaseException as error:
        primary = error
    finally:
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
        try:
            cleanup = stop_owned()
            write(output/'cleanup.json', dict(children=cleanup, live_children=[]))
        except BaseException as error:
            if primary is None:
                primary = error
        finally:
            for n,h in previous.items():
                signal.signal(n,h)
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            except BaseException as error:
                if primary is None:
                    primary = error
                else:
                    primary.add_note('I retain a deferred cleanup interruption: ' + repr(error))
    result = dict(kind='original_emitter_local_diagnostic', output=str(output), records=records,
        orchestration_complete=primary is None, error=None if primary is None else repr(primary),
        ordinary_setup_passed=(records.get('ordinary',{}).get('returncode') == 0 and
                               records.get('ordinary',{}).get('timed_out') is False),
        native_compiler_attempted='ordinary' in records,
        full_suite_run=False, full_native_platform_accepted=False, release_accepted=False)
    write(output/'result.json',result)
    print(json.dumps(result,sort_keys=True))
    if primary is not None:
        raise primary
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
