"""I budget native builds explicitly and reap failed process groups."""
import os
import signal
import shlex
import subprocess


class ProcessCleanupTimeout(subprocess.TimeoutExpired):
    """I reached my cleanup deadline after signaling the process group."""


def native_compile_timeout(default=600):
    """I share the existing host-build budget without changing guest limits."""
    try:
        timeout = int(os.environ.get('CMD_TIMEOUT', str(default)))
    except ValueError as error:
        raise ValueError('I require a positive integer native compilation timeout.') from error
    if timeout < 1:
        raise ValueError('I require a positive integer native compilation timeout.')
    return timeout


def native_link_flags():
    """I inherit build instrumentation unless my caller explicitly overrides it."""
    return shlex.split(os.environ.get('NANO_LDFLAGS', os.environ.get('LDFLAGS', '')))


def objects_before_archives(inputs):
    """I stably order an object/archive-only closure for single-pass linkers.

    I preserve duplicate inputs and archive order. Link flags, groups and runtime
    libraries belong outside this list; I do not infer dependencies among archives.
    """
    inputs = list(inputs)
    return ([p for p in inputs if not os.fspath(p).endswith('.a')] +
            [p for p in inputs if os.fspath(p).endswith('.a')])


def run_captured(args, *, timeout, build=False, stderr=subprocess.PIPE, **kwargs):
    """I capture output and kill the whole session on timeout or interruption."""
    budget = native_compile_timeout() if build else timeout
    command = list(map(str, args))
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr,
                               start_new_session=True, **kwargs)
    try:
        stdout, stderr = process.communicate(timeout=budget)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.communicate(timeout=10)
        except subprocess.TimeoutExpired as error:
            raise ProcessCleanupTimeout(command, error.timeout, error.output, error.stderr) from error
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
