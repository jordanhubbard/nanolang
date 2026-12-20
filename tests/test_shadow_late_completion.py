"""I reject a shadow child whose clean exit I first observe after my deadline.

Issue #1249: every shadow supervisor polled waitpid before reading
CLOCK_MONOTONIC and broke out on a reap, so a parent paused during its polling
sleep accepted a child it only saw finish after the deadline. I check the
shared helper deterministically, then pause each real supervisor (the C seed
compiler, nano_virt and the shipped runtime header) with SIGSTOP while its
shadow child exits cleanly.
"""
from contextlib import closing
from pathlib import Path
import json
import os
import select
import signal
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]

HELPER_PROBE = r'''
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
static const char *mode;
static pid_t child;
static int sleeps, kills, clocks;
static int probe_nanosleep(const struct timespec *request, struct timespec *remaining) {
    /* I model a parent paused during its first polling sleep. */
    if (!strcmp(mode, "late") && sleeps++ == 0) {
        siginfo_t info;
        if (waitid(P_PID, child, &info, WEXITED | WNOWAIT) != 0) return -1;
        struct timespec pause = {1, 300000000};
        return nanosleep(&pause, remaining);
    }
    return nanosleep(request, remaining);
}
static int probe_kill(pid_t pid, int sig) { kills++; return kill(pid, sig); }
static int probe_clock_gettime(clockid_t id, struct timespec *now) {
    clocks++;
    if (!strcmp(mode, "clock-start")) return -1;
    if (!strcmp(mode, "clock-reaped") && clocks > 1) { errno = EINVAL; return -1; }
    return clock_gettime(id, now);
}
#define nanosleep probe_nanosleep
#define kill probe_kill
#define clock_gettime probe_clock_gettime
#include "runtime/shadow_timeout.h"
#undef nanosleep
int main(int argc, char **argv) {
    if (argc != 2) return 10;
    mode = argv[1];
    child = fork();
    if (child < 0) return 11;
    if (child == 0) {
        if (!strcmp(mode, "hang") || !strcmp(mode, "clock-start")) for (;;) pause();
        if (!strcmp(mode, "clock-reaped")) _exit(0);
        if (!strcmp(mode, "failure")) _exit(7);
        nanosleep(&(struct timespec){.tv_nsec = 50000000L}, NULL);
        _exit(0);
    }
    /* I let the clock-reaped child finish so my first poll reaps it. */
    if (!strcmp(mode, "clock-reaped")) {
        siginfo_t info;
        if (waitid(P_PID, child, &info, WEXITED | WNOWAIT) != 0) return 12;
    }
    int status = -1;
    int outcome = nl_shadow_supervise_child(child, 1, &status);
    int gone = waitpid(child, NULL, WNOHANG) < 0 && errno == ECHILD;
    printf("%d %d %d %d\n", outcome, kills, gone,
           WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status));
    return 0;
}
'''

RUNTIME_PROBE = r'''
#include <stdio.h>
#include <unistd.h>
#include "runtime/shadow_runner.h"
static const char *gate;
static int entry(void) {
    while (access(gate, F_OK) != 0) {
        nanosleep(&(struct timespec){.tv_nsec = 1000000L}, NULL);
    }
    return 0;
}
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    gate = argv[1];
    int status = nl_run_shadow_entry(entry, 1);
    fprintf(stderr, "result=%d\n", status);
    return status;
}
'''

SHADOW_SOURCE = """extern fn file_exists(path: string) -> bool
fn main() -> int {{ return 0 }}
shadow main {{
    unsafe {{ while (== (file_exists {gate}) false) {{}} }}
    assert (== (main) 0)
}}
"""


def build(directory, source, name):
    binary = Path(directory) / name
    built = subprocess.run(["cc", "-std=c99", "-D_POSIX_C_SOURCE=200809L",
                            "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "src"),
                            "-x", "c", "-", "-o", str(binary)], input=source,
                           text=True, capture_output=True, timeout=60)
    if built.returncode != 0:
        raise AssertionError(built.stderr)
    return binary


def children(pid):
    """I list forked (not exec'd) children: their command is my supervisor's."""
    listed = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,stat=,comm="],
                            capture_output=True, text=True, timeout=5).stdout
    found = {}
    commands = {}
    for line in listed.splitlines():
        fields = line.split(None, 3)
        if len(fields) == 4:
            commands[int(fields[0])] = Path(fields[3]).name
    for line in listed.splitlines():
        fields = line.split(None, 3)
        if len(fields) == 4 and int(fields[1]) == pid and (
                fields[2].startswith("Z") or commands[int(fields[0])] == commands.get(pid)):
            found[int(fields[0])] = fields[2]
    return found


def release_and_observe_exit(process, child, release_gate, deadline, note):
    if hasattr(select, "kqueue"):
        # My Darwin process list can omit a zombie. I subscribe while it lives.
        with closing(select.kqueue()) as queue:
            event = select.kevent(child, filter=select.KQ_FILTER_PROC,
                                  flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                                  fflags=select.KQ_NOTE_EXIT)
            queue.control([event], 0, 0)
            release_gate.touch()
            events = queue.control(None, 1, deadline)
            if events and events[0].fflags & select.KQ_NOTE_EXIT:
                return
    else:
        release_gate.touch()
        stop_by = time.monotonic() + deadline
        while time.monotonic() < stop_by:
            child_state = children(process.pid).get(child, "")
            if child_state.startswith("Z"):
                return
            if not child_state:
                raise AssertionError(f"{note}: shadow child disappeared before resume")
            time.sleep(0.01)
    raise AssertionError(f"{note}: child did not exit before its deadline")


def paused_until_late(process, deadline_seconds, environment_note, release_gate):
    """I stop the supervisor while its child runs, wait for the child to exit
    cleanly, hold the supervisor past its deadline, then resume it."""
    observed = time.monotonic()
    child = None
    while child is None:
        if process.poll() is not None:
            raise AssertionError(f"{environment_note}: supervisor exited before forking")
        if time.monotonic() - observed > 60:
            raise AssertionError(f"{environment_note}: no shadow child appeared")
        for pid, state in children(process.pid).items():
            if not state.startswith("Z"):
                child = pid
        if child is None:
            time.sleep(0.002)
    # I wait until the supervisor has started polling before I let the child finish.
    wait_channel = Path(f"/proc/{process.pid}/wchan")
    stop_by = time.monotonic() + deadline_seconds
    while True:
        if wait_channel.exists():
            sleeping = wait_channel.read_text() == "hrtimer_nanosleep"
        else:
            state = subprocess.check_output(
                ["ps", "-o", "stat=", "-p", str(process.pid)], text=True, timeout=5)
            sleeping = state.strip().startswith("S")
        if sleeping:
            break
        if time.monotonic() >= stop_by:
            raise AssertionError(f"{environment_note}: no supervisor polling sleep observed")
        time.sleep(0.002)
    os.kill(process.pid, signal.SIGSTOP)
    forked = time.monotonic()
    stopped = subprocess.check_output(
        ["ps", "-o", "stat=", "-p", str(process.pid)], text=True, timeout=5)
    if not stopped.strip().startswith("T"):
        raise AssertionError(f"{environment_note}: supervisor did not stop")
    release_and_observe_exit(process, child, release_gate, deadline_seconds, environment_note)
    exited = time.monotonic() - forked
    time.sleep(max(0.0, deadline_seconds + 0.3 - (time.monotonic() - forked)))
    os.kill(process.pid, signal.SIGCONT)
    return exited


class LateShadowCompletion(unittest.TestCase):
    def test_helper_outcomes(self):
        with tempfile.TemporaryDirectory(prefix="nano-late-shadow-") as tmp:
            binary = build(tmp, HELPER_PROBE, "helper")
            # outcome kills reaped status
            expected = {
                "early": "0 0 1 0",          # on time: accepted, never signalled
                "failure": "0 0 1 7",        # on time; caller rejects exit 7
                "late": "1 0 1 0",           # clean exit seen late: TIMED_OUT, no second kill/reap
                "clock-reaped": "2 0 1 0",   # clock fails on the reaping poll: CLOCK_FAILED, no kill
                "hang": "1 1 1 -9",          # deadline: killed and reaped once
                "clock-start": "2 1 1 -9",   # no start clock: killed and reaped
            }
            for mode, result in expected.items():
                with self.subTest(mode=mode):
                    run = subprocess.run([str(binary), mode], capture_output=True,
                                         text=True, timeout=10)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(run.stdout.strip(), result)

    def supervise(self, args, deadline, environment, note, release_gate=None):
        process = subprocess.Popen(args, cwd=ROOT, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True)
        try:
            exited = None
            if release_gate is not None:
                exited = paused_until_late(process, deadline, note, release_gate)
            stdout, stderr = process.communicate(timeout=90)
        except BaseException:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
        return process.returncode, stdout + stderr, exited

    def test_runtime_header_rejects_late_reap(self):
        with tempfile.TemporaryDirectory(prefix="nano-late-shadow-") as tmp:
            binary = build(tmp, RUNTIME_PROBE, "runtime")
            release_gate = Path(tmp) / "release-shadow"
            args = [str(binary), str(release_gate)]
            env = dict(os.environ)
            env.pop("NANO_SHADOW_TIMEOUT_SECONDS", None)
            release_gate.touch()
            code, output, _ = self.supervise(args, 1, env, "runtime")
            self.assertEqual(code, 0, output)
            release_gate.unlink()
            code, output, exited = self.supervise(args, 1, env, "runtime", release_gate)
            self.assertLess(exited, 1.0)
            self.assertNotEqual(code, 0, output)
            self.assertIn(b"I stopped shadow execution after 1 seconds", output)

    def compiler_case(self, compiler, message):
        binary = ROOT / "bin" / compiler
        if not binary.exists():
            self.skipTest(f"{binary} is not built")
        with tempfile.TemporaryDirectory(prefix="nano-late-shadow-") as tmp:
            directory = Path(tmp)
            source = directory / "input.nano"
            release_gate = directory / "release-shadow"
            source.write_text(SHADOW_SOURCE.format(gate=json.dumps(str(release_gate))))
            product = directory / "program"
            env = dict(os.environ, TMPDIR=str(directory), NANO_SHADOW_TIMEOUT_SECONDS="3")
            args = [str(binary), str(source), "-o", str(product)]
            release_gate.touch()
            code, output, _ = self.supervise(args, 3, env, compiler)
            self.assertEqual(code, 0, output)
            self.assertTrue(product.exists())
            product.write_bytes(b"preserve me")
            release_gate.unlink()
            code, output, exited = self.supervise(args, 3, env, compiler, release_gate)
            self.assertLess(exited, 3.0)
            self.assertNotEqual(code, 0, output)
            self.assertIn(message, output)
            self.assertEqual(product.read_bytes(), b"preserve me")

    def test_c_seed_compiler_rejects_late_reap(self):
        self.compiler_case("nanoc_c", b"I stopped shadow execution after 3 seconds.")

    def test_nano_virt_rejects_late_reap(self):
        self.compiler_case("nano_virt", b"I stopped shadow execution after 3 seconds")


if __name__ == "__main__":
    unittest.main()
