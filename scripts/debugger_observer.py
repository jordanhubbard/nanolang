#!/usr/bin/env python3
"""My maintained supervisor for optional debugger observations (#1293).

I keep the executed #1266 controllers as frozen provenance in their retained
artifact. This module is the reusable runner I use instead of copying them. It
closes the failure-path and environment findings from Claude review
3ead3b9f-5fbc-450f-83d3-6766312fbf36:

* D1: I tolerate partial or malformed JSON lines in observer output. Parsing
  happens only after I have already stopped the owned process group, and a bad
  line never prevents a kill.
* D2: I stop the owned process group whether or not its launcher is still
  alive, I kill every recorded inferior identity, I handle SIGTERM/SIGHUP/SIGINT
  by running the same cleanup, and I verify that every known identity is
  terminal before I report success or interruption.
* D3/D4: I reject environment inputs that the compiler, loader, make or C
  toolchain would silently read, I record the remaining relevant inputs with a
  full-environment digest, and I bind calibration and observation launches to
  the same environment and provider hashes. Every child gets stdin=/dev/null.

I make no hermetic-host or complete toolchain-provider claim. Operator
LD_LIBRARY_PATH is recorded, not removed. This is Linux-only: identities come
from /proc/<pid>/stat.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = "nanolang.debugger-observer.v1"

# Prefixes and names I refuse unless a caller explicitly allows them. The
# NANO*/NL_* families cover NANO_ROOT, NANOLANG_ROOT, NANO_BUILD_CACHE,
# NANO_MODULE_PATH, NANO_AS_CAPTURE_* and every trace switch the compiler reads.
REFUSED_PREFIXES = ("NANO", "NL_")
REFUSED_NAMES = frozenset({
    "LD_AUDIT", "LD_PRELOAD", "LD_DEBUG", "LD_PROFILE",
    "MAKEFLAGS", "MAKEFILES", "MFLAGS", "GNUMAKEFLAGS", "MAKELEVEL",
    "CC", "CFLAGS", "CPPFLAGS", "LDFLAGS",
    "GCC_EXEC_PREFIX", "COMPILER_PATH", "LIBRARY_PATH", "CPATH",
    "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH",
    "PKG_CONFIG", "PKG_CONFIG_PATH", "GCONV_PATH", "GDBHISTFILE",
})
# Inputs I keep but record verbatim (and resolve when they name a directory).
RECORDED_NAMES = ("PATH", "LD_LIBRARY_PATH", "TMPDIR", "HOME", "LANG", "LC_ALL")
CLAIMS = {"hermetic_host": False, "complete_toolchain_provider_closure": False}
HANDLED_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


class EnvironmentRefused(RuntimeError):
    """An input environment carries names I do not admit."""


class BindingMismatch(RuntimeError):
    """An observation launch does not match its calibration launch."""


class CleanupIncomplete(RuntimeError):
    """A known inferior identity was still live after cleanup."""


class Interrupted(BaseException):
    """My supervisor received a termination signal."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


# ---------------------------------------------------------------- observer IO

def parse_records(data: bytes | str) -> tuple[list[dict], int]:
    """Return (records, rejected_line_count); never raises on bad input."""
    if isinstance(data, bytes):
        data = data.decode("utf-8", errors="replace")
    records: list[dict] = []
    rejected = 0
    for line in data.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            rejected += 1
            continue
        if isinstance(value, dict):
            records.append(value)
        else:
            rejected += 1
    return records, rejected


def record_pids(records: list[dict]) -> set[int]:
    pids: set[int] = set()
    for record in records:
        for key in ("pid", "inferior_pid", "child_pid", "parent_pid"):
            value = record.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 1:
                pids.add(value)
    return pids


# ---------------------------------------------------------- process identities

def _stat_fields(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    # comm may contain spaces or parentheses; fields resume after the last ')'.
    tail = raw[raw.rfind(")") + 2:].split()
    return tail


def identity(pid: int) -> tuple[int, int] | None:
    """(pid, start time in clock ticks), which survives PID reuse checks."""
    fields = _stat_fields(pid)
    if fields is None or len(fields) < 20:
        return None
    return (pid, int(fields[19]))


def _state_ppid_pgid(pid: int) -> tuple[str, int, int] | None:
    fields = _stat_fields(pid)
    if fields is None or len(fields) < 3:
        return None
    return fields[0], int(fields[1]), int(fields[2])


def is_terminal(ident: tuple[int, int]) -> bool:
    pid, start = ident
    current = identity(pid)
    if current is None or current[1] != start:
        return True
    info = _state_ppid_pgid(pid)
    return info is None or info[0] in ("Z", "X", "x")


def _all_pids() -> list[int]:
    return [int(name) for name in os.listdir("/proc") if name.isdigit()]


def scan_owned(roots: set[int], pgid: int) -> set[int]:
    """Live descendants of any root plus every member of my process group."""
    table: dict[int, tuple[str, int, int]] = {}
    for pid in _all_pids():
        info = _state_ppid_pgid(pid)
        if info is not None:
            table[pid] = info
    owned = {pid for pid, (_, _, group) in table.items() if group == pgid}
    frontier = set(roots)
    while frontier:
        nxt = {pid for pid, (_, ppid, _) in table.items()
               if ppid in frontier and pid not in owned}
        owned |= nxt
        frontier = nxt
    return owned


def protected_pids() -> set[int]:
    """pid 1, me and my ancestors: never roots, never kill targets."""
    protected = {0, 1}
    pid = os.getpid()
    while pid > 1 and pid not in protected:
        protected.add(pid)
        info = _state_ppid_pgid(pid)
        if info is None:
            break
        pid = info[1]
    return protected


def _kill_identity(ident: tuple[int, int]) -> None:
    if ident[0] in protected_pids() or is_terminal(ident):
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(ident[0], signal.SIGKILL)


def _killpg(pgid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)


# ------------------------------------------------------ environment / binding

def admit_environment(env: dict[str, str], allow: tuple[str, ...] = ()) -> dict:
    """Refuse unscreened inputs; record and digest the rest."""
    refused = sorted(
        name for name in env
        if name not in allow
        and (name in REFUSED_NAMES or name.startswith(REFUSED_PREFIXES))
    )
    if refused:
        raise EnvironmentRefused("refused environment inputs: " + ", ".join(refused))
    recorded: dict[str, object] = {}
    for name in RECORDED_NAMES + tuple(sorted(allow)):
        if name in env:
            entry: dict[str, object] = {"value": env[name]}
            if name == "TMPDIR":
                entry["realpath"] = os.path.realpath(env[name])
            recorded[name] = entry
    canonical = "\0".join(f"{k}={env[k]}" for k in sorted(env)).encode()
    return {
        "allowed": sorted(allow),
        "recorded": recorded,
        "names": sorted(env),
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cc_query(cc: str, flag: str, env: dict[str, str]) -> str | None:
    try:
        done = subprocess.run([cc, flag], env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = done.stdout.strip()
    if done.returncode != 0 or not value or not os.path.isabs(value):
        return None
    return value


def provider_identities(env: dict[str, str], tools: tuple[str, ...]) -> list[dict]:
    """Hash the resolved tools and, for a C driver, its cc1/as/ld/libc."""
    providers: list[dict] = []
    search = env.get("PATH", "")

    def add(name: str, path: str | None) -> None:
        if path is None or not os.path.exists(path):
            providers.append({"name": name, "path": path, "sha256": None})
            return
        real = os.path.realpath(path)
        providers.append({"name": name, "path": path, "realpath": real,
                          "sha256": _sha256(real)})

    for tool in tools:
        resolved = shutil.which(tool, path=search)
        add(tool, resolved)
        if resolved and tool in ("cc", "gcc", "clang"):
            add(f"{tool}:cc1", _cc_query(resolved, "-print-prog-name=cc1", env))
            add(f"{tool}:as", _cc_query(resolved, "-print-prog-name=as", env)
                or shutil.which("as", path=search))
            add(f"{tool}:ld", _cc_query(resolved, "-print-prog-name=ld", env)
                or shutil.which("ld", path=search))
            add(f"{tool}:libc", _cc_query(resolved, "-print-file-name=libc.so.6", env))
    return providers


def bind_launch(env: dict[str, str], tools: tuple[str, ...],
                allow: tuple[str, ...] = ()) -> dict:
    return {
        "schema": SCHEMA,
        "environment": admit_environment(env, allow),
        "providers": provider_identities(env, tools),
        "claims": dict(CLAIMS),
    }


def require_same_binding(calibration: dict, observation: dict) -> None:
    """Refuse an observation whose launch inputs differ from calibration."""
    diffs = []
    if calibration["environment"]["sha256"] != observation["environment"]["sha256"]:
        diffs.append("environment")
    def table(binding: dict) -> dict:
        return {p["name"]: p.get("sha256") for p in binding["providers"]}
    before, after = table(calibration), table(observation)
    for name in sorted(set(before) | set(after)):
        if before.get(name) != after.get(name):
            diffs.append(f"provider {name}")
        elif before.get(name) is None:
            diffs.append(f"provider {name} unresolved")
    if diffs:
        raise BindingMismatch("launch binding differs: " + ", ".join(diffs))


# ------------------------------------------------------------------ supervisor

class Supervisor:
    """Run one launcher in its own process group and always clean it up."""

    def __init__(self, argv: list[str], *, env: dict[str, str], log_path: Path,
                 cwd: str | None = None, timeout: float = 600.0,
                 cleanup_deadline: float = 10.0) -> None:
        self.argv = argv
        self.env = env
        self.log_path = Path(log_path)
        self.cwd = cwd
        self.timeout = timeout
        self.cleanup_deadline = cleanup_deadline
        self.process: subprocess.Popen | None = None
        self.pgid: int | None = None
        self.known: dict[int, tuple[int, int]] = {}
        self.rejected_lines = 0
        self.interrupted: int | None = None
        self._previous: dict[int, object] = {}
        self._in_cleanup = False
        self._protected = protected_pids()

    # Signals ------------------------------------------------------------
    def _on_signal(self, signum, _frame) -> None:
        if self.interrupted is None:
            self.interrupted = signum
        if not self._in_cleanup:
            raise Interrupted(signum)

    def _install(self) -> None:
        for sig in HANDLED_SIGNALS:
            self._previous[sig] = signal.signal(sig, self._on_signal)

    def _restore(self) -> None:
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        self._previous.clear()

    # Identities ---------------------------------------------------------
    def _remember(self, pids: set[int]) -> None:
        for pid in pids - self._protected:
            if pid in self.known:
                continue
            ident = identity(pid)
            if ident is not None:
                self.known[pid] = ident

    def _read_log(self) -> list[dict]:
        try:
            data = self.log_path.read_bytes()
        except FileNotFoundError:
            return []
        records, rejected = parse_records(data)
        self.rejected_lines = rejected
        return records

    def refresh(self) -> None:
        if self.pgid is None:
            return
        logged = record_pids(self._read_log())
        self._remember(logged)
        roots = (set(self.known) | {self.pgid}) - self._protected
        self._remember(scan_owned(roots, self.pgid))

    # Lifecycle ----------------------------------------------------------
    def __enter__(self) -> "Supervisor":
        self._install()
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "wb") as log:
                self.process = subprocess.Popen(
                    self.argv, env=self.env, cwd=self.cwd, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.pgid = self.process.pid
            self._remember({self.process.pid})
        except BaseException:
            self._restore()
            raise
        return self

    def wait(self) -> int | None:
        """Return the launcher exit status, or None after a timeout."""
        assert self.process is not None
        deadline = time.monotonic() + self.timeout
        while True:
            self.refresh()
            try:
                return self.process.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    return None

    def cleanup(self) -> dict:
        """Stop everything I own and prove each known identity terminal."""
        self._in_cleanup = True
        try:
            assert self.pgid is not None and self.process is not None
            # Kill first: no parse can fail before this point.
            _killpg(self.pgid)
            deadline = time.monotonic() + self.cleanup_deadline
            while True:
                with contextlib.suppress(Exception):
                    self.refresh()
                for ident in list(self.known.values()):
                    _kill_identity(ident)
                _killpg(self.pgid)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.process.wait(timeout=0.05)
                live = [list(i) for i in self.known.values() if not is_terminal(i)]
                if not live or time.monotonic() >= deadline:
                    break
            report = {
                "known_identities": sorted(list(i) for i in self.known.values()),
                "live_after_cleanup": live,
                "rejected_log_lines": self.rejected_lines,
            }
            if live:
                raise CleanupIncomplete(f"identities still live: {live}")
            return report
        finally:
            self._in_cleanup = False

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._in_cleanup = True
        try:
            if self.pgid is not None:
                self.cleanup_report = self.cleanup()
        finally:
            self._restore()
        return False


def supervise(argv: list[str], *, env: dict[str, str], log_path: Path,
              timeout: float, cwd: str | None = None) -> dict:
    """Run argv under a Supervisor and return a terminal result record."""
    result: dict[str, object] = {"schema": SCHEMA, "argv": argv}
    supervisor = Supervisor(argv, env=env, log_path=log_path, cwd=cwd, timeout=timeout)
    try:
        with supervisor:
            status = supervisor.wait()
            result["status"] = "timeout" if status is None else "exited"
            result["returncode"] = status
    except Interrupted as stop:
        result["status"] = "interrupted"
        result["signal"] = stop.signum
    if supervisor.interrupted is not None:
        result["status"] = "interrupted"
        result["signal"] = supervisor.interrupted
    result["cleanup"] = getattr(supervisor, "cleanup_report", None)
    records, rejected = parse_records(log_path.read_bytes() if log_path.exists() else b"")
    result["records"] = records
    result["rejected_log_lines"] = rejected
    return result


# ------------------------------------------------------------------------- CLI

def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    bind = sub.add_parser("bind", help="record an admitted launch binding")
    bind.add_argument("--tool", action="append", default=[])
    bind.add_argument("--allow", action="append", default=[])
    bind.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("run", help="supervise one launcher")
    run.add_argument("--tool", action="append", default=[])
    run.add_argument("--allow", action="append", default=[])
    run.add_argument("--bind-to", type=Path,
                     help="calibration binding the launch must match")
    run.add_argument("--log", type=Path, required=True)
    run.add_argument("--result", type=Path, required=True)
    run.add_argument("--timeout", type=float, default=600.0)
    run.add_argument("launcher", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    env = dict(os.environ)
    try:
        binding = bind_launch(env, tuple(args.tool), tuple(args.allow))
    except EnvironmentRefused as error:
        print(f"debugger_observer: {error}", file=sys.stderr)
        return 2
    if args.command == "bind":
        args.output.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n")
        return 0

    launcher = args.launcher[1:] if args.launcher[:1] == ["--"] else args.launcher
    if not launcher:
        parser.error("run needs a launcher command after --")
    if args.bind_to is not None:
        try:
            require_same_binding(json.loads(args.bind_to.read_text()), binding)
        except BindingMismatch as error:
            print(f"debugger_observer: {error}", file=sys.stderr)
            return 2
    try:
        result = supervise(launcher, env=env, log_path=args.log, timeout=args.timeout)
        code = 0
    except CleanupIncomplete as error:
        result = {"schema": SCHEMA, "argv": launcher, "status": "cleanup-incomplete",
                  "error": str(error)}
        code = 3
    result["binding"] = binding
    args.result.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if code:
        return code
    if result["status"] == "interrupted":
        return 128 + int(result["signal"])
    if result["status"] == "timeout":
        return 124
    return int(result["returncode"]) if result["returncode"] is not None else 1


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
