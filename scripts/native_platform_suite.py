#!/usr/bin/env python3
"""I run my native platform test suite and record a test_suite receipt.

The suite is the same on every release platform (issue #1685): each case in
tests/native_platform_suite.json is a NanoLang program that must succeed
(exit 0, shadows included) through each of its declared backends:

  c       bin/nanoc compiles it to a native executable, which I then run
  interp  bin/nano interprets it
  vm      bin/nano_virt emits NanoISA bytecode and bin/nano_vm runs it

A case may also name text its stdout must contain, and "serial": true keeps a
case that writes fixed paths out of the parallel pool. "native_checks" name make
targets (C unit tests such as test-posix-compat) that must pass on the listed
platforms; I pass CC through so MSYS2 builds use clang. Every backend run of the
same case must print the same stdout, so the three engines agree with each
other, not only with themselves.

Usage:
  native_platform_suite.py run --platform windows-arm64 --release v5.2.0 \
      --commit SHA --out .test_output/release-platform/windows-arm64
  native_platform_suite.py discover --candidates 'tests/unit/*.nano' ...

The receipt is <out>/<platform>-test-suite.json; the full log sits beside it.
I exit 0 only when every case passed on every declared backend.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import io
import glob
import hashlib
import json
import os
import platform as _platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tests" / "native_platform_suite.json"
SCHEMA = "nanolang/native-test-suite-receipt@1"
MANIFEST_SCHEMA = "nanolang/native-test-suite@1"
BACKENDS = ("c", "interp", "vm")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _exe(path: Path) -> Path:
    """Windows toolchains append .exe to -o paths that lack an extension."""
    if path.exists():
        return path
    with_exe = path.with_name(path.name + ".exe")
    return with_exe if with_exe.exists() else path


def _tool(root: Path, name: str) -> Path:
    return _exe(root / "bin" / name)


def _run(cmd: list[str], log, timeout: int, cwd: Path, env: dict) -> tuple[str, int | None, str, float]:
    """Run cmd; return (status, exit_code, stdout, seconds) and log everything."""
    started = time.monotonic()
    log.write(f"$ {' '.join(cmd)}\n")
    log.flush()
    try:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=timeout)
    except FileNotFoundError as exc:
        log.write(f"[suite] cannot start {cmd[0]}: {exc}\n")
        return "toolchain-missing", None, "", time.monotonic() - started
    except subprocess.TimeoutExpired:
        log.write(f"[suite] timed out after {timeout}s\n")
        return "timeout", None, "", time.monotonic() - started
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    if out:
        log.write(out if out.endswith("\n") else out + "\n")
    if err:
        log.write("[stderr]\n" + (err if err.endswith("\n") else err + "\n"))
    log.write(f"[exit {proc.returncode}]\n")
    log.flush()
    return ("pass" if proc.returncode == 0 else "fail"), proc.returncode, out, time.monotonic() - started


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n")


def run_case(case: dict, backend: str, root: Path, work: Path, log, timeout: int, env: dict) -> dict:
    # Forward slashes everywhere: Windows accepts them and my tools split on '/'.
    source = (root / case["source"]).as_posix()
    ident = case["id"]
    result = {"id": ident, "backend": backend, "source": case["source"]}
    # nanoc writes fixed-name helpers under TMPDIR, so each run gets its own.
    tmp = work / "tmp" / f"{ident}-{backend}"
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(env, TMPDIR=tmp.as_posix(), TMP=str(tmp), TEMP=str(tmp))
    steps: list[tuple[str, list[str]]] = []
    if backend == "c":
        out = work / "c" / ident
        out.parent.mkdir(parents=True, exist_ok=True)
        steps.append(("compile", [str(_tool(root, "nanoc")), source, "-o", out.as_posix()]))
        steps.append(("run", [str(out)]))
    elif backend == "interp":
        steps.append(("run", [str(_tool(root, "nano")), source]))
    elif backend == "vm":
        out = work / "vm" / f"{ident}.nvm"
        out.parent.mkdir(parents=True, exist_ok=True)
        steps.append(("compile", [str(_tool(root, "nano_virt")), source, "--emit-nvm", "-o", out.as_posix()]))
        steps.append(("run", [str(_tool(root, "nano_vm")), out.as_posix()]))
    else:
        raise ValueError(f"unknown backend {backend}")
    total = 0.0
    stdout = ""
    for name, cmd in steps:
        if name == "run" and backend == "c":
            cmd = [str(_exe(Path(cmd[0])))]
        log.write(f"--- {ident} [{backend}] {name}\n")
        status, code, out, secs = _run(cmd, log, timeout, root, env)
        total += secs
        if status != "pass":
            result.update(status="fail", step=name, reason=status, exit_code=code, seconds=round(total, 2))
            return result
        stdout = out
    stdout = _normalize(stdout)
    for needle in case.get("expect_stdout_contains", []):
        if needle not in stdout:
            result.update(status="fail", step="expect", reason=f"stdout lacks {needle!r}", exit_code=0,
                          seconds=round(total, 2))
            return result
    result.update(status="pass", exit_code=0, seconds=round(total, 2),
                  stdout_sha256=hashlib.sha256(stdout.encode("utf-8")).hexdigest())
    return result


def run_native_check(check: dict, root: Path, work: Path, log, timeout: int, env: dict) -> dict:
    result = {"id": check["id"], "backend": "native", "make_target": check["make_target"]}
    tmp = work / "tmp" / f"{check['id']}-native"
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(env, TMPDIR=tmp.as_posix(), TMP=str(tmp), TEMP=str(tmp))
    cmd = ["make", "--no-print-directory", check["make_target"]]
    for name in ("CC", "AR"):
        if env.get(name):
            cmd.append(f"{name}={env[name]}")
    log.write(f"--- {check['id']} [native] make\n")
    status, code, _out, secs = _run(cmd, log, timeout, root, env)
    if status != "pass":
        result.update(status="fail", step="make", reason=status, exit_code=code, seconds=round(secs, 2))
    else:
        result.update(status="pass", exit_code=0, seconds=round(secs, 2))
    return result


def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != MANIFEST_SCHEMA:
        raise SystemExit(f"{path}: schema must be {MANIFEST_SCHEMA}")
    seen = set()
    for case in data.get("cases", []):
        if case["id"] in seen:
            raise SystemExit(f"{path}: duplicate case id {case['id']}")
        seen.add(case["id"])
        for backend in case.get("backends", BACKENDS):
            if backend not in BACKENDS:
                raise SystemExit(f"{path}: case {case['id']} names unknown backend {backend}")
    return data


def suite_env(root: Path) -> dict:
    env = dict(os.environ)
    env.setdefault("NANO_MODULE_PATH", str(root / "modules"))
    return env


def cmd_run(args) -> int:
    root = Path(args.root).resolve()
    manifest = load_manifest(Path(args.manifest))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = out / "suite-work"
    work.mkdir(parents=True, exist_ok=True)
    log_path = out / f"{args.platform}-test-suite.log"
    env = suite_env(root)
    runs = [(case, backend) for case in manifest["cases"] if not case.get("serial")
            for backend in case.get("backends", BACKENDS)]
    serial_runs = [(case, backend) for case in manifest["cases"] if case.get("serial")
                   for backend in case.get("backends", BACKENDS)]
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    jobs = max(1, args.jobs or available)

    def one(item):
        case, backend = item
        buffer = io.StringIO()
        res = run_case(case, backend, root, work, buffer, args.timeout, env)
        mark = "ok  " if res["status"] == "pass" else "FAIL"
        print(f"{mark} {case['id']} [{backend}] {res.get('seconds', 0)}s"
              + ("" if res["status"] == "pass" else f" ({res['step']}: {res['reason']})"), flush=True)
        return res, buffer.getvalue()

    checks = [c for c in manifest.get("native_checks", [])
              if not c.get("platforms") or args.platform in c["platforms"]]
    started = time.monotonic()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        log.write(f"[suite] {args.platform} {args.release} {args.commit} on {_platform.platform()} "
                  f"({_platform.machine()}), {len(runs)} runs, {jobs} jobs\n")
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            outcomes = list(pool.map(one, runs))
        # Serial cases share fixed paths (for example /tmp counters).
        outcomes.extend(one(item) for item in serial_runs)
        results = []
        for res, text in outcomes:  # manifest order, whatever the finishing order
            log.write(text)
            results.append(res)
        for check in checks:  # serial: make targets share obj/
            res = run_native_check(check, root, work, log, args.timeout, env)
            results.append(res)
            print(("ok   " if res["status"] == "pass" else "FAIL ") + f"{check['id']} [native]", flush=True)
            log.flush()
    elapsed = round(time.monotonic() - started, 1)
    # Backends of one case must agree on stdout.
    disagreements = []
    by_case: dict[str, dict[str, str]] = {}
    for res in results:
        if res["status"] == "pass" and "stdout_sha256" in res:
            by_case.setdefault(res["id"], {})[res["backend"]] = res["stdout_sha256"]
    for ident, digests in by_case.items():
        if len(set(digests.values())) > 1:
            disagreements.append({"id": ident, "stdout_sha256": digests})
    passed = sum(1 for r in results if r["status"] == "pass")
    failed = len(results) - passed
    status = "pass" if failed == 0 and not disagreements and results else "fail"
    receipt = {
        "schema": SCHEMA,
        "kind": "test_suite",
        "suite": "native-platform-suite",
        "manifest": str(Path(args.manifest).resolve().relative_to(root)).replace(os.sep, "/")
        if Path(args.manifest).resolve().is_relative_to(root) else str(args.manifest),
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "platform": args.platform,
        "release": args.release,
        "commit": args.commit,
        "run_url": args.run_url,
        "host": _platform.platform(),
        "machine": _platform.machine(),
        "status": status,
        "totals": {"cases": len(manifest["cases"]), "runs": len(results), "passed": passed,
                   "failed": failed, "backend_disagreements": len(disagreements)},
        "jobs": jobs,
        "seconds": elapsed,
        "disagreements": disagreements,
        "results": results,
        "log": log_path.name,
        "recorded_at": _now(),
    }
    receipt_path = out / f"{args.platform}-test-suite.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"platform": args.platform, "status": status, **receipt["totals"]}))
    return 0 if status == "pass" else 1


def cmd_discover(args) -> int:
    """Developer aid: report which candidates pass on this host, per backend."""
    root = Path(args.root).resolve()
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = suite_env(root)
    cases = []
    with open(work / "discover.log", "w", encoding="utf-8", errors="replace") as log:
        for pattern in args.candidates:
            for source in sorted(glob.glob(str(root / pattern))):
                rel = Path(source).resolve().relative_to(root).as_posix()
                ident = Path(rel).stem
                case = {"id": ident, "source": rel}
                ok = []
                digests = set()
                for backend in BACKENDS:
                    res = run_case(case, backend, root, work, log, args.timeout, env)
                    if res["status"] == "pass":
                        ok.append(backend)
                        digests.add(res["stdout_sha256"])
                if ok and len(digests) == 1:
                    cases.append({"id": ident, "source": rel, "backends": ok})
                print(f"{ident}: {ok}", flush=True)
    print(json.dumps(cases, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--platform", required=True)
    run.add_argument("--release", required=True)
    run.add_argument("--commit", default="unknown")
    run.add_argument("--run-url", default="")
    run.add_argument("--out", required=True)
    run.add_argument("--manifest", default=str(MANIFEST))
    run.add_argument("--root", default=str(ROOT))
    run.add_argument("--timeout", type=int, default=300)
    run.add_argument("--jobs", type=int, default=0, help="parallel runs (default: CPU count)")
    run.set_defaults(func=cmd_run)
    disc = sub.add_parser("discover")
    disc.add_argument("--candidates", nargs="+", required=True)
    disc.add_argument("--work", default=".test_output/native-suite-discover")
    disc.add_argument("--root", default=str(ROOT))
    disc.add_argument("--timeout", type=int, default=300)
    disc.set_defaults(func=cmd_discover)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
