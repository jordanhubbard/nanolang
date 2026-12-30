#!/usr/bin/env python3
"""Release platform gate: I refuse to promote a release that one required platform has not passed.

`vteam.project.json` declares the platforms a release must ship on
(`required_platforms`) and the CI job that proves each one (`release_targets`).
This helper turns that declaration into one enforceable rule: a release is
promotable only when every required platform has a passing leg at the same
commit. A missing, failed, cancelled or still-running platform blocks
promotion; I never promote a partial platform set.

Subcommands:

  validate   Check the declaration itself: every required platform has exactly
             one release target, every referenced workflow exists, the release
             workflow actually runs each required platform's runner, and
             partial-platform promotion is disabled.
  leg        Run one platform leg (build, smoke, native test suite, package,
             SHA256SUMS) and write its receipt.
  aggregate  Join leg receipts from a matrix run into one release receipt.
  verify     Require a passing aggregate receipt for this release, commit and run.
  ci-status  Decide promotion from the hub's live CI status
             (`GET /v1/projects/<id>/ci/status`), read from a file, stdin or URL.

Exit codes: 0 = promotable / valid, 1 = rejected / invalid, 2 = usage error.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform as _platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "vteam.project.json"
SCHEMA_LEG = "nanolang/release-platform-leg@1"
SCHEMA_RELEASE = "nanolang/release-platform-receipt@1"
SCHEMA_DECISION = "nanolang/release-promotion-decision@1"
SCHEMA_SUITE = "nanolang/native-test-suite-receipt@1"
HELLO = "examples/language/nl_hello.nano"
HELLO_EXPECTED = "Hello from NanoLang!"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_declaration(path: Path = DECLARATION) -> dict:
    return json.loads(Path(path).read_text())


def required_platforms(decl: dict) -> list[dict]:
    return [p for p in decl.get("required_platforms", []) if p.get("required", True)]


def targets_by_platform(decl: dict) -> dict[str, dict]:
    return {t["platform"]: t for t in decl.get("release_targets", [])}


# --------------------------------------------------------------------------- validate

def validate(decl: dict, root: Path = ROOT) -> list[str]:
    """Return every problem with the declaration; an empty list means it is valid."""
    problems: list[str] = []
    plats = required_platforms(decl)
    ids = [p.get("id") for p in plats]
    if not plats:
        problems.append("no required_platforms declared")
    if len(set(ids)) != len(ids):
        problems.append(f"duplicate required platform ids: {ids}")
    for p in plats:
        for key in ("id", "os", "arch", "runner"):
            if not p.get(key):
                problems.append(f"required platform {p.get('id')!r} lacks {key!r}")
        if p.get("id") and p.get("os") and p.get("arch") and p["id"] != f"{p['os']}-{p['arch']}":
            problems.append(f"platform id {p['id']!r} does not match {p['os']}-{p['arch']}")

    targets = decl.get("release_targets", [])
    counts: dict[str, int] = {}
    for t in targets:
        counts[t.get("platform")] = counts.get(t.get("platform"), 0) + 1
    for pid in ids:
        if counts.get(pid, 0) != 1:
            problems.append(f"required platform {pid!r} has {counts.get(pid, 0)} release targets, expected 1")
    for pid in counts:
        if pid not in ids:
            problems.append(f"release target for undeclared platform {pid!r}")

    runners = {p["id"]: p.get("runner") for p in plats if p.get("id")}
    for t in targets:
        wf = t.get("evidence_workflow")
        if not wf or not (root / wf).is_file():
            problems.append(f"release target {t.get('platform')!r} names missing workflow {wf!r}")
            continue
        if not t.get("evidence_job"):
            problems.append(f"release target {t.get('platform')!r} has no evidence_job")
        text = (root / wf).read_text()
        runner = runners.get(t.get("platform"))
        if runner and f"runner: {runner}" not in text:
            problems.append(f"workflow {wf} does not run platform {t.get('platform')!r} on {runner!r}")
        if f"platform: {t.get('platform')}" not in text:
            problems.append(f"workflow {wf} has no matrix leg for {t.get('platform')!r}")
        suite = t.get("test_suite")
        if suite is not None and not (root / suite.get("manifest", "")).is_file():
            problems.append(f"release target {t.get('platform')!r} names missing test suite "
                            f"manifest {suite.get('manifest')!r}")
        if suite is not None and t.get("release_artifacts", {}).get("checksums") != "SHA256SUMS":
            problems.append(f"release target {t.get('platform')!r} must publish SHA256SUMS")

    for wf in decl.get("ci_workflows", []):
        if not (root / wf.get("path", "")).is_file():
            problems.append(f"ci workflow {wf.get('path')!r} does not exist")
    roles = {wf.get("role") for wf in decl.get("ci_workflows", [])}
    for role in ("release", "pre_release"):
        if role not in roles:
            problems.append(f"no ci workflow declared with role {role!r}")

    policy = decl.get("release_policy", {})
    if policy.get("allow_partial_platform_promotion") is not False:
        problems.append("release_policy.allow_partial_platform_promotion must be false")
    if not policy.get("gate_job"):
        problems.append("release_policy.gate_job is required")
    if policy.get("promotion") != "all_required_platforms":
        problems.append("release_policy.promotion must be 'all_required_platforms'")

    worker_keys = {(w.get("os"), w.get("arch")) for w in decl.get("required_workers", [])}
    for p in plats:
        if (p.get("os"), p.get("arch")) not in worker_keys:
            problems.append(f"required platform {p.get('id')!r} has no required_workers entry")
    return problems


# --------------------------------------------------------------------------- leg

def _run(cmd: list[str], log, timeout: int, cwd: Path) -> tuple[str, int | None, float]:
    """Run a command, append output to log. Return (status, exit_code, seconds)."""
    started = time.monotonic()
    log.write(f"$ {' '.join(cmd)}\n")
    log.flush()
    try:
        proc = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    except FileNotFoundError as exc:
        log.write(f"[gate] cannot start {cmd[0]}: {exc}\n")
        return "toolchain-missing", None, time.monotonic() - started
    except subprocess.TimeoutExpired:
        log.write(f"[gate] timed out after {timeout}s\n")
        return "timeout", None, time.monotonic() - started
    status = "pass" if proc.returncode == 0 else ("toolchain-missing" if proc.returncode == 127 else "fail")
    return status, proc.returncode, time.monotonic() - started


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bundle(bin_dir: Path, out: Path, release: str, platform_id: str, fmt: str) -> Path:
    """Pack the built bin/ directory as a qualification bundle (not an installer)."""
    name = f"nanolang-{release}-{platform_id}-stage1"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in bin_dir.iterdir() if p.is_file() or p.is_symlink())
    if fmt == "zip":
        dest = out / f"{name}.zip"
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p.resolve(), f"{name}/bin/{p.name}")
    else:
        dest = out / f"{name}.tar.gz"
        with tarfile.open(dest, "w:gz") as t:
            for p in files:
                t.add(p, f"{name}/bin/{p.name}", recursive=False)
    return dest


def _run_suite(args, root: Path, out: Path, log) -> dict:
    """Run the native test suite and return the leg's test_suite record."""
    cmd = [sys.executable, str(root / "scripts" / "native_platform_suite.py"), "run",
           "--platform", args.platform, "--release", args.release, "--commit", args.commit,
           "--run-url", args.run_url, "--out", str(out), "--root", str(root)]
    if args.suite_manifest:
        cmd += ["--manifest", args.suite_manifest]
    st, code, secs = _run(cmd, log, args.timeout, root)
    receipt_path = out / f"{args.platform}-test-suite.json"
    record = {"name": "native-platform-suite", "status": "fail", "exit_code": code,
              "seconds": round(secs, 1), "receipt": receipt_path.name}
    try:
        suite = json.loads(receipt_path.read_text())
    except (OSError, ValueError):
        record["reason"] = f"no receipt ({st})"
        return record
    record["sha256"] = _sha256(receipt_path)
    record["totals"] = suite.get("totals", {})
    # I trust the receipt only when it is for this exact leg.
    if (suite.get("schema") != SCHEMA_SUITE or suite.get("platform") != args.platform
            or suite.get("commit") != args.commit or suite.get("release") != args.release
            or suite.get("run_url") != args.run_url):
        record["reason"] = "receipt does not match this leg"
        return record
    record["status"] = "pass" if st == "pass" and suite.get("status") == "pass" else "fail"
    return record


def _windows_package_smoke(archive: Path, release: str, source: Path, log) -> bool:
    """I check the shipped images and run the extracted toolchain on the native leg."""
    from package_platform_release import REQUIRED_BINS, read_pe_machine
    with tempfile.TemporaryDirectory(prefix="nano-release-") as scratch:
        with zipfile.ZipFile(archive) as bundle_file:
            bundle_file.extractall(scratch)
        install = Path(scratch) / archive.stem
        binaries = [install / "bin" / f"{name}.exe" for name in REQUIRED_BINS]
        binaries.append(install / "bin" / "nano_ffi_runtime.dll")
        for binary in binaries:
            if read_pe_machine(binary) != 0xAA64:
                log.write(f"I require a Windows ARM64 PE image for {binary.name}.\n")
                return False
        hello = install / "hello.nano"
        shutil.copyfile(source, hello)
        nanoc, nano, virt, vm = (str(install / "bin" / f"{tool}.exe")
                                 for tool in ("nanoc", "nano", "nano_virt", "nano_vm"))
        commands = [
            ([nanoc, "--version"], f"nanoc {release.removeprefix('v')}"),
            ([nanoc, hello.name, "-o", "hello.exe"], None),
            ([str(install / "hello.exe")], HELLO_EXPECTED),
            ([nano, hello.name], HELLO_EXPECTED),
            ([virt, hello.name, "--emit-nvm", "-o", "hello.nvm"], None),
            ([vm, "hello.nvm"], HELLO_EXPECTED),
        ]
        for command, expected in commands:
            log.write(f"$ {' '.join(command)}\n")
            result = subprocess.run(command, cwd=install, capture_output=True, text=True, timeout=120)
            log.write(result.stdout + result.stderr)
            if result.returncode or (expected is not None and expected not in result.stdout.splitlines()):
                return False
    return True


def _package(args, root: Path, out: Path, log) -> tuple[str, list[dict]]:
    dist = out / "dist"
    cmd = [sys.executable, str(root / "scripts" / "package_platform_release.py"),
           "--platform", args.platform, "--release", args.release,
           "--format", args.bundle_format, "--out", str(dist), "--root", str(root)]
    st, _code, _secs = _run(cmd, log, args.timeout, root)
    if st != "pass":
        return st, []
    artifacts = []
    sums = dist / "SHA256SUMS"
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        target = dist / name.lstrip("*")
        if _sha256(target) != digest:
            log.write(f"[gate] {name}: SHA256SUMS does not match the archive\n")
            return "fail", []
        artifacts.append({"name": target.name, "path": f"dist/{target.name}", "sha256": digest,
                          "bytes": target.stat().st_size, "kind": "release-package"})
    artifacts.append({"name": sums.name, "path": "dist/SHA256SUMS", "sha256": _sha256(sums),
                      "bytes": sums.stat().st_size, "kind": "checksums"})
    if args.platform == "windows-arm64":
        try:
            if not _windows_package_smoke(dist / artifacts[0]["name"], args.release, root / HELLO, log):
                return "package-smoke-failed", []
        except (OSError, ValueError, subprocess.TimeoutExpired, zipfile.BadZipFile) as exc:
            log.write(f"I could not run the Windows archive smoke check. {exc}\n")
            return "package-smoke-failed", []
    return "pass", artifacts


def run_leg(args) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / f"{args.platform}.log"
    steps: list[dict] = []
    status = "pass"
    reason = ""
    test_suite = None
    artifacts = []
    with open(log_path, "w") as log:
        if args.platform == "windows-arm64" and (
                _platform.system() != "Windows" or _platform.machine().lower() not in ("arm64", "aarch64")):
            status, reason = "fail", "I require a native Windows ARM64 host and Python."
        elif args.setup_outcome != "success":
            status, reason = "fail", f"setup:{args.setup_outcome}"
            steps.append({"name": "setup", "status": "fail", "detail": args.setup_outcome})
        else:
            plan = [
                ("build", args.build_cmd.split()),
                ("smoke-compile", [str(root / "bin" / "nanoc"), HELLO, "-o", (out / "hello").as_posix()]),
            ]
            for name, cmd in plan:
                st, code, secs = _run(cmd, log, args.timeout, root)
                steps.append({"name": name, "status": st, "exit_code": code, "seconds": round(secs, 1)})
                if st != "pass":
                    status, reason = "fail", f"{name}:{st}"
                    break
            if status == "pass":
                hello = out / ("hello.exe" if os.name == "nt" and not (out / "hello").exists() else "hello")
                try:
                    proc = subprocess.run([str(hello)], capture_output=True, text=True, timeout=60)
                    ok = proc.returncode == 0 and HELLO_EXPECTED in proc.stdout
                    log.write(proc.stdout + proc.stderr)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    ok = False
                    log.write(f"[gate] smoke run failed: {exc}\n")
                steps.append({"name": "smoke-run", "status": "pass" if ok else "fail"})
                if not ok:
                    status, reason = "fail", "smoke-run:fail"
            if status == "pass" and args.suite:
                test_suite = _run_suite(args, root, out, log)
                steps.append({"name": "test-suite", "status": test_suite["status"],
                              "seconds": test_suite["seconds"]})
                if test_suite["status"] != "pass":
                    status, reason = "fail", "test-suite:fail"
            if status == "pass" and args.package:
                st, packaged = _package(args, root, out, log)
                steps.append({"name": "package", "status": st})
                if st != "pass":
                    status, reason = "fail", f"package:{st}"
                artifacts.extend(packaged)
    if status == "pass":
        dest = bundle(root / "bin", out, args.release, args.platform, args.bundle_format)
        artifacts.append({"name": dest.name, "sha256": _sha256(dest), "bytes": dest.stat().st_size,
                          "kind": "qualification-bundle"})
    receipt = {
        "schema": SCHEMA_LEG, "release": args.release, "platform": args.platform,
        "commit": args.commit, "run_url": args.run_url, "status": status, "reason": reason,
        "steps": steps, "test_suite": test_suite, "artifacts": artifacts,
        "host": _platform.platform(), "machine": _platform.machine(),
        "recorded_at": _now(), "log": log_path.name,
    }
    (out / f"{args.platform}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"platform": args.platform, "status": status, "reason": reason}))
    return 0 if status == "pass" else 1


# --------------------------------------------------------------------------- aggregate

def aggregate_legs(legs: list[dict], decl: dict, release: str, commit: str) -> dict:
    by_platform: dict[str, dict] = {}
    problems: list[str] = []
    for leg in legs:
        if leg.get("schema") != SCHEMA_LEG:
            problems.append(f"ignored receipt with schema {leg.get('schema')!r}")
            continue
        if leg.get("commit") != commit or leg.get("release") != release:
            problems.append(f"I reject a receipt for a different commit or release on {leg.get('platform')}.")
            continue
        platform = leg["platform"]
        if platform in by_platform:
            problems.append(f"I found more than one receipt for {platform}.")
            by_platform[platform] = {"status": "duplicate"}
        else:
            by_platform[platform] = leg
    platforms = {}
    artifacts = []
    targets = targets_by_platform(decl)
    for p in required_platforms(decl):
        leg = by_platform.get(p["id"])
        state = "missing" if leg is None else leg.get("status", "unknown")
        target = targets.get(p["id"], {})
        if state == "pass" and target.get("test_suite") is not None:
            suite = leg.get("test_suite") or {}
            if suite.get("status") != "pass":
                state = "test-suite-missing" if not suite else "test-suite-failed"
        if state == "pass" and target.get("release_artifacts") is not None:
            packages = [a for a in leg.get("artifacts", []) if a.get("kind") == "release-package"]
            sums = [a for a in leg.get("artifacts", []) if a.get("kind") == "checksums"]
            wanted = target["release_artifacts"]["name"].format(release=release)
            if ([a.get("name") for a in packages] != [wanted]
                    or [a.get("name") for a in sums] != ["SHA256SUMS"]):
                state = "release-artifacts-missing"
            else:
                a = packages[0]
                artifacts.append({"platform": p["id"], "name": a["name"], "sha256": a["sha256"],
                                  "bytes": a.get("bytes")})
        platforms[p["id"]] = state
    blocked = sorted(k for k, v in platforms.items() if v != "pass")
    return {
        "schema": SCHEMA_RELEASE, "release": release, "commit": commit,
        "platforms": platforms, "blocked_platforms": blocked, "problems": problems,
        "release_artifacts": sorted(artifacts, key=lambda a: a["name"]),
        "promotion": "allowed" if not blocked else "rejected",
        "partial_platform_promotion": False, "recorded_at": _now(),
    }


def _verified_leg_files(leg: dict, path: Path, target: dict, run_url: str) -> bool:
    """I verify the downloaded evidence before using its summarized status."""
    suite_spec = target["test_suite"]
    suite_file = path.parent / suite_spec["receipt"]
    suite_record = leg.get("test_suite") or {}
    if leg.get("run_url") != run_url or suite_record.get("receipt") != suite_file.name:
        return False
    suite = json.loads(suite_file.read_text(encoding="utf-8"))
    if (_sha256(suite_file) != suite_record.get("sha256") or suite.get("schema") != SCHEMA_SUITE
            or suite.get("kind") != "test_suite" or suite.get("status") != "pass"
            or any(suite.get(key) != leg.get(key) for key in ("commit", "release", "platform", "run_url"))
            or suite.get("manifest_sha256") != _sha256(ROOT / suite_spec["manifest"])):
        return False
    totals = suite.get("totals", {})
    if (totals != suite_record.get("totals") or not totals.get("runs")
            or totals.get("passed") != totals["runs"] or totals.get("failed") != 0
            or totals.get("backend_disagreements") != 0):
        return False
    dist = path.parent / "dist"
    pkg_name = target["release_artifacts"]["name"].format(release=leg["release"])
    expected = {"release-package": pkg_name, "checksums": "SHA256SUMS"}
    digests = {}
    for record in leg.get("artifacts", []):
        kind = record.get("kind")
        if kind not in expected:
            continue
        name = expected[kind]
        artifact = dist / name
        if (kind in digests or record.get("name") != name or record.get("path") != f"dist/{name}"
                or artifact.stat().st_size != record.get("bytes")
                or _sha256(artifact) != record.get("sha256")):
            return False
        digests[kind] = record["sha256"]
    return (digests.keys() == expected.keys()
            and (dist / "SHA256SUMS").read_text().splitlines() == [f"{digests['release-package']}  {pkg_name}"])


def run_aggregate(args) -> int:
    decl = load_declaration(Path(args.declaration))
    legs = []
    for path in sorted(Path(args.legs_dir).rglob("*.json")):
        try:
            leg = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if leg.get("schema") != SCHEMA_LEG:
            continue
        if args.check_files and leg.get("status") == "pass":
            try:
                verified = _verified_leg_files(leg, path, targets_by_platform(decl)[leg["platform"]], args.run_url)
            except (OSError, ValueError, KeyError, TypeError):
                verified = False
            if not verified:
                leg["status"] = "evidence-invalid"
        legs.append(leg)
    result = aggregate_legs(legs, decl, args.release, args.commit)
    result["run_url"] = args.run_url
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    if args.sha256sums and result["promotion"] == "allowed":
        # One release-wide checksum file across every platform's package.
        lines = [f"{a['sha256']}  {a['name']}" for a in result["release_artifacts"]]
        Path(args.sha256sums).parent.mkdir(parents=True, exist_ok=True)
        Path(args.sha256sums).write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["promotion"] == "allowed" else 1


def run_verify(args) -> int:
    decl = load_declaration(Path(args.declaration))
    expected = {p["id"]: "pass" for p in required_platforms(decl)}
    try:
        receipt = json.loads(Path(args.receipt).read_text())
    except (OSError, ValueError) as error:
        print(f"I could not read my platform matrix receipt ({error}).", file=sys.stderr)
        return 1
    if (
        not expected
        or not isinstance(receipt, dict)
        or receipt.get("schema") != SCHEMA_RELEASE
        or receipt.get("release") != args.release
        or receipt.get("commit") != args.commit
        or receipt.get("run_url") != args.run_url
        or receipt.get("promotion") != "allowed"
        or receipt.get("partial_platform_promotion") is not False
        or receipt.get("blocked_platforms") != []
        or receipt.get("platforms") != expected
    ):
        print("I require every declared platform to pass for this release, commit and run.",
              file=sys.stderr)
        return 1
    print(f"I verified my platform matrix receipt for {args.release} at {args.commit}.")
    return 0


# --------------------------------------------------------------------------- ci-status

def decide_from_ci_status(status: dict, decl: dict, head_sha: str | None = None,
                          workflow_name: str | None = None) -> dict:
    """Decide promotion from the hub's live ci/status document.

    I look for the release workflow's runs, choose the newest run at
    `head_sha` (or the newest run at all), and require a completed run
    tied to a commit. Each required platform and the aggregate verification
    must have exactly one job that completed with conclusion `success`.
    """
    workflow_name = workflow_name or decl.get("release_policy", {}).get(
        "workflow_name", "Release platform matrix")
    runs = [r for r in status.get("runs", []) if r.get("workflow_name") == workflow_name]
    if head_sha:
        runs = [r for r in runs if r.get("head_sha") == head_sha]
    runs.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    run = runs[0] if runs else None
    jobs: dict[str, list[dict]] = {}
    for job in (run or {}).get("jobs", []):
        jobs.setdefault(job["name"], []).append(job)
    targets = targets_by_platform(decl)

    def job_result(name: str) -> dict:
        matches = jobs.get(name, [])
        if len(matches) != 1:
            return {"state": "duplicate" if matches else "missing", "job": name, "url": None}
        job = matches[0]
        if job.get("status") == "completed" and job.get("conclusion") == "success":
            state = "pass"
        else:
            field = "conclusion" if job.get("status") == "completed" else "status"
            state = job.get(field) or "unknown"
            if state == "pass":
                state = "unknown"
        return {"state": state, "job": name, "url": job.get("url")}

    platforms = {p["id"]: job_result(targets[p["id"]]["evidence_job"])
                 for p in required_platforms(decl)}
    gate = job_result(decl["release_policy"]["gate_job"])
    blocked = sorted(k for k, v in platforms.items() if v["state"] != "pass")
    allowed = False
    if blocked:
        reason = "partial-platform release promotion refused: " + ", ".join(
            f"{k}={platforms[k]['state']}" for k in blocked)
    elif gate["state"] != "pass":
        reason = f"I require the aggregate verification job to pass. It reports {gate['state']}."
    elif run is None or not re.fullmatch(r"[0-9a-f]{40}", run.get("head_sha") or ""):
        reason = "I require the release workflow run to identify its commit."
    elif run.get("status") != "completed" or run.get("conclusion", "success") != "success":
        reason = "I require the release workflow run to complete successfully."
    else:
        reason = "all required platforms and aggregate verification passed"
        allowed = True

    return {
        "schema": SCHEMA_DECISION, "project": status.get("project_name"),
        "provider": status.get("provider"), "observed_at": status.get("observed_at"),
        "live_runs_observed": len(status.get("runs", [])),
        "workflow_name": workflow_name, "head_sha": head_sha,
        "run": None if run is None else {k: run.get(k) for k in
                                         ("run_id", "head_sha", "branch", "status", "url")},
        "platforms": platforms, "blocked_platforms": blocked, "gate": gate,
        "promotion": "allowed" if allowed else "rejected",
        "reason": reason,
    }


def _read_status(source: str) -> dict:
    if source == "-":
        return json.load(sys.stdin)
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source)
        token = os.environ.get("VTEAM_HUB_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 (operator-given URL)
            return json.load(resp)
    return json.loads(Path(source).read_text())


def run_ci_status(args) -> int:
    decl = load_declaration(Path(args.declaration))
    decision = decide_from_ci_status(_read_status(args.status), decl, args.head_sha, args.workflow)
    print(json.dumps(decision, indent=2))
    return 0 if decision["promotion"] == "allowed" else 1


def run_validate(args) -> int:
    decl = load_declaration(Path(args.declaration))
    problems = validate(decl, Path(args.root))
    for p in problems:
        print(f"invalid: {p}")
    if not problems:
        print("valid: " + ", ".join(p["id"] for p in required_platforms(decl)))
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate")
    v.add_argument("--declaration", default=str(DECLARATION))
    v.add_argument("--root", default=str(ROOT))
    v.set_defaults(func=run_validate)

    leg = sub.add_parser("leg")
    leg.add_argument("--platform", required=True)
    leg.add_argument("--release", required=True)
    leg.add_argument("--commit", required=True)
    leg.add_argument("--run-url", default="")
    leg.add_argument("--setup-outcome", default="success")
    leg.add_argument("--build-cmd", default="make platform-release-binaries")
    leg.add_argument("--suite", action="store_true",
                     help="run scripts/native_platform_suite.py and record its receipt")
    leg.add_argument("--suite-manifest", default="")
    leg.add_argument("--package", action="store_true",
                     help="package the release archive and SHA256SUMS with package_platform_release.py")
    leg.add_argument("--bundle-format", choices=("tar.gz", "zip"), default="tar.gz")
    leg.add_argument("--timeout", type=int, default=2400)
    leg.add_argument("--root", default=str(ROOT))
    leg.add_argument("--out", required=True)
    leg.set_defaults(func=run_leg)

    ag = sub.add_parser("aggregate")
    ag.add_argument("--legs-dir", required=True)
    ag.add_argument("--declaration", default=str(DECLARATION))
    ag.add_argument("--release", required=True)
    ag.add_argument("--commit", required=True)
    ag.add_argument("--run-url", default="")
    ag.add_argument("--check-files", action="store_true")
    ag.add_argument("--output", required=True)
    ag.add_argument("--sha256sums", default="", help="also write a release-wide SHA256SUMS here")
    ag.set_defaults(func=run_aggregate)

    verify = sub.add_parser("verify")
    verify.add_argument("--declaration", default=str(DECLARATION))
    verify.add_argument("--receipt", required=True)
    verify.add_argument("--release", required=True)
    verify.add_argument("--commit", required=True)
    verify.add_argument("--run-url", required=True)
    verify.set_defaults(func=run_verify)

    cs = sub.add_parser("ci-status")
    cs.add_argument("--status", required=True, help="file, '-' for stdin, or hub URL")
    cs.add_argument("--declaration", default=str(DECLARATION))
    cs.add_argument("--head-sha")
    cs.add_argument("--workflow")
    cs.set_defaults(func=run_ci_status)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
