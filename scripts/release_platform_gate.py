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
  leg        Run one platform leg (build, smoke, bundle) and write its receipt.
  aggregate  Join leg receipts from a matrix run into one release receipt.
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
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "vteam.project.json"
SCHEMA_LEG = "nanolang/release-platform-leg@1"
SCHEMA_RELEASE = "nanolang/release-platform-receipt@1"
SCHEMA_DECISION = "nanolang/release-promotion-decision@1"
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


def run_leg(args) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / f"{args.platform}.log"
    steps: list[dict] = []
    status = "pass"
    reason = ""
    with open(log_path, "w") as log:
        if args.setup_outcome != "success":
            status, reason = "fail", f"setup:{args.setup_outcome}"
            steps.append({"name": "setup", "status": "fail", "detail": args.setup_outcome})
        else:
            plan = [
                ("build", args.build_cmd.split()),
                ("smoke-compile", [str(root / "bin" / "nanoc"), HELLO, "-o", str(out / "hello")]),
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
    artifacts = []
    if status == "pass":
        dest = bundle(root / "bin", out, args.release, args.platform, args.bundle_format)
        artifacts.append({"name": dest.name, "sha256": _sha256(dest), "bytes": dest.stat().st_size,
                          "kind": "qualification-bundle"})
    receipt = {
        "schema": SCHEMA_LEG, "release": args.release, "platform": args.platform,
        "commit": args.commit, "run_url": args.run_url, "status": status, "reason": reason,
        "steps": steps, "artifacts": artifacts, "host": _platform.platform(),
        "machine": _platform.machine(), "recorded_at": _now(), "log": log_path.name,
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
        if leg.get("commit") != commit:
            problems.append(f"{leg.get('platform')}: receipt is for commit {leg.get('commit')}, not {commit}")
            continue
        by_platform[leg["platform"]] = leg
    platforms = {}
    for p in required_platforms(decl):
        leg = by_platform.get(p["id"])
        platforms[p["id"]] = "missing" if leg is None else leg.get("status", "unknown")
    blocked = sorted(k for k, v in platforms.items() if v != "pass")
    return {
        "schema": SCHEMA_RELEASE, "release": release, "commit": commit,
        "platforms": platforms, "blocked_platforms": blocked, "problems": problems,
        "promotion": "allowed" if not blocked else "rejected",
        "partial_platform_promotion": False, "recorded_at": _now(),
    }


def run_aggregate(args) -> int:
    decl = load_declaration(Path(args.declaration))
    legs = []
    for path in sorted(Path(args.legs_dir).rglob("*.json")):
        try:
            legs.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    result = aggregate_legs(legs, decl, args.release, args.commit)
    result["run_url"] = args.run_url
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["promotion"] == "allowed" else 1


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
    leg.add_argument("--build-cmd", default="make stage1")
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
    ag.add_argument("--output", required=True)
    ag.set_defaults(func=run_aggregate)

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
