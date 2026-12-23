#!/usr/bin/env python3
"""Pre-release `make examples` qualification: run, classify, and record receipts.

I run `make examples` as a pre-release qualification gate, never per pull
request (task 01a287cb). This helper has three subcommands:

  run        Run `make examples` (or a given command), tee its log, classify any
             failure and write one per-platform leg receipt.
  classify   Classify an existing log (for re-reading a downloaded CI log).
  aggregate  Combine the per-platform leg receipts into one release receipt.
             It passes only when every expected platform reports a pass.
  verify     Require a passing hosted receipt for the commit I will tag.

Every failure gets exactly one class:

  build   The product refused to compile or link an example (nanoc diagnostics,
          C compiler/linker errors, a module that will not build).
  test    The product compiled but its own checks failed (shadow tests,
          assertions, a crashing example).
  infra   The environment failed: a missing dependency, runner loss, disk,
          memory, network/mirror or rate limit, or the qualification deadline.
          An infra failure is not a product pass; it must be re-run.

Classification uses the first matching rule in priority order: infra signals
first (they explain everything that follows them), then test, then build. A
nonzero exit with no recognized signal is classed `build`, because the failing
command is a build; I record that it was unrecognized instead of guessing.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

SCHEMA_LEG = "nanolang/examples-qualification-leg@1"
SCHEMA_RELEASE = "nanolang/examples-qualification-receipt@1"
CLASSES = ("build", "test", "infra")
PLATFORMS = ("linux-x64", "linux-arm64", "macos-arm64", "windows-arm64")

# (class, cause, regex). Order matters: the first match wins.
RULES: list[tuple[str, str, re.Pattern[str]]] = [
    (c, cause, re.compile(rx, re.IGNORECASE | re.MULTILINE))
    for c, cause, rx in [
        ("infra", "disk-full", r"No space left on device|ENOSPC|Disk quota exceeded|EDQUOT"),
        ("infra", "out-of-memory",
         r"Cannot allocate memory|out of memory|Killed signal terminated program|"
         r"virtual memory exhausted|^Killed$"),
        ("infra", "runner-lost",
         r"runner has received a shutdown signal|lost communication with the server|"
         r"The operation was canceled"),
        ("infra", "rate-limited", r"rate limit|HTTP 429|Too Many Requests"),
        ("infra", "network",
         r"Could not resolve host|Temporary failure in resolving|Failed to fetch|"
         r"Connection (timed out|refused|reset)|Unable to connect to|TLS handshake"),
        ("infra", "deadline-exceeded",
         r"^\s*Alarm clock\b|qualification deadline of \d+ seconds expired|"
         r"^make(?:\[\d+\])?: \*\*\* \[[^\n]+\] (?:Alarm clock\b|Error 142\b)"),
        ("build", "unsupported-platform-header",
         r"^[a-z]:[/\\][^\n]*fatal error: 'sys/select\.h' file not found"),
        ("infra", "missing-dependency",
         r"Package '?[\w.+-]+'? was not found|No package '[\w.+-]+' found|"
         r"Package '[\w.+-]+' not found for module|"
         r"fatal error: [\w./+-]+\.h: No such file or directory|"
         r"'[\w./+-]+\.h' file not found|cannot find -l[\w.+-]+|"
         r"library not found for -l[\w.+-]+|command not found"),
        ("infra", "unsupported-toolchain",
         r"I refuse .* with unqualified assembler|I accept only GNU assembler"),
        ("build", "unsupported-shadow-supervisor",
         r"I cannot start my shadow child: Function not implemented\."),
        ("test", "shadow-test",
         r"Shadow test '[^']*' FAILED|Shadow tests failed|shadow tests failed|"
         r"I stopped shadow execution after \d+ seconds|"
         r"I will not publish after (?:File|TCP|WebSocket|mixed-service) shadow failure"),
        ("test", "assertion", r"Assertion failed|AssertionError"),
        ("test", "crash", r"Segmentation fault|Abort trap|Aborted \(core dumped\)|Bus error"),
        ("build", "c-compile",
         r"^(?:[a-z]:[/\\])?[^\s:]+(?:\.(?:c|cc|cpp|cxx|h|hpp)|[/\\]c\+\+[/\\][^\s:]+)"
         r":\d+:\d+: error:|\berror: .*\[-W"),
        ("build", "link", r"undefined reference to|Undefined symbols for architecture|"
                          r"ld returned \d+ exit status|linker command failed"),
        ("build", "nanoc",
         r"^(Error|error)( at line \d+)?[:,]|Type error|Parse error|"
         r"\.nano:\d+(:\d+)?: error|I cannot compile|Compilation failed|"
         r"I cannot retain the original source of this File service declaration|"
         r"I cannot acquire the immutable companion of this File service declaration"),
        ("build", "make", r"make(\[\d+\])?: \*\*\* .*Error \d+"),
    ]
]

FAILED_TARGET = re.compile(
    r"make(?:\[\d+\])?: \*\*\* \[(?:[^\]:]+:\d+: )?(?:[^\]]*/)?([^\]/]+)\] "
    r"(?:Error \d+|Alarm clock)")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def classify(log: str, exit_code: int, setup_outcome: str = "success") -> dict:
    """Return the classification of one leg. `exit_code` 0 is a pass."""
    stage1_failed = setup_outcome == "stage1-failure"
    if not stage1_failed and setup_outcome not in ("success", "", None):
        return {"verdict": "fail", "class": "infra", "cause": "setup-" + setup_outcome,
                "evidence": f"dependency/setup step outcome was {setup_outcome!r}",
                "failed_targets": [], "recognized": True}
    if exit_code == 0:
        return {"verdict": "pass", "class": None, "cause": None, "evidence": None,
                "failed_targets": [], "recognized": True}
    targets = []
    for t in FAILED_TARGET.findall(log):
        if t not in targets:
            targets.append(t)
    if stage1_failed and "stage1" not in targets:
        targets.append("stage1")
    # SIGALRM from the EXAMPLES_TIMEOUT perl alarm: 142 via a shell, -14 direct.
    if exit_code in (142, -14):
        return {"verdict": "fail", "class": "infra", "cause": "deadline-exceeded",
                "evidence": f"exit status {exit_code} (SIGALRM from EXAMPLES_TIMEOUT)",
                "failed_targets": targets, "recognized": True}
    if exit_code in (137, -9):
        return {"verdict": "fail", "class": "infra", "cause": "out-of-memory",
                "evidence": f"exit status {exit_code} (SIGKILL; usually the OOM killer)",
                "failed_targets": targets, "recognized": True}
    for cls, cause, rx in RULES:
        m = rx.search(log)
        if m:
            line_start = log.rfind("\n", 0, m.start()) + 1
            line_end = log.find("\n", m.end())
            line = log[line_start: line_end if line_end != -1 else len(log)].strip()
            return {"verdict": "fail", "class": cls, "cause": cause,
                    "evidence": line[:400], "failed_targets": targets, "recognized": True}
    return {"verdict": "fail", "class": "build", "cause": "unrecognized",
            "evidence": ("make stage1 failed without a recognized diagnostic" if stage1_failed
                         else f"exit status {exit_code}; no known failure signal in the log"),
            "failed_targets": targets, "recognized": False}


def _git_head() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _count_built(log: str) -> int:
    return len(re.findall(r"^Building \S+\.\.\.$", log, re.MULTILINE))


def cmd_run(a: argparse.Namespace) -> int:
    log_path = Path(a.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = a.command or ["make", "examples", f"EXAMPLES_TIMEOUT={a.timeout}"]
    started = time.monotonic()
    started_at = _now()
    if a.setup_outcome not in ("success", ""):
        # Setup already failed; running the build would only add noise.
        log_path.write_text(f"setup outcome: {a.setup_outcome}\n")
        if a.setup_log and Path(a.setup_log).is_file():
            with log_path.open("ab") as out:
                out.write(Path(a.setup_log).read_bytes())
        exit_code = 1
    else:
        with open(log_path, "wb") as out:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert proc.stdout is not None
            for chunk in iter(lambda: proc.stdout.readline(), b""):
                out.write(chunk)
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            exit_code = proc.wait()
    log = log_path.read_text(errors="replace")
    result = classify(log, exit_code, a.setup_outcome)
    receipt = {
        "schema": SCHEMA_LEG,
        "release": a.release,
        "platform": a.platform or f"{platform.system().lower()}-{platform.machine().lower()}",
        "runner": os.environ.get("RUNNER_NAME") or platform.node(),
        "commit": a.commit or _git_head(),
        "command": command,
        "started_at": started_at,
        "finished_at": _now(),
        "seconds": round(time.monotonic() - started, 1),
        "exit_code": exit_code,
        "examples_built": _count_built(log),
        "log": str(log_path),
        "log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
        "run_url": a.run_url,
        **result,
    }
    Path(a.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(a.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    _summarize([receipt])
    return 0 if result["verdict"] == "pass" else 1


def cmd_classify(a: argparse.Namespace) -> int:
    log = Path(a.log).read_text(errors="replace")
    result = classify(log, a.exit_code, a.setup_outcome)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["verdict"] == "pass" else 1


def aggregate(legs: list[dict], expected: list[str], release: str, commit: str | None,
              run_url: str | None = None) -> dict:
    by_platform: dict[str, list[dict]] = {}
    for leg in legs:
        by_platform.setdefault(leg.get("platform"), []).append(leg)
    rows = []
    for name in expected:
        matches = by_platform.get(name, [])
        if not matches:
            rows.append({"platform": name, "verdict": "fail", "class": "infra",
                         "cause": "missing-receipt",
                         "evidence": "no leg receipt was produced (runner loss or cancelled job)"})
            continue
        if len(matches) != 1:
            rows.append({"platform": name, "verdict": "fail", "class": "infra",
                         "cause": "duplicate-receipt",
                         "evidence": "I received multiple receipts for this platform"})
            continue
        leg, = matches
        if commit and leg.get("commit") != commit:
            rows.append({"platform": name, "verdict": "fail", "class": "infra",
                         "cause": "commit-mismatch",
                         "evidence": f"leg ran {leg.get('commit')}, receipt is for {commit}"})
            continue
        if leg.get("release") != release or (run_url and leg.get("run_url") != run_url):
            rows.append({"platform": name, "verdict": "fail", "class": "infra",
                         "cause": "receipt-identity-mismatch",
                         "evidence": "I require a leg from the same release and workflow run"})
            continue
        rows.append({k: leg.get(k) for k in (
            "platform", "verdict", "class", "cause", "evidence", "exit_code",
            "examples_built", "seconds", "commit", "log_sha256", "failed_targets", "run_url")})
    unexpected = sorted(set(by_platform) - set(expected), key=str)
    failures = {c: [r["platform"] for r in rows if r["verdict"] != "pass" and r["class"] == c]
                for c in CLASSES}
    passed = bool(rows) and not unexpected and all(r["verdict"] == "pass" for r in rows)
    return {
        "schema": SCHEMA_RELEASE,
        "release": release,
        "gate": "make examples (pre-release qualification; not a per-PR check)",
        "commit": commit,
        "generated_at": _now(),
        "verdict": "pass" if passed else "fail",
        "expected_platforms": expected,
        "unexpected_platforms": unexpected,
        "failures_by_class": failures,
        "legs": rows,
    }


def cmd_aggregate(a: argparse.Namespace) -> int:
    legs = []
    for p in sorted(Path(a.legs_dir).rglob("*.json")):
        try:
            data = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("schema") == SCHEMA_LEG:
            legs.append(data)
    expected = [x.strip() for x in a.expected.split(",") if x.strip()]
    receipt = aggregate(legs, expected, a.release, a.commit, a.run_url)
    if a.run_url:
        receipt["run_url"] = a.run_url
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    _summarize(receipt["legs"], receipt)
    return 0 if receipt["verdict"] == "pass" else 1


def _summarize(rows: list[dict], receipt: dict | None = None) -> None:
    lines = []
    if receipt:
        lines.append(f"### `make examples` pre-release qualification: {receipt['release']} "
                     f"— **{receipt['verdict'].upper()}**")
        lines.append("")
    lines.append("| Platform | Verdict | Class | Cause | Built | Seconds | Evidence |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in rows:
        ev = (r.get("evidence") or "").replace("|", "\\|")
        lines.append(f"| {r.get('platform')} | {r.get('verdict')} | {r.get('class') or ''} | "
                     f"{r.get('cause') or ''} | {r.get('examples_built', '')} | "
                     f"{r.get('seconds', '')} | {ev} |")
    text = "\n".join(lines) + "\n"
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write(text + "\n")


def cmd_verify(a: argparse.Namespace) -> int:
    try:
        receipt = json.loads(Path(a.receipt).read_text(encoding="utf-8"))
        if (receipt["schema"] != SCHEMA_RELEASE or receipt["release"] != a.release
                or receipt["commit"] != a.commit or receipt["run_url"] != a.run_url
                or receipt["verdict"] != "pass"
                or sorted(receipt["expected_platforms"]) != sorted(PLATFORMS)
                or receipt["unexpected_platforms"] != []
                or receipt["failures_by_class"] != {cls: [] for cls in CLASSES}):
            raise ValueError("I require a passing receipt bound to this release, commit and run.")
        legs = receipt["legs"]
        if sorted(leg["platform"] for leg in legs) != sorted(PLATFORMS):
            raise ValueError("I require exactly one receipt per examples platform.")
        for leg in legs:
            if (leg["verdict"] != "pass" or leg["exit_code"] != 0 or leg["class"] is not None
                    or leg["commit"] != a.commit or leg["run_url"] != a.run_url
                    or leg["failed_targets"] != [] or leg["examples_built"] <= 0
                    or not re.fullmatch(r"[0-9a-f]{64}", leg["log_sha256"])):
                raise ValueError(f"I require a passing leg with log evidence for {leg['platform']}.")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"I could not verify my examples receipt: {exc}", file=sys.stderr)
        return 1
    _summarize(legs, receipt)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--release", required=True)
    r.add_argument("--platform")
    r.add_argument("--commit")
    r.add_argument("--log", required=True)
    r.add_argument("--receipt", required=True)
    r.add_argument("--timeout", type=int, default=2400)
    r.add_argument("--setup-outcome", default="success")
    r.add_argument("--setup-log")
    r.add_argument("--run-url")
    r.add_argument("command", nargs="*", help="override command (default: make examples)")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("classify")
    c.add_argument("--log", required=True)
    c.add_argument("--exit-code", type=int, required=True)
    c.add_argument("--setup-outcome", default="success")
    c.set_defaults(func=cmd_classify)

    g = sub.add_parser("aggregate")
    g.add_argument("--legs-dir", required=True)
    g.add_argument("--expected", required=True, help="comma-separated platform names")
    g.add_argument("--release", required=True)
    g.add_argument("--commit")
    g.add_argument("--output", required=True)
    g.add_argument("--run-url")
    g.set_defaults(func=cmd_aggregate)

    v = sub.add_parser("verify")
    v.add_argument("--receipt", required=True)
    v.add_argument("--release", required=True)
    v.add_argument("--commit", required=True)
    v.add_argument("--run-url", required=True)
    v.set_defaults(func=cmd_verify)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
