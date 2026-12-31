#!/usr/bin/env python3
"""I qualify the C-seed shadow-emitter setup at its original deadline (#1298).

I run the unchanged command

    bin/nanoc_c tests/selfhost_shadow_emitter.nano -o <out>

with every shadow-limit override removed from the environment, so the
compiler applies its built-in 10-second shadow limit, inside the original
300-second setup budget. I then run every native shadow-emitter test through the C-seed route
(tests/test_native_shadow_emitter.py --c-seed-only) the same way. A separate traced run
reports per-shadow time; it is diagnostic only and never replaces the gate.

I write a JSON receipt with source/tool identities, every command, its exit
status and wall time, and the suite's per-test results. I exit nonzero when
any gate run or suite test fails.

With --stage2, I write a separate #1715 receipt for the Stage 2 setup
and run the default suite through both compilers.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "tests/selfhost_shadow_emitter.nano"
SETUP_BUDGET_SECONDS = 300  # unchanged outer setUpClass budget
SHADOW_LIMIT_SECONDS = 10   # the compiler default; I never override it
OVERRIDES = ("NANO_SHADOW_TIMEOUT_SECONDS", "NANO_SHADOW_TRACE", "NANO_LLM_SHADOW_JSON")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gate_environment(tmpdir):
    env = {k: v for k, v in os.environ.items() if k not in OVERRIDES}
    env["TMPDIR"] = str(tmpdir)
    return env


def run(command, env, timeout, log, observe_phases=False):
    start = time.monotonic()
    phases = []
    cleanup_error = None
    pending = b""
    # I measure the command's exit even if a descendant retains its output descriptor.
    with log.open("wb") as output, log.open("rb") as trace:
        process = subprocess.Popen([str(c) for c in command], cwd=ROOT, env=env,
                                   stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        while True:
            remaining = max(0, start + timeout - time.monotonic())
            try:
                process.wait(timeout=min(remaining, 0.05) if observe_phases else remaining)
            except subprocess.TimeoutExpired:
                pass
            if observe_phases:
                *lines, pending = (pending + trace.read()).split(b"\n")
                seconds = round(time.monotonic() - start, 3)
                for raw in lines:
                    line = raw.decode("utf-8", errors="replace").rstrip()
                    if (line.startswith(("[", "  ✓", "'/", "I am testing shadow ", "I stopped", "I cannot"))
                            or " -std=c11 " in line):
                        phases.append({"seconds": seconds, "message": line})
            if process.returncode is not None or time.monotonic() >= start + timeout:
                break
        timed_out = process.returncode is None
        if timed_out:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError as exc:
                cleanup_error = str(exc)
                process.kill()
            process.wait()
    elapsed = time.monotonic() - start
    result = {"command": [str(c) for c in command], "returncode": process.returncode,
              "timed_out": timed_out, "wall_seconds": round(elapsed, 3), "log": log.name,
              "shadow_deadline_message": "I stopped shadow execution after" in log.read_text()}
    if observe_phases:
        result["phases"] = phases
    if cleanup_error is not None:
        result["process_group_cleanup_error"] = cleanup_error
    return result


def traced_summary(log_text):
    total, count, slowest = 0.0, 0, []
    for line in log_text.splitlines():
        if not line.startswith('{"event":"shadow-complete"'):
            continue
        event = json.loads(line)
        count += 1
        total += event["elapsed_seconds"]
        slowest.append((event["elapsed_seconds"], event["name"]))
    slowest.sort(reverse=True)
    return {"completed_shadows": count, "summed_body_seconds": round(total, 3),
            "slowest": [{"name": n, "seconds": s} for s, n in slowest[:5]]}


def suite_results(output):
    results = {}
    for match in re.finditer(r"^(test\w+) \(([\w.]+)\)[^\n]*? \.\.\. (ok|FAIL|ERROR|skipped[^\n]*)$",
                             output, re.MULTILINE):
        results[f"{match.group(2)}.{match.group(1)}"] = match.group(3)
    summary = re.search(r"^Ran (\d+) tests? in ([\d.]+)s\s*\n\s*\n(OK|FAILED)[^\n]*", output, re.MULTILINE)
    return results, (summary.group(0).replace("\n", " ").strip() if summary else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--stage2", action="store_true")
    args = parser.parse_args()
    if args.runs is None:
        args.runs = 1 if args.stage2 else 3
    if args.runs < 1:
        parser.error("I require at least one gate run.")
    default_out = ".test_output/emitter-deadline-stage2" if args.stage2 else ".test_output/emitter-deadline"
    out = (ROOT / (args.out or default_out)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="emitter-deadline-", dir=out))
    env = gate_environment(tmp)

    compiler = ROOT / "bin" / ("nanoc_stage2" if args.stage2 else "nanoc_c")
    tool_names = ("nanoc_c", "nano_vm", "nanoisa", "nvm2c", "nano_aot_runtime.o")
    if args.stage2:
        tool_names += ("nanoc_stage2", "nanoc_stage2.nvm", "nanoc_bootstrap.json")
    tools = {name: sha256(ROOT / "bin" / name) for name in tool_names}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    receipt = {
        "issue": 1715 if args.stage2 else 1298,
        "revision": revision,
        "worktree_clean": not dirty,
        "host": {"system": platform.system(), "machine": platform.machine(),
                 "release": platform.release(), "python": platform.python_version(),
                 "runner": os.environ.get("RUNNER_NAME"), "image": os.environ.get("ImageOS"),
                 "image_version": os.environ.get("ImageVersion"),
                 "cc": os.environ.get("CC")},
        "source_sha256": sha256(ROOT / SOURCE),
        "tool_sha256": tools,
        "shadow_limit_seconds": SHADOW_LIMIT_SECONDS,
        "setup_budget_seconds": SETUP_BUDGET_SECONDS,
        "removed_overrides": [k for k in OVERRIDES if k in os.environ],
        "gate_runs": [],
    }

    passed = True
    if args.stage2:
        passed = not dirty and revision == os.environ.get("GITHUB_SHA", revision)
    for index in range(1, args.runs + 1):
        product = tmp / f"emitter-{index}"
        result = run([compiler, SOURCE, "-o", product], env, SETUP_BUDGET_SECONDS,
                     out / f"gate-{index}.log")
        result["passed"] = (result["returncode"] == 0 and not result["timed_out"]
                            and product.is_file() and os.access(product, os.X_OK))
        if result["passed"] and args.stage2:
            result["product_sha256"] = sha256(product)
        passed &= result["passed"]
        receipt["gate_runs"].append(result)
        print(f"gate run {index}: exit {result['returncode']} in {result['wall_seconds']}s"
              f" -> {'PASS' if result['passed'] else 'FAIL'}", flush=True)

    # Diagnostic only: the same command, same default limit, with tracing.
    trace_env = dict(env, NANO_SHADOW_TRACE="1")
    verbosity = ["--verbose"] if args.stage2 else []
    trace = run([compiler, *verbosity, SOURCE, "-o", tmp / "emitter-traced"], trace_env,
                SETUP_BUDGET_SECONDS, out / "traced.log", observe_phases=args.stage2)
    trace_text = (out / "traced.log").read_text()
    if args.stage2:
        trace["started_shadows"] = sum(line.startswith("I am testing shadow ")
                                       for line in trace_text.splitlines())
        trace_summary = f"{trace['started_shadows']} shadow starts"
    else:
        trace.update(traced_summary(trace_text))
        trace_summary = f"{trace['completed_shadows']} shadows, {trace['summed_body_seconds']}s summed body time"
    receipt["traced_diagnostic"] = trace
    print(f"traced diagnostic: exit {trace['returncode']}, {trace_summary}", flush=True)

    selection = [] if args.stage2 else ["--c-seed-only"]
    suite = run([sys.executable, "-m", "tests.test_native_shadow_emitter", *selection, "-v"],
                env, 3600, out / "test_suite.log")
    if args.stage2:
        suite["compilers"] = ["nanoc_c", "nanoc_stage2"]
    else:
        suite["compiler"] = "nanoc_c"
    suite["tests"], suite["summary"] = suite_results((out / "test_suite.log").read_text())
    suite["passed"] = (suite["returncode"] == 0 and not suite["timed_out"]
                       and len(suite["tests"]) == 12
                       and all(v == "ok" for v in suite["tests"].values()))
    passed &= suite["passed"]
    receipt["test_suite"] = suite
    print(f"test suite: {suite['summary']} -> {'PASS' if suite['passed'] else 'FAIL'}", flush=True)

    receipt["passed"] = bool(passed)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"receipt: {out / 'receipt.json'} -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
