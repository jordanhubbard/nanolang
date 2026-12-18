#!/usr/bin/env python3
"""I qualify the C-seed shadow-emitter setup at its original deadline (#1298).

I run the unchanged command

    bin/nanoc_c tests/selfhost_shadow_emitter.nano -o <out>

with every shadow-limit override removed from the environment, so the
compiler applies its built-in 10-second shadow limit, inside the original
300-second setup budget. I then run the unchanged native shadow-emitter suite
(tests/test_native_shadow_emitter.py) the same way. A separate traced run
reports per-shadow time; it is diagnostic only and never replaces the gate.

I write a JSON receipt with source/tool identities, every command, its exit
status and wall time, and the suite's per-test results. I exit nonzero when
any gate run or suite test fails.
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


def run(command, env, timeout, log):
    start = time.monotonic()
    process = subprocess.Popen([str(c) for c in command], cwd=ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, start_new_session=True)
    timed_out = False
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        timed_out = True
    elapsed = time.monotonic() - start
    log.write_text(output)
    return {"command": [str(c) for c in command], "returncode": process.returncode,
            "timed_out": timed_out, "wall_seconds": round(elapsed, 3), "log": log.name,
            "shadow_deadline_message": "I stopped shadow execution after" in output}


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
    parser.add_argument("--out", default=".test_output/emitter-deadline")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--skip-suite", action="store_true",
                        help="only the C-seed setup gate (no nanoc_stage2 available)")
    args = parser.parse_args()
    out = (ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="emitter-deadline-", dir=out))
    env = gate_environment(tmp)

    compiler = ROOT / "bin/nanoc_c"
    tools = {name: sha256(ROOT / "bin" / name) for name in
             ("nanoc_c", "nanoc_stage2", "nano_vm", "nanoisa", "nvm2c")
             if (ROOT / "bin" / name).is_file()}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    receipt = {
        "issue": 1298,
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
    for index in range(1, args.runs + 1):
        product = tmp / f"emitter-{index}"
        result = run([compiler, SOURCE, "-o", product], env, SETUP_BUDGET_SECONDS,
                     out / f"gate-{index}.log")
        result["passed"] = (result["returncode"] == 0 and not result["timed_out"]
                            and product.is_file())
        passed &= result["passed"]
        receipt["gate_runs"].append(result)
        print(f"gate run {index}: exit {result['returncode']} in {result['wall_seconds']}s"
              f" -> {'PASS' if result['passed'] else 'FAIL'}", flush=True)

    # Diagnostic only: the same command, same default limit, with tracing.
    trace_env = dict(env, NANO_SHADOW_TRACE="1")
    trace = run([compiler, SOURCE, "-o", tmp / "emitter-traced"], trace_env,
                SETUP_BUDGET_SECONDS, out / "traced.log")
    trace.update(traced_summary((out / "traced.log").read_text()))
    receipt["traced_diagnostic"] = trace
    print(f"traced diagnostic: exit {trace['returncode']}, {trace['completed_shadows']} shadows,"
          f" {trace['summed_body_seconds']}s summed body time", flush=True)

    if not args.skip_suite:
        suite = run([sys.executable, "-m", "unittest", "-v", "tests.test_native_shadow_emitter"],
                    env, 3600, out / "test_suite.log")
        suite["tests"], suite["summary"] = suite_results((out / "test_suite.log").read_text())
        suite["passed"] = (suite["returncode"] == 0 and not suite["timed_out"] and suite["tests"]
                           and all(v == "ok" for v in suite["tests"].values()))
        passed &= bool(suite["passed"])
        receipt["test_suite"] = suite
        print(f"test suite: {suite['summary']} -> {'PASS' if suite['passed'] else 'FAIL'}", flush=True)

    receipt["passed"] = bool(passed)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"receipt: {out / 'receipt.json'} -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
