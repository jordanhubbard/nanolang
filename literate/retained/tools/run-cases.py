#!/usr/bin/env python3
"""I run the selected Make cases and write the verifier report and command diagnostics."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

TEST_TIMEOUT = 1800
TAIL_BYTES = 4096
CASE_ID = re.compile(r"[A-Za-z0-9_.-]+")
# GNU Make reports a recipe killed by SIGALRM, including in recursive Make.
# A recipe that handles the signal in its shell may emit the shell diagnostic
# followed by Make's Error 142. Bash includes the line number, PID and command.
# I require both lines for a shell-handled alarm.
MAKE_ERROR = rb"^(?:g?make)(?:\[\d+\])?: \*\*\* \[[^\n]+\] "
ALARM = rb"Alarm clock(?:: 14)?"
MAKE_ALARM = re.compile(MAKE_ERROR + ALARM + rb"\s*$")
SHELL_ALARM = re.compile(rb"^(?:.*: )?" + ALARM + rb"\s*$")
BASH_ALARM = re.compile(rb"^[^\n]+: line \d+:[ \t]+\d+[ \t]+" + ALARM + rb"[ \t]+\S")
MAKE_ALARM_EXIT = re.compile(MAKE_ERROR + rb"Error 142\s*$")


def alarm_diagnostic(log_path):
    shell_alarm = None
    with log_path.open("rb") as log:
        for line in log:
            if MAKE_ALARM.match(line):
                return line.decode("utf-8", "replace").strip()
            if shell_alarm is not None and MAKE_ALARM_EXIT.match(line):
                return (shell_alarm + line).decode("utf-8", "replace").strip()
            shell_alarm = line if SHELL_ALARM.match(line) or BASH_ALARM.match(line) else None
    return None


def point_at(compiler, target):
    with tempfile.TemporaryDirectory(dir=compiler.parent, prefix=".nanoc-retained-") as temp:
        pending = Path(temp) / "nanoc"
        pending.symlink_to(target)
        pending.replace(compiler)


def run_case(case, reference, log_path, timeout):
    start = time.monotonic()
    load = os.getloadavg()
    timed_out = False
    with log_path.open("wb") as log:
        make = subprocess.Popen(
            ["make", case, f"NANOLANG_COMPILER={reference}"],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            code = make.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            make.kill()
            code = make.wait()
            timed_out = True

    evidence = {
        "id": case,
        "make_exit": code,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "host_load_at_start": load,
        "log": str(log_path),
    }
    if timed_out:
        evidence.update(status="case_deadline", deadline_seconds=timeout)
    elif code == -signal.SIGALRM:
        evidence.update(status="make_sigalrm")
    elif code == 0:
        evidence.update(status="passed")
    elif alarm := alarm_diagnostic(log_path):
        evidence.update(status="recipe_alarm", alarm_diagnostic=alarm)
    else:
        evidence.update(status="make_failed")
    return evidence


def run_cases(policy, report_path, action, timeout=TEST_TIMEOUT):
    cases = [entry["id"] for entry in json.loads(policy.read_text())["cases"]
             if entry["action"] == action]
    if (not cases or len(set(cases)) != len(cases)
            or any(not CASE_ID.fullmatch(case) or case.startswith(("-", ".")) for case in cases)):
        raise ValueError("I require unique Make case IDs for the selected test action.")

    compiler = Path("bin/nanoc")
    reference = compiler.with_name("nanoc_c").absolute()
    log_dir = Path("test-logs")
    log_dir.mkdir(exist_ok=True)
    results = []
    diagnostics = []
    point_at(compiler, "nanoc_c")
    try:
        for case in cases:
            log_path = log_dir / f"{case}.log"
            evidence = run_case(case, reference, log_path, timeout)
            diagnostics.append(evidence)
            passed = evidence["status"] == "passed"
            results.append({"id": case, "outcome": "passed" if passed else "failed", "reason": None})
            if not passed:
                with log_path.open("rb") as log:
                    log.seek(max(0, log.seek(0, os.SEEK_END) - TAIL_BYTES))
                    sys.stderr.write(f"--- {case} ---\n" + log.read().decode("utf-8", "replace") + "\n")
            if evidence["status"] == "case_deadline":
                # The action owner reaps the inherited process group on exit.
                # I leave later cases unrun while a Make descendant can still be live.
                break
    finally:
        staged = Path(".bootstrap3.built").is_file() and compiler.with_name("nanoc_stage2").is_file()
        point_at(compiler, "nanoc_stage2" if staged else "nanoc_c")

    report_path.write_text(json.dumps({
        "schema": "literate-ai/retained-project-test-report@1",
        "action": action,
        "cases": results,
    }, sort_keys=True) + "\n")
    # The verifier keeps command output even when a failed action cannot seal a report.
    print(json.dumps({"schema": "nanolang/retained-test-diagnostics@1",
                      "action": action, "cases": diagnostics}, sort_keys=True))
    return int(any(result["outcome"] == "failed" for result in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("report_path", type=Path)
    parser.add_argument("action")
    args = parser.parse_args()
    return run_cases(args.policy, args.report_path, args.action)


if __name__ == "__main__":
    raise SystemExit(main())
