#!/usr/bin/env python3
"""I classify a hosted Actions job and allow one evidence-backed targeted rerun."""
import argparse
import json
import re
import subprocess
import sys
from typing import NamedTuple

RUNNER_LOSS = re.compile(
    r"(?:the runner has received a shutdown signal|"
    r"the hosted runner\b[^\n]*\blost communication|"
    r"the runner has lost communication)", re.I
)
RUNNER_CONFIGURATION = re.compile(
    r"(?:the configuration '[^']+' is not supported|runner image brownout)", re.I
)
MIRROR_FAILURE = re.compile(
    r"(?:failed to fetch|failed to download).*https?://\S*ubuntu\.com/\S+.*"
    r"(?:\b50[234]\b|connection (?:timed out|failed|refused)|"
    r"could not connect|temporary failure resolving)", re.I
)
SNAPSHOT_TIMEOUT = re.compile(
    r"^#\d+ \d+\.\d+ (?:Get|Ign):\d+ https://snapshot\.ubuntu\.com/\S+[^\n]*\n"
    r"^Command '\['docker', 'build', [^\n]+\]' timed out after \d+ seconds$",
    re.M,
)
CAPTURE_TOOL_FAILURE = re.compile(
    r"^ValueError: I require the qualified "
    r"(?:capture (?:clang|llvm-profdata|llvm-cov)|macOS SDK settings) identity;",
    re.M,
)
APT_STATUS = re.compile(r"^apt attempt \d+ failed \(exit (\d+)\)$", re.M)
TEST_FAILURE = re.compile(
    r"^(?:FAILED \((?:failures|errors)=|(?:FAIL|ERROR): test_|"
    r"==\d+==ERROR: (?:Address|Leak)Sanitizer:|\S+:\d+:\d+: runtime error:)", re.M
)
APT_SETUP = {
    "Install Linux dependencies", "Install dependencies (Ubuntu)",
    "Install dependencies", "Install regression dependencies",
}
IMAGE_SETUP = {"Build and inspect the pinned image"}
FAILED = {"failure", "cancelled", "timed_out", "startup_failure"}


class Classification(NamedTuple):
    category: str
    reason: str
    retryable: bool = False


def clean_log(log):
    log = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", log)
    return re.sub(r"^\d{4}-\d\d-\d\dT\S+Z ", "", log, flags=re.M)


def classify(job, annotations, log):
    if job["conclusion"] not in FAILED:
        return Classification("none", f"job conclusion is {job['conclusion']}")
    log = clean_log(log)
    errors = "\n".join(a["message"] for a in annotations if a["annotation_level"] == "failure")
    runner_errors = "\n".join(line.removeprefix("##[error]") for line in log.splitlines()
                              if line.startswith("##[error]"))
    failed_steps = {s["name"] for s in job["steps"] if s["conclusion"] in FAILED}
    if TEST_FAILURE.search(log):
        return Classification("test", "job log contains an assertion or sanitizer failure")
    if RUNNER_CONFIGURATION.search(errors):
        return Classification("infrastructure", "runner image unavailable for this configuration")
    if RUNNER_LOSS.search(errors + "\n" + runner_errors):
        return Classification("infrastructure", "runner shutdown or communication loss", True)
    if "Select qualified Darwin capture tools" in failed_steps and CAPTURE_TOOL_FAILURE.search(log):
        return Classification("infrastructure", "Darwin capture tool identity requires requalification")
    if failed_steps & IMAGE_SETUP and SNAPSHOT_TIMEOUT.search(log):
        return Classification("infrastructure", "Docker build timed out fetching the pinned Ubuntu snapshot", True)
    if failed_steps & (APT_SETUP | IMAGE_SETUP) and MIRROR_FAILURE.search(log):
        return Classification("infrastructure", "Ubuntu archive or snapshot fetch failed", True)
    apt_statuses = APT_STATUS.findall(log)
    if failed_steps & APT_SETUP and apt_statuses and apt_statuses[-1] in {"124", "137"}:
        return Classification("infrastructure", "bounded apt install attempt timed out", True)
    if job["conclusion"] == "failure" and failed_steps and log:
        abrupt = re.search(r"Process completed with exit code (?:137|143)\b", errors + "\n" + log)
        if not abrupt and not re.search(r"the operation was canceled|has timed out", errors, re.I):
            if failed_steps & (APT_SETUP | IMAGE_SETUP):
                return Classification("unknown", "setup failed without a recognized infrastructure signature")
            if not any(name.startswith("Require ") for name in failed_steps):
                return Classification("test", "job log and API record a failed gate step")
    return Classification("unknown", "job evidence does not establish a retryable infrastructure failure")


def api(repo, route, *options):
    return subprocess.run(
        ["gh", "api", f"repos/{repo}/{route}", *options],
        capture_output=True, text=True, check=True, timeout=90,
    ).stdout


def fetch_job_log(repo, route):
    option = "--allow-escape-sequences"
    try:
        try:
            # I capture the log as classification input and never print it to the terminal.
            return api(repo, route, option)
        except subprocess.CalledProcessError as error:
            if f"unknown flag: {option}" not in error.stderr.splitlines():
                raise
            return api(repo, route)
    except subprocess.CalledProcessError as error:
        if not re.search(r"\bHTTP (?:404|410)\b|BlobNotFound", error.stderr):
            raise
        print("I could not retrieve the step log (expired or unavailable).", file=sys.stderr)
        return ""


def rerun_refusal(job, run, result):
    if not result.retryable:
        return "I require evidence of a transient infrastructure failure."
    if run["status"] != "completed":
        return "I can request a targeted rerun after the workflow completes."
    if run["run_attempt"] != 1 or job["run_attempt"] != 1:
        return "I allow one targeted rerun per workflow run, on its first attempt."
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int, help="GitHub Actions job ID")
    parser.add_argument("--repo", default="jordanhubbard/nanolang")
    evidence = parser.add_mutually_exclusive_group()
    evidence.add_argument("--log", type=argparse.FileType("r"),
                          help="read retained job text for inspection only")
    evidence.add_argument("--rerun", action="store_true", help="request the bounded targeted rerun")
    args = parser.parse_args()
    base = f"actions/jobs/{args.job}"
    job = json.loads(api(args.repo, base))
    if job["status"] != "completed":
        parser.exit(1, "I classify completed jobs.\n")
    raw = api(args.repo, f"check-runs/{args.job}/annotations", "--paginate",
              "--jq", ".[] | @json")
    annotations = [json.loads(line) for line in raw.splitlines()]
    log = args.log.read() if args.log else fetch_job_log(args.repo, f"{base}/logs")
    result = classify(job, annotations, log)
    print(json.dumps({"job": args.job, "name": job["name"], **result._asdict()}), flush=True)
    if args.rerun:
        run = json.loads(api(args.repo, f"actions/runs/{job['run_id']}"))
        refusal = rerun_refusal(job, run, result)
        if refusal:
            parser.exit(1, refusal + "\n")
        api(args.repo, f"{base}/rerun", "--method", "POST")
        print(f"I requested a rerun of job {args.job} and its dependents.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        diagnostic = ascii(error.stderr.strip()) if error.stderr.strip() else str(error)
        sys.exit(f"I could not complete the GitHub CLI request: {diagnostic}")
    except (subprocess.TimeoutExpired, OSError) as error:
        sys.exit(f"I could not complete the evidence request: {error}")
