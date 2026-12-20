#!/usr/bin/env python3
"""My release SDLC cycle under the pinned literate-ai (issue #1687).

literate-ai 1.5.2 is pinned in tools/litai/pin.json (exact wheel URL, sha256 and
upstream commit) and adopted natively under litai/. In that native profile
literate-ai holds project authority and leaves execution to my repository's own
tools ("execution_authority: repository-native-tools-and-ci"), so this driver
does the following:

  bootstrap  Create .litai-venv from the exact pinned wheel. I verify the wheel's
             sha256 before installing it, pin its dependency closure with
             tools/litai/constraints.txt, and require `litai --version` to report
             the pinned version and commit.
  authority  Run the pinned `litai project validate` and `litai status`. I
             require a current documentation authority review, an adopted
             project whose release authority is original source and whose
             execution is repository-native, and src/version.h to agree with
             every declared version mirror.
  cycle      Run authority -> build -> test -> qualify -> package from
             tools/litai/sdlc.json on this host, then write one receipt. The
             receipt binds the litai identity, the authority identities, every
             step's argv, exit code and log digest, and each package's sha256.
             The first failing stage stops the cycle, and I mark the remaining
             stages `skipped`. I never record a pass the run did not earn.
  verify     Re-check receipts: schema, self-digest, pin, plan, release, commit, stage
             completeness, log and artifact digests. With --require-platforms, I
             refuse unless every required platform passed at one commit.

Exit codes: 0 = pass, 1 = failed or refused, 2 = usage or environment error.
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
PIN = ROOT / "tools" / "litai" / "pin.json"
PLAN = ROOT / "tools" / "litai" / "sdlc.json"
SCHEMA_PIN = "nanolang/litai-pin@1"
SCHEMA_PLAN = "nanolang/litai-sdlc-plan@1"
SCHEMA_RECEIPT = "nanolang/litai-sdlc-receipt@1"
SCHEMA_VERIFY = "nanolang/litai-sdlc-verification@1"
STAGE_ORDER = ("authority", "build", "test", "qualify", "package")
HELLO = "examples/language/nl_hello.nano"
HELLO_EXPECTED = "Hello from NanoLang!"
VENV = ".litai-venv"
CACHE = ".litai-cache"


class DriverError(Exception):
    """An environment or configuration problem; exit code 2."""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def receipt_identity(receipt: dict) -> str:
    body = {k: v for k, v in receipt.items() if k != "receipt_identity"}
    return "sha256:" + hashlib.sha256(canonical(body)).hexdigest()


# --------------------------------------------------------------------------- pin and plan

def load_pin(path: Path = PIN) -> dict:
    pin = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = validate_pin(pin)
    if problems:
        raise DriverError("invalid litai pin: " + "; ".join(problems))
    return pin


def validate_pin(pin: dict) -> list[str]:
    problems = []
    if pin.get("schema") != SCHEMA_PIN:
        problems.append(f"schema must be {SCHEMA_PIN}")
    if pin.get("distribution") != "literate-ai":
        problems.append("distribution must be literate-ai")
    version = pin.get("version", "")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        problems.append(f"version {version!r} is not an exact release version")
    if not re.fullmatch(r"[0-9a-f]{40}", pin.get("git_commit", "")):
        problems.append("git_commit must be a full 40-hex commit")
    wheel = pin.get("wheel", {})
    if not re.fullmatch(r"[0-9a-f]{64}", wheel.get("sha256", "")):
        problems.append("wheel.sha256 must be 64 hex digits")
    if version and wheel.get("filename") != f"literate_ai-{version}-py3-none-any.whl":
        problems.append("wheel.filename does not name the pinned version")
    if version and not str(wheel.get("url", "")).startswith(
            f"https://github.com/jordanhubbard/literate-ai/releases/download/v{version}/"):
        problems.append("wheel.url is not the official release asset for the pinned version")
    if pin.get("profile") != "native":
        problems.append("profile must be native")
    return problems


def load_plan(path: Path = PLAN) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = validate_plan(plan)
    if problems:
        raise DriverError("invalid SDLC plan: " + "; ".join(problems))
    return plan


def step_matches_platform(step: dict, platform_id: str) -> bool:
    platforms = step.get("platforms")
    return platforms is None or platform_id in platforms


def validate_plan(plan: dict) -> list[str]:
    problems = []
    if plan.get("schema") != SCHEMA_PLAN:
        problems.append(f"schema must be {SCHEMA_PLAN}")
    required = plan.get("required_platforms")
    if not isinstance(required, list) or not required or not all(isinstance(p, str) and p for p in required):
        problems.append("required_platforms must be a non-empty list of platform ids")
        required = []
    required_set = set(required)
    ids = [s.get("id") for s in plan.get("stages", [])]
    if tuple(ids) != STAGE_ORDER:
        problems.append(f"stages must be exactly {list(STAGE_ORDER)} in order, found {ids}")
    for stage in plan.get("stages", []):
        if not stage.get("steps"):
            problems.append(f"stage {stage.get('id')!r} has no steps")
        for step in stage.get("steps", []):
            kind = step.get("kind")
            if kind not in ("litai-authority", "command", "hello-smoke", "archive"):
                problems.append(f"stage {stage.get('id')!r} has unknown step kind {kind!r}")
            if kind == "command" and not step.get("argv"):
                problems.append(f"stage {stage.get('id')!r} has a command without argv")
            if "platforms" in step:
                plats = step["platforms"]
                if not isinstance(plats, list) or not plats or not all(isinstance(p, str) and p for p in plats):
                    problems.append(f"stage {stage.get('id')!r} has invalid step platforms {plats!r}")
                elif required_set and not set(plats).issubset(required_set):
                    unknown = sorted(set(plats) - required_set)
                    problems.append(f"stage {stage.get('id')!r} references unknown platforms {unknown}")
        for plat in required:
            if not any(step_matches_platform(s, plat) for s in stage.get("steps", [])):
                problems.append(f"stage {stage.get('id')!r} has no steps for platform {plat!r}")
    for plat in required or [""]:
        first_stage = (plan.get("stages") or [{}])[0]
        first = [s for s in first_stage.get("steps", []) if not plat or step_matches_platform(s, plat)]
        if not first or first[0].get("kind") != "litai-authority":
            problems.append(f"the authority stage must start with the litai-authority step ({plat or 'all'})")
        if not any(s.get("kind") == "archive" and (not plat or step_matches_platform(s, plat))
                   for st in plan.get("stages", []) if st.get("id") == "package"
                   for s in st.get("steps", [])):
            problems.append(f"the package stage must archive its output ({plat or 'all'})")
    return problems


# --------------------------------------------------------------------------- bootstrap

def venv_paths(venv: Path) -> tuple[Path, Path]:
    bindir = venv / ("Scripts" if os.name == "nt" else "bin")
    exe = ".exe" if os.name == "nt" else ""
    return bindir / f"python{exe}", bindir / f"litai{exe}"


def litai_version_line(litai: Path) -> str:
    proc = subprocess.run([str(litai), "--version"], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise DriverError(f"`litai --version` failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def version_matches(line: str, pin: dict) -> bool:
    return line.startswith(f"litai {pin['version']} ") and f"git {pin['git_commit']}" in line


def fetch_wheel(pin: dict, cache: Path, wheel: Path | None = None) -> Path:
    """Return a local copy of the pinned wheel whose sha256 matches the pin."""
    want = pin["wheel"]["sha256"]
    if wheel is not None:
        got = sha256_file(wheel)
        if got != want:
            raise DriverError(f"{wheel} has sha256 {got}, pin requires {want}")
        return wheel
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / pin["wheel"]["filename"]
    if dest.exists() and sha256_file(dest) == want:
        return dest
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(pin["wheel"]["url"], timeout=300) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    got = sha256_file(tmp)
    if got != want:
        tmp.unlink()
        raise DriverError(f"downloaded wheel has sha256 {got}, pin requires {want}")
    tmp.replace(dest)
    return dest


def bootstrap(root: Path = ROOT, venv: Path | None = None, wheel: Path | None = None,
              log=None) -> dict:
    pin = load_pin(root / "tools" / "litai" / "pin.json")
    if sys.version_info < (3, 11):
        raise DriverError(f"literate-ai {pin['version']} needs Python 3.11+, found {_platform.python_version()}")
    venv = Path(venv or root / VENV)
    py, litai = venv_paths(venv)
    out = log or sys.stderr
    if litai.exists():
        try:
            line = litai_version_line(litai)
        except (DriverError, OSError):
            line = ""
        if version_matches(line, pin):
            return {"litai": str(litai), "version_line": line, "reused": True, "wheel_sha256": pin["wheel"]["sha256"]}
        out.write(f"[litai] replacing {venv}: found {line or 'an unusable install'}\n")
        shutil.rmtree(venv)
    whl = fetch_wheel(pin, root / CACHE, wheel)
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, stdout=out, stderr=out)
    pip_env = dict(os.environ)
    if pip_path := pip_env.pop("LITAI_PIP_PATH", None):
        # My hosted Windows CPython dependencies use MSVC. My Make stages use
        # CLANGARM64 and keep their own compiler and executable search path.
        pip_env["PATH"] = pip_path
        pip_env.pop("CC", None)
    subprocess.run([str(py), "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                    "-c", str(root / pin["constraints"]), str(whl)],
                   check=True, stdout=out, stderr=out, env=pip_env)
    line = litai_version_line(litai)
    if not version_matches(line, pin):
        raise DriverError(f"installed litai reports {line!r}, pin requires {pin['version']} at {pin['git_commit']}")
    return {"litai": str(litai), "version_line": line, "reused": False, "wheel_sha256": pin["wheel"]["sha256"]}


# --------------------------------------------------------------------------- authority

def source_version(root: Path, pin: dict) -> str:
    va = pin["version_authority"]
    text = (root / va["path"]).read_text(encoding="utf-8")
    m = re.search(rf'#define\s+{re.escape(va["macro"])}\s+"([^"]+)"', text)
    if not m:
        raise DriverError(f"{va['path']} does not define {va['macro']}")
    return m.group(1)


def json_pointer(doc, pointer: str):
    if not pointer.startswith("/"):
        raise ValueError(f"invalid JSON pointer: {pointer!r}")
    for part in pointer[1:].split("/"):
        doc = doc[part.replace("~1", "/").replace("~0", "~")]
    return doc


def version_authority(root: Path, pin: dict) -> dict:
    version = source_version(root, pin)
    mirrors, problems = [], []
    for m in pin["version_authority"].get("mirrors", []):
        try:
            value = json_pointer(json.loads((root / m["path"]).read_text(encoding="utf-8")), m["json_pointer"])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            value, exc_text = None, str(exc)
            problems.append(f"{m['path']}#{m['json_pointer']} unreadable: {exc_text}")
        else:
            if value != version:
                problems.append(f"{m['path']}#{m['json_pointer']} is {value!r}, {pin['version_authority']['path']} is {version!r}")
        mirrors.append({"path": m["path"], "json_pointer": m["json_pointer"], "value": value})
    return {"version": version, "source": pin["version_authority"]["path"], "mirrors": mirrors, "problems": problems}


def run_litai_json(litai: Path, args: list[str], root: Path, log) -> dict:
    log.write(f"$ {litai} --json {' '.join(args)}\n")
    log.flush()
    proc = subprocess.run([str(litai), "--json", *args], cwd=root, capture_output=True, text=True, timeout=900)
    log.write(proc.stdout[-4000:] + proc.stderr[-4000:] + "\n")
    for stream in (proc.stdout, proc.stderr):
        try:
            return json.loads(stream)
        except ValueError:
            continue
    raise DriverError(f"litai {' '.join(args)} exited {proc.returncode} without a JSON result")


def authority_check(root: Path, litai: Path, pin: dict, log) -> dict:
    """Return the authority facts and every problem found."""
    problems: list[str] = []
    validate = run_litai_json(litai, ["project", "validate", "."], root, log)
    vres = validate.get("result") or {}
    if not validate.get("ok"):
        problems.append(f"litai project validate refused: {validate.get('error')}")
    review = vres.get("authority_review", {})
    if review.get("state") != "current":
        problems.append(f"documentation authority review is {review.get('state')!r}, not current")
    if vres.get("project_id") not in (None, "nanolang"):
        problems.append(f"project id is {vres.get('project_id')!r}")
    status = run_litai_json(litai, ["status", "--project", "."], root, log)
    sres = status.get("result") or {}
    project = sres.get("project") or {}
    conv = project.get("conversion_authority") or {}
    delivery = sres.get("native_delivery") or {}
    if not status.get("ok"):
        problems.append(f"litai status refused: {status.get('error')}")
    if project.get("kind") != "adopted":
        problems.append(f"litai project kind is {project.get('kind')!r}, not adopted")
    if conv.get("release_authority") != "original-source":
        problems.append(f"release authority is {conv.get('release_authority')!r}, not original-source")
    if delivery.get("execution_authority") != "repository-native-tools-and-ci":
        problems.append(f"execution authority is {delivery.get('execution_authority')!r}")
    va = version_authority(root, pin)
    problems.extend(va["problems"])
    return {
        "project_id": vres.get("project_id"),
        "authority_identity": review.get("authority_identity"),
        "authority_review": review.get("state"),
        "authority_graph_identity": (vres.get("authority_graph") or {}).get("identity"),
        "conversion_authority_identity": conv.get("identity"),
        "conversion_stage": conv.get("stage"),
        "release_authority": conv.get("release_authority"),
        "execution_authority": delivery.get("execution_authority"),
        "version_authority": {k: va[k] for k in ("version", "source", "mirrors")},
        "problems": problems,
    }


# --------------------------------------------------------------------------- cycle

def detect_platform() -> str:
    system = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}.get(_platform.system(), _platform.system().lower())
    machine = _platform.machine().lower()
    arch = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(machine, machine)
    return f"{system}-{arch}"


def expand(value: str, ctx: dict) -> str:
    for key, sub in ctx.items():
        value = value.replace("{" + key + "}", sub)
    return value


def cycle_environment(plan: dict) -> dict:
    """The plan's declared environment; an explicit caller value wins."""
    env = dict(os.environ)
    for key, value in plan.get("environment", {}).items():
        env.setdefault(key, str(value))
    return env


def run_command(argv: list[str], log, timeout: int, cwd: Path, env: dict | None = None) -> tuple[str, int | None]:
    log.write(f"$ {' '.join(argv)}\n")
    log.flush()
    try:
        proc = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=env)
    except FileNotFoundError as exc:
        log.write(f"[litai-sdlc] cannot start {argv[0]}: {exc}\n")
        return "toolchain-missing", None
    except subprocess.TimeoutExpired:
        log.write(f"[litai-sdlc] timed out after {timeout}s\n")
        return "timeout", None
    if proc.returncode == 0:
        return "pass", 0
    return ("toolchain-missing" if proc.returncode == 127 else "fail"), proc.returncode


def resolve_executable(path: Path) -> Path:
    if os.name == "nt" and not path.exists():
        with_exe = path.with_name(path.name + ".exe")
        if with_exe.exists():
            return with_exe
    return path


def hello_smoke(compiler: Path, out: Path, log, timeout: int, cwd: Path,
                env: dict | None = None) -> tuple[str, int | None]:
    compiler = resolve_executable(compiler)
    exe = out / ("hello-smoke.exe" if os.name == "nt" else "hello-smoke")
    status, code = run_command([str(compiler), HELLO, "-o", exe.as_posix()], log, timeout, cwd, env)
    if status != "pass":
        return status, code
    try:
        proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.write(f"[litai-sdlc] smoke run failed: {exc}\n")
        return "fail", None
    log.write(proc.stdout + proc.stderr)
    if proc.returncode != 0 or HELLO_EXPECTED not in proc.stdout:
        log.write(f"[litai-sdlc] smoke expected {HELLO_EXPECTED!r} and exit 0, got exit {proc.returncode}\n")
        return "fail", proc.returncode
    return "pass", 0


def archive(source: Path, out: Path, name: str, fmt: str) -> Path:
    files = sorted(p for p in source.rglob("*") if p.is_file() or p.is_symlink())
    if fmt == "zip":
        dest = out / f"{name}.zip"
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, f"{name}/{p.relative_to(source).as_posix()}")
    else:
        dest = out / f"{name}.tar.gz"
        with tarfile.open(dest, "w:gz") as t:
            for p in files:
                t.add(p, f"{name}/{p.relative_to(source).as_posix()}", recursive=False)
    return dest


def git_commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def run_cycle(args) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    pin = load_pin(root / "tools" / "litai" / "pin.json")
    plan_path = root / "tools" / "litai" / "sdlc.json"
    plan = load_plan(plan_path)
    plan_sha256 = sha256_file(plan_path)
    platform_id = args.platform or detect_platform()
    commit = args.commit or git_commit(root)
    version = source_version(root, pin)
    expected_release = f"v{version}"
    release = args.release or expected_release
    fmt = args.archive_format or ("zip" if platform_id.startswith("windows") else "tar.gz")
    package_name = f"nanolang-{version}-{platform_id}"
    prefix = out / "prefix" / package_name
    ctx = {
        "prefix": prefix.as_posix(),
        "python": sys.executable,
        "out": out.as_posix(),
        "platform": platform_id,
        "release": release,
        "commit": commit,
    }
    only = set(args.stages.split(",")) if args.stages else set(STAGE_ORDER)
    env = cycle_environment(plan)

    stages: list[dict] = []
    artifacts: list[dict] = []
    litai_facts: dict = {"pinned_version": pin["version"], "pinned_commit": pin["git_commit"],
                         "wheel_sha256": pin["wheel"]["sha256"], "profile": pin["profile"]}
    authority: dict = {}
    failed: str = ""
    for stage in plan["stages"]:
        sid = stage["id"]
        rec = {"id": sid, "status": "skipped", "steps": [], "seconds": 0.0}
        stages.append(rec)
        if failed or sid not in only:
            rec["reason"] = f"after {failed}" if failed else "not selected"
            continue
        stage_steps = [step for step in stage["steps"] if step_matches_platform(step, platform_id)]
        log_path = out / f"{sid}.log"
        started = time.monotonic()
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            for step in stage_steps:
                kind = step["kind"]
                timeout = int(step.get("timeout_seconds", 3600))
                srec: dict = {"kind": kind}
                try:
                    if kind == "litai-authority":
                        boot = bootstrap(root, Path(args.venv) if args.venv else None,
                                         Path(args.wheel) if args.wheel else None, log)
                        litai_facts.update({"version_line": boot["version_line"], "reused_venv": boot["reused"]})
                        authority = authority_check(root, Path(boot["litai"]), pin, log)
                        if release != expected_release:
                            authority["problems"].append(
                                f"I require release {expected_release} from {pin['version_authority']['path']}. "
                                f"The requested release is {release}."
                            )
                        for p in authority["problems"]:
                            log.write(f"[litai-sdlc] authority: {p}\n")
                        srec["status"] = "fail" if authority["problems"] else "pass"
                        srec["problems"] = authority["problems"]
                    elif kind == "command":
                        argv = [expand(a, ctx) for a in step["argv"]]
                        srec["argv"] = step["argv"]
                        srec["status"], srec["exit_code"] = run_command(argv, log, timeout, root, env)
                    elif kind == "hello-smoke":
                        compiler = Path(expand(step["compiler"], ctx))
                        if not compiler.is_absolute():
                            compiler = root / compiler
                        srec["compiler"] = step["compiler"]
                        smoke_env = dict(env)
                        if step.get("nanolang_root"):
                            smoke_env["NANOLANG_ROOT"] = expand(step["nanolang_root"], ctx)
                        srec["status"], srec["exit_code"] = hello_smoke(compiler, out, log, timeout, root, smoke_env)
                    elif kind == "archive":
                        src = Path(expand(step["source"], ctx))
                        if not src.is_dir() or not any(src.rglob("*")):
                            log.write(f"[litai-sdlc] nothing to archive under {src}\n")
                            srec["status"] = "fail"
                        else:
                            dest = archive(src, out, package_name, fmt)
                            artifacts.append({"name": dest.name, "sha256": sha256_file(dest),
                                              "bytes": dest.stat().st_size, "kind": "install-prefix-archive",
                                              "platform": platform_id})
                            srec["status"] = "pass"
                            srec["artifact"] = dest.name
                except DriverError as exc:
                    log.write(f"[litai-sdlc] {exc}\n")
                    srec["status"], srec["error"] = "fail", str(exc)
                except (OSError, subprocess.SubprocessError) as exc:
                    log.write(f"[litai-sdlc] {type(exc).__name__}: {exc}\n")
                    srec["status"], srec["error"] = "fail", f"{type(exc).__name__}: {exc}"
                rec["steps"].append(srec)
                if srec["status"] != "pass":
                    break
        rec["seconds"] = round(time.monotonic() - started, 1)
        rec["log"] = log_path.name
        rec["log_sha256"] = sha256_file(log_path)
        rec["status"] = "pass" if all(s["status"] == "pass" for s in rec["steps"]) and rec["steps"] else "fail"
        if rec["status"] != "pass":
            bad = next((s for s in rec["steps"] if s["status"] != "pass"), {})
            failed = f"{sid}:{bad.get('status', 'fail')}"
        print(json.dumps({"stage": sid, "status": rec["status"], "seconds": rec["seconds"]}), flush=True)

    complete = all(s["status"] == "pass" for s in stages)
    status = "pass" if complete else "fail"
    reason = failed or ("" if complete else "stages not selected: " + ",".join(s["id"] for s in stages if s["status"] == "skipped"))
    receipt = {
        "schema": SCHEMA_RECEIPT,
        "release": release,
        "version": version,
        "platform": platform_id,
        "commit": commit,
        "run_url": args.run_url or "",
        "status": status,
        "reason": reason,
        "known_blocker": args.known_blocker or "",
        "litai": litai_facts,
        "authority": {k: v for k, v in authority.items() if k != "problems"},
        "plan_sha256": plan_sha256,
        "environment": {k: env[k] for k in sorted(plan.get("environment", {}))},
        "stages": stages,
        "artifacts": artifacts,
        "host": _platform.platform(),
        "machine": _platform.machine(),
        "python": _platform.python_version(),
        "recorded_at": _now(),
    }
    receipt["receipt_identity"] = receipt_identity(receipt)
    dest = out / f"litai-sdlc-{platform_id}.json"
    dest.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"platform": platform_id, "status": status, "reason": reason,
                      "receipt": str(dest), "receipt_identity": receipt["receipt_identity"]}))
    return 0 if status == "pass" else 1


# --------------------------------------------------------------------------- verify

def verify_receipt(receipt: dict, pin: dict, base: Path | None, commit: str | None,
                   *, plan_sha256: str, release: str, version: str) -> list[str]:
    problems = []
    who = receipt.get("platform", "?")
    if receipt.get("schema") != SCHEMA_RECEIPT:
        return [f"{who}: schema {receipt.get('schema')!r} is not {SCHEMA_RECEIPT}"]
    if receipt.get("receipt_identity") != receipt_identity(receipt):
        problems.append(f"{who}: receipt_identity does not match its content")
    lit = receipt.get("litai", {})
    if lit.get("pinned_version") != pin["version"] or lit.get("wheel_sha256") != pin["wheel"]["sha256"] \
            or lit.get("pinned_commit") != pin["git_commit"]:
        problems.append(f"{who}: receipt was not produced under the current litai pin {pin['version']}")
    if receipt.get("status") == "pass" and not version_matches(lit.get("version_line", ""), pin):
        problems.append(f"{who}: passing receipt lacks a matching litai version line")
    if commit and receipt.get("commit") != commit:
        problems.append(f"{who}: receipt is for commit {receipt.get('commit')}, not {commit}")
    if receipt.get("plan_sha256") != plan_sha256:
        problems.append(f"{who}: I require plan sha256 {plan_sha256}, received {receipt.get('plan_sha256')!r}")
    if receipt.get("release") != release:
        problems.append(f"{who}: I require release {release!r}, received {receipt.get('release')!r}")
    if receipt.get("version") != version:
        problems.append(f"{who}: I require source version {version!r}, received {receipt.get('version')!r}")
    ids = [s.get("id") for s in receipt.get("stages", [])]
    if tuple(ids) != STAGE_ORDER:
        problems.append(f"{who}: stages are {ids}, expected {list(STAGE_ORDER)}")
    statuses = [s.get("status") for s in receipt.get("stages", [])]
    derived = "pass" if statuses and all(s == "pass" for s in statuses) else "fail"
    if receipt.get("status") != derived:
        problems.append(f"{who}: status {receipt.get('status')!r} disagrees with its stages")
    if receipt.get("status") == "pass":
        auth = receipt.get("authority", {})
        if auth.get("authority_review") != "current" or auth.get("release_authority") != "original-source":
            problems.append(f"{who}: passing receipt lacks current litai authority")
        if not receipt.get("artifacts"):
            problems.append(f"{who}: passing receipt has no package artifact")
    if base is not None:
        for s in receipt.get("stages", []):
            if s.get("log"):
                p = base / s["log"]
                if not p.exists():
                    problems.append(f"{who}: log {s['log']} is missing")
                elif sha256_file(p) != s.get("log_sha256"):
                    problems.append(f"{who}: log {s['log']} does not match its digest")
        for a in receipt.get("artifacts", []):
            p = base / a["name"]
            if not p.exists():
                problems.append(f"{who}: artifact {a['name']} is missing")
            elif sha256_file(p) != a.get("sha256"):
                problems.append(f"{who}: artifact {a['name']} does not match its sha256")
    return problems


def run_verify(args) -> int:
    root = Path(args.root).resolve()
    pin = load_pin(root / "tools" / "litai" / "pin.json")
    plan_path = root / "tools" / "litai" / "sdlc.json"
    load_plan(plan_path)
    plan_sha256 = sha256_file(plan_path)
    version = source_version(root, pin)
    expected_release = f"v{version}"
    release = expected_release if args.release is None else args.release
    paths: list[Path] = []
    for item in args.receipts:
        p = Path(item)
        paths.extend(sorted(p.rglob("litai-sdlc-*.json")) if p.is_dir() else [p])
    problems: list[str] = []
    if release != expected_release:
        problems.append(f"I require release {expected_release} from {pin['version_authority']['path']}. "
                        f"The selected release is {release!r}.")
    by_platform: dict[str, dict] = {}
    commits = set()
    for p in paths:
        receipt = json.loads(p.read_text(encoding="utf-8"))
        if receipt.get("schema") == SCHEMA_VERIFY:
            # A downloaded artifact tree can also contain my aggregate report.
            continue
        problems.extend(verify_receipt(receipt, pin, p.parent if args.check_files else None, args.commit,
                                       plan_sha256=plan_sha256, release=release, version=version))
        plat = receipt.get("platform")
        if not isinstance(plat, str) or not plat:
            problems.append(f"{p}: I require a platform id in each receipt")
            continue
        if plat in by_platform:
            problems.append(f"{plat}: more than one receipt")
        by_platform[plat] = receipt
        commits.add(receipt.get("commit"))
    required = [x for x in (args.require_platforms or "").split(",") if x]
    if required:
        if len(commits) > 1:
            problems.append(f"receipts span commits {sorted(c or '' for c in commits)}")
        for plat in required:
            r = by_platform.get(plat)
            if r is None:
                problems.append(f"{plat}: no receipt")
            elif r.get("status") != "pass":
                problems.append(f"{plat}: {r.get('status')} ({r.get('reason')})")
    if not by_platform:
        problems.append("no receipts found")
    summary = {
        "schema": SCHEMA_VERIFY,
        "verified_at": _now(),
        "release": release,
        "plan_sha256": plan_sha256,
        "litai": {"version": pin["version"], "git_commit": pin["git_commit"], "wheel_sha256": pin["wheel"]["sha256"]},
        "platforms": {k: {"status": v.get("status"), "reason": v.get("reason"), "commit": v.get("commit"),
                          "receipt_identity": v.get("receipt_identity"),
                          "artifacts": [{"name": a["name"], "sha256": a["sha256"]} for a in v.get("artifacts", [])]}
                      for k, v in sorted(by_platform.items())},
        "required_platforms": required,
        "problems": problems,
        "verdict": "pass" if not problems else "refused",
    }
    text = json.dumps(summary, indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if summary["verdict"] == "pass" else 1


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--root", default=str(ROOT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bootstrap", help="install the pinned literate-ai into .litai-venv")
    b.add_argument("--venv")
    b.add_argument("--wheel", help="use this local wheel (its sha256 must match the pin)")
    a = sub.add_parser("authority", help="run the pinned litai authority and version gate")
    a.add_argument("--venv")
    a.add_argument("--wheel")
    ra = sub.add_parser("refresh-authority", help="record the current litai authority review marker and verify authority")
    ra.add_argument("--venv")
    ra.add_argument("--wheel")
    rv = sub.add_parser("check-release-version", help="check my selected release and every pinned version mirror")
    rv.add_argument("version")
    rv.add_argument("--print-mirror-paths", action="store_true", help="write NUL-delimited paths for Git staging")
    c = sub.add_parser("cycle", help="run the full SDLC cycle on this host and write a receipt")
    c.add_argument("--platform")
    c.add_argument("--release")
    c.add_argument("--commit")
    c.add_argument("--run-url")
    c.add_argument("--out", default=".test_output/litai-sdlc")
    c.add_argument("--stages", help=f"comma-separated subset of {','.join(STAGE_ORDER)}; a subset never passes")
    c.add_argument("--archive-format", choices=("tar.gz", "zip"))
    c.add_argument("--known-blocker", help="issue reference recorded when a failure is already tracked")
    c.add_argument("--venv")
    c.add_argument("--wheel")
    v = sub.add_parser("verify", help="verify receipts and, optionally, require every platform")
    v.add_argument("receipts", nargs="+", help="receipt files or directories containing litai-sdlc-*.json")
    v.add_argument("--commit")
    v.add_argument("--release", help="release label to verify (default: v plus the source version)")
    v.add_argument("--require-platforms", help="comma-separated platform ids that must all pass")
    v.add_argument("--check-files", action="store_true", help="re-hash logs and artifacts next to each receipt")
    v.add_argument("--output")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "check-release-version":
            root = Path(args.root).resolve()
            facts = version_authority(root, load_pin(root / "tools/litai/pin.json"))
            problems = facts["problems"]
            if facts["version"] != args.version:
                problems.append(f"I require version {args.version} in {facts['source']}. I found {facts['version']}.")
            if problems:
                for problem in problems:
                    print(f"litai-sdlc: {problem}", file=sys.stderr)
                return 1
            if args.print_mirror_paths:
                for path in dict.fromkeys(mirror["path"] for mirror in facts["mirrors"]):
                    sys.stdout.buffer.write(os.fsencode(path) + b"\0")
            return 0
        if args.cmd == "bootstrap":
            print(json.dumps(bootstrap(Path(args.root).resolve(), Path(args.venv) if args.venv else None,
                                       Path(args.wheel) if args.wheel else None)))
            return 0
        if args.cmd == "authority":
            root = Path(args.root).resolve()
            boot = bootstrap(root, Path(args.venv) if args.venv else None, Path(args.wheel) if args.wheel else None)
            facts = authority_check(root, Path(boot["litai"]), load_pin(root / "tools" / "litai" / "pin.json"), sys.stderr)
            facts["litai"] = boot["version_line"]
            print(json.dumps(facts, indent=2))
            return 1 if facts["problems"] else 0
        if args.cmd == "refresh-authority":
            root = Path(args.root).resolve()
            pin = load_pin(root / "tools" / "litai" / "pin.json")
            boot = bootstrap(root, Path(args.venv) if args.venv else None, Path(args.wheel) if args.wheel else None)
            litai = Path(boot["litai"])
            rec = run_litai_json(litai, ["project", "documentation-review", "--record", "."], root, sys.stderr)
            if not rec.get("ok"):
                raise DriverError(f"litai project documentation-review --record failed: {rec.get('error')}")
            facts = authority_check(root, litai, pin, sys.stderr)
            facts["litai"] = boot["version_line"]
            print(json.dumps(facts, indent=2))
            return 1 if facts["problems"] else 0
        if args.cmd == "cycle":
            return run_cycle(args)
        return run_verify(args)
    except DriverError as exc:
        print(f"litai-sdlc: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
