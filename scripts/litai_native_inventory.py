#!/usr/bin/env python3
"""I inventory the native recipes for my Make build and bootstrap on this host.

My make_prerequisites field lists the paths Make reports as out of date.
My make_rule_prerequisites and make_order_only_prerequisites describe the rule
even when Make reports only an explanation for running its recipe.
For each C compiler action, I record the union of the dependency rules for its
C sources, keeping missing paths under unresolved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.qualify_collection_corpus import verify_bootstrap


TARGET = re.compile(
    r"Makefile\.gnu:\d+: (?:update )?target '([^']+)'(?: due to:(.*)| does not exist| is \.PHONY)?"
)
TRACE_EXPLANATIONS = {"target does not exist", "target is .PHONY"}
MAKE_DATABASE = re.compile(
    r"(^# Make data base, printed on [^\n]*\n.*?^# Finished Make data base on [^\n]*\n?)",
    re.MULTILINE | re.DOTALL,
)
TARGET_VARIABLE = re.compile(r"^\s*[^\s=]+\s*(?::+=|[+?!]?=)")
COMPILER = re.compile(r"(?:cc|gcc|clang)(?:-\d+)?")
ARCHIVER = re.compile(r"(?:ar|llvm-ar)(?:-\d+)?")
RUNTIMES = {f"lib/libnano_{name}_runtime.a" for name in ("file", "socket", "services", "websocket")}
STAGES = {*(f".stage{i}.built" for i in range(1, 4)), *(f".bootstrap{i}.built" for i in range(4))}
DEP_WORD = re.compile(r"(?:\\.|[^\s\\])+")
DEP_OUTPUT_FLAGS = {"-M", "-MM", "-MD", "-MMD", "-MP", "-MG"}
LINK_MODE_FLAGS = {"-shared", "-dynamiclib", "-rdynamic"}


def run(root: Path, argv: list[str]) -> str:
    result = subprocess.run(argv, cwd=root, capture_output=True, text=True, check=False,
                            timeout=600, env={**os.environ, "LC_ALL": "C"})
    if result.returncode:
        raise ValueError(f"I failed to observe {shlex.join(argv)}.\n{result.stderr.strip()}")
    return result.stdout


def parse_trace(trace: str) -> dict:
    units = {}
    unit = None
    for line in trace.splitlines():
        match = TARGET.fullmatch(line)
        if match:
            target, reason = match.groups()
            if target in units:
                raise ValueError(f"I found multiple recipe owners for {target}.")
            reason = (reason or "").strip()
            # I keep Make's reported out-of-date prerequisites. GNU Make can
            # also put a reason with no prerequisite names after "due to:".
            prerequisites = [] if reason in TRACE_EXPLANATIONS else reason.split()
            unit = {"make_prerequisites": prerequisites, "recipe": []}
            units[target] = unit
        elif unit is not None and line.strip():
            unit["recipe"].append(line.strip())
    return units


def parse_make_plan(report: str) -> dict:
    # Recursive recipes print their databases inline. The parent prints last.
    parts = MAKE_DATABASE.split(report)
    if len(parts) < 3:
        raise ValueError("I did not observe the GNU Make rule database.")
    units = parse_trace("".join(parts[::2]))
    _, files_marker, files = parts[-2].partition("\n# Files\n")
    files, end_marker, _ = files.partition("\n# files hash-table stats:")
    if not files_marker or not end_marker:
        raise ValueError("I cannot locate the GNU Make file rules.")
    rules = set()
    for line in files.splitlines():
        target, colon, prerequisites = line.partition(":")
        if not colon or target not in units or TARGET_VARIABLE.match(prerequisites):
            continue
        if target in rules or prerequisites.startswith(":"):
            raise ValueError(f"I require a single GNU Make rule for {target}.")
        normal, _, order_only = prerequisites.partition("|")
        units[target]["make_rule_prerequisites"] = normal.split()
        units[target]["make_order_only_prerequisites"] = order_only.split()
        rules.add(target)
    if missing := units.keys() - rules:
        raise ValueError(f"I did not find GNU Make file rules for {', '.join(sorted(missing))}.")
    return units


def recipe_actions(target: str, recipe: list[str]) -> list[dict]:
    actions = []
    lines = iter(recipe)
    for raw in lines:
        line = raw.removesuffix("\\").rstrip("; ")
        if not line:
            continue
        head = line.split(maxsplit=1)[0]
        if COMPILER.fullmatch(Path(head).name):
            # A compiler invocation can wrap across Make recipe lines. A final
            # semicolon marks the end of an invocation inside a shell recipe.
            while raw.endswith("\\") and not raw.removesuffix("\\").rstrip().endswith(";"):
                raw = next(lines, "")
                line += " " + raw.removesuffix("\\").rstrip("; ")
            argv = shlex.split(line)
            if "-o" not in argv or argv.index("-o") == len(argv) - 1:
                raise ValueError(f"I cannot find the compiler output in {target}.")
            actions.append({"kind": "compile" if "-c" in argv else "link",
                            "output": argv[argv.index("-o") + 1], "argv": argv})
        elif ARCHIVER.fullmatch(Path(head).name):
            argv = shlex.split(line)
            if len(argv) < 4 or argv[1] != "rcs":
                raise ValueError(f"I cannot inventory the archive recipe for {target}.")
            output = argv[2]
            if target in RUNTIMES:
                publish = [shlex.split(command) for command in recipe if command.startswith("mv ")]
                if publish != [["mv", output, target]]:
                    raise ValueError(f"I cannot bind the staged archive to {target}.")
                output = target
            if output != target:
                raise ValueError(f"I found an archive output outside its Make target {target}.")
            actions.append({"kind": "archive", "output": output, "members": argv[3:],
                            "argv": argv})
    return actions


def header_inputs(root: Path, argv: list[str]) -> dict:
    # I run the preprocessor with the recipe's compile flags and keep system paths.
    # I drop output and linker options so dependency mode keeps prior files and
    # Clang does not diagnose unused libraries when the recipe uses -Werror.
    args = iter(argv[1:])
    scan = [argv[0]]
    for arg in args:
        if arg in {"-o", "-MF", "-MT", "-MQ", "-l", "-L", "-framework", "-Xlinker"}:
            if next(args, None) is None:
                raise ValueError(f"I require an argument after {arg}.")
        elif (arg != "-c" and arg not in DEP_OUTPUT_FLAGS and arg not in LINK_MODE_FLAGS
              and not arg.startswith(("-l", "-L", "-Wl,"))):
            scan.append(arg)
    result = run(root, scan + ["-M", "-MG", "-MT", "inventory", "-MF", "-"])
    # I get a separate dependency rule for each C input to a combined driver invocation.
    rules = result.replace("\\\n", " ").splitlines()
    records = [line.partition(":") for line in rules if line.strip()]
    sources = {arg for arg in scan[1:] if arg.endswith(".c") and not arg.startswith("-")}
    if len(records) != len(sources) or any(label != "inventory" or not names.strip()
                                          for label, _, names in records):
        raise ValueError(f"I cannot read the dependencies for {shlex.join(argv)}.")
    paths = {re.sub(r"\\(.)", r"\1", word).replace("$$", "$")
             for _, _, names in records for word in DEP_WORD.findall(names)}
    if not sources or not sources <= paths:
        raise ValueError(f"I cannot find every C source in the dependencies for {shlex.join(argv)}.")
    present = sorted(path for path in paths if (root / path).is_file())
    return {"observed": present, "unresolved": sorted(paths - set(present))}


def compiler_identity(root: Path, command: str) -> dict:
    binary = shutil.which(command, path=os.environ.get("PATH", os.defpath))
    if not binary:
        raise ValueError(f"I cannot locate the selected compiler {command}.")
    path = (root / binary).resolve(strict=True)
    with path.open("rb") as handle:
        identity = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": str(path), "sha256": identity,
            "version": run(root, [command, "--version"]).splitlines()}


def inventory(root: Path, make: str) -> dict:
    trace = run(root, [make, "--no-print-directory", "--trace", "-n", "-B", "-p", "-j1",
                       "build", "bootstrap"])
    units = parse_make_plan(trace)
    if missing := (RUNTIMES | STAGES | {"build", "bootstrap"}) - units.keys():
        raise ValueError(f"I did not observe the required Make recipes {', '.join(sorted(missing))}.")
    owners = {}
    compilers = set()
    for target, unit in units.items():
        unit["actions"] = actions = recipe_actions(target, unit["recipe"])
        if target in RUNTIMES and [a["kind"] for a in actions] != ["archive"]:
            raise ValueError(f"I require one archive producer for {target}.")
        if target.endswith(".o") and not any(a["output"] == target for a in actions):
            raise ValueError(f"I cannot identify the object producer for {target}.")
        for action in actions:
            output = action["output"]
            if owners.setdefault(output, target) != target:
                raise ValueError(f"I found multiple Make targets publishing {output}.")
            if action["kind"] != "archive":
                argv = action["argv"]
                compilers.add(argv[0])
                if action["kind"] == "compile" or any(
                    arg.endswith(".c") and not arg.startswith("-") for arg in argv[1:]
                ):
                    action["header_scan"] = header_inputs(root, argv)
    if not compilers:
        raise ValueError("I require compiler recipes in my build inventory.")
    for target, unit in units.items():
        for action in unit["actions"]:
            if action["kind"] == "archive" and (missing := set(action["members"]) - owners.keys()):
                raise ValueError(f"I did not observe a producer for {target} members {sorted(missing)}.")
    return {
        "schema": "nanolang/native-recipe-inventory@1",
        "host": f"{platform.system().lower()}-{platform.machine()}",
        "commit": run(root, ["git", "rev-parse", "HEAD"]).strip(),
        "checkout_dirty": bool(run(root, ["git", "status", "--porcelain"])),
        "make_targets": ["build", "bootstrap"],
        "self_hosted_recipe_targets": sorted(STAGES),
        "c_compilers": {command: compiler_identity(root, command) for command in sorted(compilers)},
        "tracked_nano_sources": sorted(name for name in run(root, ["git", "ls-files", "-z", "src_nano"]).split("\0")
                                       if name.endswith(".nano")),
        "recipe_groups": units,
        "native_output_owners": owners,
    }


def bootstrap_observation(root: Path) -> dict:
    """I read my completed local bootstrap commands and check their recorded inputs and logs."""
    receipt = root / "bin/nanoc_bootstrap.json"
    data = receipt.read_bytes()
    record = json.loads(data)
    if not isinstance(record, dict) or record.get("root") != str(root):
        raise ValueError("I require a bootstrap receipt for this checkout.")
    if record.get("phase") != "stage2":
        raise ValueError("I require both bootstrap generations before I inventory executed steps.")
    deadlines = {name: record[name] for name in ("stage_timeout_seconds", "shadow_timeout_seconds")}
    verify_bootstrap(receipt.parent, deadlines)

    work = Path(record["work"]).resolve(strict=True)
    if not work.is_relative_to(root / "obj/bootstrap-nanoisa"):
        raise ValueError("I require bootstrap logs under my local bootstrap work directory.")
    steps = record["steps"]
    for step in steps:
        path = Path(step["log"]).resolve(strict=True)
        if step["exit_code"] != 0 or not path.is_relative_to(work):
            raise ValueError(f"I require a successful local bootstrap log for {step['label']}.")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != step["log_sha256"]:
            raise ValueError(f"I require the recorded bootstrap log bytes for {step['label']}.")
    if receipt.read_bytes() != data:
        raise ValueError("I require the bootstrap receipt to remain unchanged during observation.")
    return {"receipt_sha256": hashlib.sha256(data).hexdigest(), "deadlines": deadlines,
            "recorded_artifacts": record["artifacts"], "steps": steps}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make", default="make", help="I require GNU Make with --trace.")
    parser.add_argument("--bootstrap-steps", action="store_true",
                        help="I include the executed steps from a completed local make bootstrap.")
    args = parser.parse_args()
    try:
        report = inventory(ROOT, args.make)
        if args.bootstrap_steps:
            report["local_bootstrap"] = bootstrap_observation(ROOT)
    except (KeyError, OSError, subprocess.TimeoutExpired, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
