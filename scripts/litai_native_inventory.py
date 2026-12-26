#!/usr/bin/env python3
"""I inventory the native recipes for my Make build and bootstrap on this host."""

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
TARGET = re.compile(
    r"Makefile\.gnu:\d+: (?:update )?target '([^']+)'(?: due to:(.*)| does not exist| is \.PHONY)?"
)
COMPILER = re.compile(r"(?:cc|gcc|clang)(?:-\d+)?")
ARCHIVER = re.compile(r"(?:ar|llvm-ar)(?:-\d+)?")
RUNTIMES = {f"lib/libnano_{name}_runtime.a" for name in ("file", "socket", "services", "websocket")}
STAGES = {*(f".stage{i}.built" for i in range(1, 4)), *(f".bootstrap{i}.built" for i in range(4))}
DEP_WORD = re.compile(r"(?:\\.|[^\s\\])+")
DEP_OUTPUT_FLAGS = {"-M", "-MM", "-MD", "-MMD", "-MP", "-MG"}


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
            target, prerequisites = match.groups()
            if target in units:
                raise ValueError(f"I found multiple recipe owners for {target}.")
            unit = {"make_prerequisites": (prerequisites or "").split(), "recipe": []}
            units[target] = unit
        elif unit is not None and line.strip():
            unit["recipe"].append(line.strip())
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
    # I drop dependency-output flags so the observation cannot overwrite an object or depfile.
    args = iter(argv[1:])
    scan = [argv[0]]
    for arg in args:
        if arg in {"-o", "-MF", "-MT", "-MQ"}:
            if next(args, None) is None:
                raise ValueError(f"I require an argument after {arg}.")
        elif arg != "-c" and arg not in DEP_OUTPUT_FLAGS:
            scan.append(arg)
    result = run(root, scan + ["-M", "-MG", "-MT", "inventory", "-MF", "-"])
    label, separator, names = result.replace("\\\n", " ").partition(":")
    if label != "inventory" or not separator:
        raise ValueError(f"I cannot read the dependencies for {shlex.join(argv)}.")
    paths = {re.sub(r"\\(.)", r"\1", word).replace("$$", "$")
             for word in DEP_WORD.findall(names)}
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
    trace = run(root, [make, "--no-print-directory", "--trace", "-n", "-B", "-j1",
                       "build", "bootstrap"])
    units = parse_trace(trace)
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
            if action["kind"] == "compile":
                compilers.add(action["argv"][0])
                action["header_scan"] = header_inputs(root, action["argv"])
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make", default="make", help="I require GNU Make with --trace.")
    args = parser.parse_args()
    try:
        report = inventory(ROOT, args.make)
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
