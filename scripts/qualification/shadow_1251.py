#!/usr/bin/env python3
"""I replay the original #1251 component gates and retain checksummed products."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile

ORIGINAL = "43deef317e7db6e62c70e9159eef81dcbabf694d"
LATE_REAP = "cbbfdcb70cb192abaf3f043fe07b7c8e7fa99db2"
TOOLS = ("nanoc_c", "nano_vm", "nvm2c", "nanoisa", "nano_virt")
SCHEMA = (
    "src_nano/generated/compiler_schema.nano", "src_nano/generated/compiler_ast.nano",
    "src/generated/compiler_schema.h", "src/nanoisa/generated_schema.h",
)
SAN = "-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
PROFILES = {"normal": "-O1", "san": "-O1", "o3": "-O3 -ftree-vectorize"}
GATES = {
    "completion": ("test_shadow_completion_observation", "test_cseed_shadow_trace",
                   "test_shadow_reap_deadline"),
    "imports": ("test_cseed_import_shadows",),
    "vm": ("test_vm_shadow_supervision", "test_shadow_runner"),
    "bytecode": ("test_bytecode_shadows.BytecodeShadows",),
    "late-reap": ("test_shadow_reap_deadline",),
    "ownership": ("test_nanovirt_extern_name_ownership",),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args])


def inventory(root, names):
    return {name: digest(root / name) for name in names}


def skip_non_products(directory, names):
    ignored = []
    for name in names:
        path = Path(directory) / name
        if name == "core" or name.startswith("core.") or path.is_symlink():
            ignored.append(name)
        elif not (path.is_file() or path.is_dir()):
            ignored.append(name)
    return ignored


def host_tools():
    compiler = Path("/usr/bin/gcc-13")
    commands = [compiler, Path("/usr/bin/cc"), Path("/usr/bin/make"), Path("/usr/bin/ar"),
                Path("/usr/bin/as"), Path("/usr/bin/ld"), Path("/usr/bin/python3")]
    for program in ("cc1", "collect2"):
        commands.append(Path(subprocess.check_output(
            [compiler, f"-print-prog-name={program}"], text=True).strip()))
    return {str(path): digest(path) for path in commands}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--source", default="HEAD")
    parser.add_argument("--built-tree", type=Path, help="Reuse a separately built, retained cold tree")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)
    source = git("rev-parse", "--verify", f"{args.source}^{{commit}}").decode().strip()
    mode = args.profile
    flags = f"-Wall -Wextra -Werror -std=c99 -g {PROFILES[mode]} -fPIC -Isrc -D_GNU_SOURCE"
    if mode == "san":
        flags += " " + SAN
    tree = args.built_tree.resolve() if args.built_tree else out.parent / f"{out.name}-tree"
    archive = out / "source.tar"
    archive.write_bytes(git("archive", source))
    with tarfile.open(archive) as tar:
        tracked = [member.name for member in tar if member.isfile()]
        if not args.built_tree:
            tree.mkdir()
            tar.extractall(tree, filter="data")
        expected = {
            name: hashlib.sha256(tar.extractfile(name).read()).hexdigest() for name in tracked
        }
    sources_before = inventory(tree, tracked)
    if sources_before != expected:
        raise RuntimeError("My extracted source does not match my pinned Git source.")

    tools_before = host_tools()
    compiler = "/usr/bin/gcc-13"
    environment = os.environ.copy()
    for key in ("ASAN_OPTIONS", "LSAN_OPTIONS", "UBSAN_OPTIONS", "NANO_SHADOW_TIMEOUT_SECONDS",
                "NANO_SHADOW_TRACE", "NANO_SHADOW_PHASE_TRACE"):
        environment.pop(key, None)
    if mode == "san":
        environment.update(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1",
                           UBSAN_OPTIONS="halt_on_error=1")
    environment["CC"] = compiler
    environment["NANO_SOURCE_C_OUTPUT_ROOT"] = str(out / "source-c-products")
    environment["NANO_RECORD_LIST_OUTPUT_ROOT"] = str(out / "source-c-products")
    (out / "source-c-products").mkdir()
    commands = {}
    overlays = {}
    images = {}

    def run(name, argv, timeout, extra=None):
        env = dict(environment, **(extra or {}))
        commands[name] = {"argv": list(map(str, argv)), "timeout": timeout}
        if extra:
            commands[name]["environment"] = extra
        print(f"I run {mode}/{name}.", flush=True)
        with (out / f"{name}.stdout").open("wb") as stdout, (out / f"{name}.stderr").open("wb") as stderr:
            try:
                result = subprocess.run(argv, cwd=tree, env=env, stdout=stdout, stderr=stderr,
                                        timeout=timeout)
                commands[name]["exit"] = result.returncode
            except subprocess.TimeoutExpired:
                commands[name]["exit"] = None
        return commands[name]["exit"] == 0

    def overlay(pin, paths):
        for path in paths:
            destination = tree / path
            if path not in overlays:
                overlays[path] = destination.read_bytes() if destination.exists() else None
            blob = git("show", f"{pin}:{path}")
            destination.write_bytes(blob)
            saved = out / "original-inputs" / pin / path
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(blob)

    make = ["make", "-f", "Makefile.gnu", f"-j{args.jobs}", "--no-print-directory",
            f"CC={compiler}", f"CFLAGS={flags}"]
    names = [f"bin/{name}" for name in TOOLS]
    if args.built_tree:
        for stage in ("schema", "build"):
            for stream in ("stdout", "stderr"):
                shutil.copyfile(tree.parent / f"{mode}-{stage}.{stream}", out / f"{stage}.{stream}")
        built = all((tree / name).is_file() for name in names)
    else:
        built = run("schema", [*make, *SCHEMA], 1800) and run("build", [*make, *names], 1800)

    if built:
        images = inventory(tree, names)
        (tree / ".test_output").mkdir(exist_ok=True)
        try:
            modules = {entry.split(".")[0] for gate, entries in GATES.items()
                       if gate != "ownership" for entry in entries}
            overlay(ORIGINAL, [f"tests/{name}.py" for name in sorted(modules)] +
                    ["scripts/compare_cseed_source_creation.py", "tests/native_process.py"])
            for name, tests in GATES.items():
                extra = None
                if name == "late-reap":
                    overlay(LATE_REAP, ["tests/test_shadow_reap_deadline.py"])
                    # The original fixture places -O1 after CC. Supply the profile to
                    # the runtime consumer after that argument, without editing the fixture.
                    wrapper = out / "runtime-cc"
                    profile = PROFILES[mode] + (f" {SAN}" if mode == "san" else "")
                    wrapper.write_text(f'#!/bin/sh\nexec {compiler} "$@" {profile}\n')
                    wrapper.chmod(0o755)
                    extra = {"CC": shlex.join([str(wrapper)])}
                run(name, ["python3", "-B", "-m", "unittest", "-v",
                           *[f"tests.{test}" for test in tests]], 600, extra)
        finally:
            for path, original in overlays.items():
                if original is None:
                    (tree / path).unlink()
                else:
                    (tree / path).write_bytes(original)

        module = out / "pub-extern.nvm"
        if run("emit", ["bin/nano_virt", "tests/test_pub_extern_fn.nano", "-o", module], 60):
            run("dump", ["bin/nanoisa", "dump", module], 60)
            run("verify", ["bin/nano_vm", "--verify-only", module], 60)
            run("execute", ["bin/nano_vm", module], 60)
        for name in names:
            path = out / name
            path.parent.mkdir(exist_ok=True)
            shutil.copy2(tree / name, path)
        shutil.copytree(tree / ".test_output", out / "observations", dirs_exist_ok=True,
                        ignore=skip_non_products)

    source_after = inventory(tree, tracked)
    images_after = inventory(tree, names) if built else {}
    toolchain_after = host_tools()
    consistent = source_after == sources_before and images_after == images and toolchain_after == tools_before
    required = {*GATES, "emit", "dump", "verify", "execute"}
    passed = built and consistent and required <= commands.keys() and all(
        run["exit"] == 0 for run in commands.values()
    )
    receipt = {
        "source": source, "baseline_tests": ORIGINAL, "late_reap_tests": LATE_REAP,
        "profile": mode, "compiler": subprocess.check_output([compiler, "--version"], text=True),
        "host": list(os.uname()), "compiler_flags": flags,
        "sanitizers": {k: environment[k] for k in ("ASAN_OPTIONS", "UBSAN_OPTIONS") if k in environment},
        "tools_before": tools_before, "tools_after": toolchain_after,
        "source_before": sources_before, "source_after": source_after,
        "images_before": images, "images_after": images_after,
        "reused_cold_build": bool(args.built_tree), "commands": commands,
        "component_passed": passed,
    }
    (out / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    sums = out / "SHA256SUMS"
    sums.write_text("".join(
        f"{digest(file)}  {file.relative_to(out)}\n"
        for file in sorted(out.rglob("*")) if file.is_file() and not file.is_symlink()
    ))
    print(f"I retain {out} (manifest SHA-256 {digest(sums)}).")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
