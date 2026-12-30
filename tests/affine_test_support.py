"""I share compiler routes and execution checks across affine identity suites."""
from pathlib import Path
import os
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COMPILER_ROOT = Path(os.environ.get("NANOLANG_AFFINE_COMPILER_ROOT", ROOT / "bin"))


def compiler_routes():
    compilers = os.environ.get(
        "NANOLANG_AFFINE_COMPILERS", "nanoc_c,nano_virt,nanoc_stage1,nanoc_stage2",
    ).split(",")
    for compiler in compilers:
        if compiler != "nano_virt":
            yield compiler, "native"
        if compiler in ("nano_virt", "nanoc_stage1", "nanoc_stage2"):
            yield compiler, "nvm"


def native_compilers():
    compilers = [compiler for compiler, target in compiler_routes() if target == "native"]
    if not compilers:
        raise ValueError("I require a native compiler in NANOLANG_AFFINE_COMPILERS.")
    return compilers


def compile_product(compiler, target, source, output, env=None):
    command = [COMPILER_ROOT / compiler, source, "-o", output]
    if target == "nvm":
        command.append("--emit-nvm")
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)


def check_execution(test, target, output, env=None):
    if target == "native":
        run = subprocess.run([output], capture_output=True, text=True, timeout=10)
        test.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return

    vm = ROOT / "bin/nano_vm"
    configuration = os.environ if env is None else env
    cc = shlex.split(configuration.get("NANO_NATIVE_TEST_CC") or configuration.get("CC") or "cc")
    generated = output.with_suffix(".c")
    binary = output.parent / "program"

    def run_checked(command, timeout=120):
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        test.assertEqual(result.returncode, 0, f"{command[0]}\n{result.stdout}{result.stderr}")
        return result.stdout

    run_checked([vm, "--verify-only", output])
    vm_stdout = run_checked([vm, output])
    run_checked([ROOT / "bin/nvm2c", output, "-o", generated])
    run_checked([*cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fno-sanitize-recover=all",
                 generated, "-lm", "-o", binary])
    test.assertEqual(run_checked([binary], timeout=10), vm_stdout)
