"""I exercise the production coverage loop with known compiler outcomes."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def reporting_script():
    source = (ROOT / "tests/test_vm_examples_coverage.sh").read_text()
    grants = source[source.index("grants_for() {"):].split("\n}\n", 1)[0] + "\n}\n"
    loop = source.split('skipped_list=""', 1)[1].split('if [ "$skipped" -ne 0 ]; then', 1)[0]
    return grants + 'skipped_list=""\n' + loop


class VmExampleReporting(unittest.TestCase):
    def test_example_budget_is_scoped_to_compiler_children(self):
        source = (ROOT / "tests/test_vm_examples_coverage.sh").read_text()
        start = source.index('if [ "${NANO_VM_EXAMPLE_SHADOW_TIMEOUT_SECONDS+x}"')
        budget = source[start:source.index("fi\n", start) + 3]
        for scoped, ambient in ((None, None), (None, "3"), ("60", "3"), ("", "3")):
            with self.subTest(scoped=scoped, ambient=ambient), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                compiler = directory / "compiler"
                compiler.write_text('#!/bin/sh\nprintf "%s" "${NANO_SHADOW_TIMEOUT_SECONDS-unset}" > "$work_dir/observed"\n')
                compiler.chmod(0o700)
                (directory / "probe.nano").touch()
                (directory / "eligible.txt").write_text("probe.nano\n")
                script = directory / "gate"
                script.write_text(budget + "\n" + reporting_script())
                env = dict(os.environ, REPO_ROOT=tmp, VM_COMPILER="compiler", EXAMPLES_DIR=tmp, work_dir=tmp)
                for name, value in (("NANO_VM_EXAMPLE_SHADOW_TIMEOUT_SECONDS", scoped),
                                    ("NANO_SHADOW_TIMEOUT_SECONDS", ambient)):
                    env.pop(name, None)
                    if value is not None:
                        env[name] = value
                result = subprocess.run(["bash", "-c", 'bash "$1" && printf "%s" "${NANO_SHADOW_TIMEOUT_SECONDS-unset}"',
                                         "outer-suite", str(script)], env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, ambient if ambient is not None else "unset")
                expected = scoped if scoped is not None else ambient
                self.assertEqual((directory / "observed").read_text(), expected if expected is not None else "unset")

    def test_vm_build_runs_compiler_from_repository_root_with_example_budget(self):
        with tempfile.TemporaryDirectory(prefix="nano-example-cwd-") as tmp:
            directory = Path(tmp)
            compiler = directory / "compiler"
            compiler.write_text(
                '#!/bin/sh\nprintf "%s\n%s\n%s\n" "$PWD" "$1" '
                '"${NANO_SHADOW_TIMEOUT_SECONDS-unset}" > "$4.observed"\n'
            )
            compiler.chmod(0o700)
            cases = ((None, None, "60"), (None, "3", "3"), ("45", "3", "45"), ("", "3", ""))
            for scoped, ambient, expected in cases:
                with self.subTest(scoped=scoped, ambient=ambient):
                    env = os.environ.copy()
                    for name, value in (("NANO_VM_EXAMPLE_SHADOW_TIMEOUT_SECONDS", scoped),
                                        ("NANO_SHADOW_TIMEOUT_SECONDS", ambient)):
                        env.pop(name, None)
                        if value is not None:
                            env[name] = value
                    result = subprocess.run(
                        ["make", "-C", "examples", "vm-examples",
                         "ALL_VM_SOURCES=language/nl_ownership_borrows.nano",
                         f"VM_COMPILER={compiler}", f"VM_RUNNER={compiler}", f"BIN_DIR={directory}"],
                        cwd=ROOT, env=env, capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(
                        (directory / "vm_nl_ownership_borrows.nvm.observed").read_text().splitlines(),
                        [str(ROOT), "examples/language/nl_ownership_borrows.nano", expected],
                    )

    def test_exit_status_and_modern_diagnostics(self):
        with tempfile.TemporaryDirectory(prefix="nano-example-reporting-") as tmp:
            directory = Path(tmp)
            compiler = directory / "compiler"
            compiler.write_text('#!/bin/sh\ncase "$1" in\n'
                                '*/silent.nano) exit 7;;\n'
                                '*/structured.nano) echo "-- E024 UNDEFINED VARIABLE" >&2; exit 42;;\n'
                                '*/legacy.nano) echo "error: legacy rejection" >&2; exit 3;;\n'
                                '*/passed.nano) exit 0;;\nesac\n')
            compiler.chmod(0o700)
            for name in ("silent", "structured", "legacy", "passed"):
                (directory / f"{name}.nano").touch()
            (directory / "eligible.txt").write_text("silent.nano\nstructured.nano\nlegacy.nano\npassed.nano\n")
            result = subprocess.run(["bash", "-c", reporting_script() +
                                     '\nprintf "count=%s%s\\n" "$skipped" "$skipped_list"'],
                                    env=dict(os.environ, REPO_ROOT=tmp, VM_COMPILER="compiler",
                                             EXAMPLES_DIR=tmp, work_dir=tmp),
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("count=3", result.stdout)
            self.assertIn("silent.nano: nano_virt exited 7 with no diagnostic", result.stdout)
            self.assertIn("structured.nano: exit 42: -- E024 UNDEFINED VARIABLE", result.stdout)
            self.assertIn("legacy.nano: exit 3: legacy rejection", result.stdout)
            self.assertNotIn("passed.nano:", result.stdout)

    def test_vm_examples_builds_forth_before_coverage(self):
        makefile = (ROOT / "Makefile.gnu").read_text()
        target_line = next(
            line for line in makefile.splitlines()
            if line.startswith("test-vm-examples:") and "nano_virt" in line
        )
        self.assertIn("nano_forth", target_line.split(":", 1)[1].split())


if __name__ == "__main__":
    unittest.main()
