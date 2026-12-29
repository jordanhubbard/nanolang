"""Issue #1702: verify nanoc_c shadow/native build and NanoVirt/VM parity for resource_effect_checker.nano."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tests" / "resource_effect_checker.nano"


class ResourceEffectCheckerParity(unittest.TestCase):
    def test_nanoc_c_native_matches_nanovirt_vm(self):
        env = os.environ.copy()
        env.setdefault("NANO_SHADOW_TIMEOUT_SECONDS", "300")
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            native = workdir / "resource_effect_checker_native"
            nvm = workdir / "resource_effect_checker.nvm"

            c_build = subprocess.run(
                [ROOT / "bin/nanoc_c", CHECKER, "-o", native],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=360,
            )
            combined = c_build.stdout + c_build.stderr
            self.assertEqual(c_build.returncode, 0, combined)
            self.assertNotIn("Unsupported array element type", combined)
            self.assertNotIn("Array index", combined)

            vm_build = subprocess.run(
                [ROOT / "bin/nano_virt", CHECKER, "--emit-nvm", "-o", nvm],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=360,
            )
            self.assertEqual(vm_build.returncode, 0, vm_build.stdout + vm_build.stderr)

            ok_fixture = workdir / "ok.nano"
            ok_fixture.write_text("fn main()->int{return 7}\n")
            leak_fixture = workdir / "leak.nano"
            leak_fixture.write_text(
                "resource struct Handle{value:int}\n"
                "fn main()->int{let h:Handle=Handle{value:7} return 7}\n"
            )

            cases = [
                ("ok", [ok_fixture], 0, ""),
                ("leak", [leak_fixture], 1, "ownership"),
                ("missing_arg", [], 2, ""),
            ]
            for name, args, expected_rc, expected_substr in cases:
                with self.subTest(case=name):
                    nat_run = subprocess.run(
                        [native, *args],
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    vm_cmd = [ROOT / "bin/nano_vm", nvm]
                    if args:
                        vm_cmd.extend(["--", *args])
                    vm_run = subprocess.run(
                        vm_cmd,
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(nat_run.returncode, expected_rc, nat_run.stdout + nat_run.stderr)
                    self.assertEqual(vm_run.returncode, expected_rc, vm_run.stdout + vm_run.stderr)
                    self.assertEqual(nat_run.stdout, vm_run.stdout)
                    if expected_substr:
                        self.assertIn(expected_substr, nat_run.stdout)


if __name__ == "__main__":
    unittest.main()
