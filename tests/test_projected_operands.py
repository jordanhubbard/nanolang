"""I evaluate projected operands through each NanoISA frontend."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
SOURCE = ROOT / "tests/nanoisa/fixtures/projected_operands.nano"


class ProjectedOperands(unittest.TestCase):
    def run_checked(self, *command):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_prefix_and_infix_field_projections(self):
        for compiler, flags in (
            ("nano_virt", []),
            ("nanoc_stage1", ["--emit-nvm"]),
            ("nanoc_stage2", ["--emit-nvm"]),
        ):
            with self.subTest(compiler=compiler), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "projected_operands.nvm"
                self.run_checked(BIN / compiler, SOURCE, *flags, "-o", output)
                self.run_checked(BIN / "nano_vm", "--verify-only", output)
                self.run_checked(BIN / "nano_vm", output)
