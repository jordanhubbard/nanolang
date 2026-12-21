"""I refuse to publish NanoVirt output over my source inputs."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
VIRT = ROOT / "bin/nano_virt"
VM = ROOT / "bin/nano_vm"
SOURCE = ROOT / "tests/unit/test_map_constructor_contexts.nano"
REFUSAL = "I will not overwrite a source file"


class NanoVirtSourceAliases(unittest.TestCase):
    def assert_refuses_alias(self, source, output, *flags):
        result = subprocess.run(
            [VIRT, source, "-o", output, *flags],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(REFUSAL, result.stderr)

    def test_raw_output_refuses_existing_aliases(self):
        original = SOURCE.read_bytes()
        for alias in ("same path", "alternate spelling", "symlink", "hardlink"):
            with self.subTest(alias=alias), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                source = work / "input.nano"
                source.write_bytes(original)
                output = source
                if alias == "alternate spelling":
                    (work / "subdir").mkdir()
                    output = work / "subdir" / ".." / source.name
                elif alias == "symlink":
                    output = work / "output.nvm"
                    output.symlink_to(source.name)
                elif alias == "hardlink":
                    output = work / "output.nvm"
                    os.link(source, output)
                self.assert_refuses_alias(source, output, "--emit-nvm")
                self.assertEqual(source.read_bytes(), original)
                self.assertTrue(os.path.samefile(source, output))

    def test_wrappers_refuse_source_path(self):
        original = SOURCE.read_bytes()
        for flags in ((), ("--daemon-wrapper",)):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "input.nano"
                source.write_bytes(original)
                self.assert_refuses_alias(source, source, *flags)
                self.assertEqual(source.read_bytes(), original)

    def test_raw_output_refuses_imported_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source, dependency = work / "input.nano", work / "helper.nano"
            helper = b"pub fn answer() -> int { return 42 }\nshadow answer { assert (== (answer) 42) }\n"
            dependency.write_bytes(helper)
            source.write_text(
                'import "helper.nano" as Helper\n'
                "fn main() -> int { assert (== (Helper.answer) 42) return 0 }\n"
                "shadow main { assert (== (main) 0) }\n"
            )
            self.assert_refuses_alias(source, dependency, "--emit-nvm")
            self.assertEqual(dependency.read_bytes(), helper)

    def test_distinct_output_can_be_created_and_replaced(self):
        original = SOURCE.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input.nano", Path(tmp) / "output.nvm"
            source.write_bytes(original)
            for prior in (None, b"prior artifact"):
                with self.subTest(prior=prior):
                    if prior is not None:
                        output.write_bytes(prior)
                    for command in ([VIRT, source, "--emit-nvm", "-o", output], [VM, output]):
                        result = subprocess.run(
                            command, cwd=ROOT, capture_output=True, text=True, timeout=30,
                        )
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
