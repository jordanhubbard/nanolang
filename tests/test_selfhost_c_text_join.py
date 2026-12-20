"""I preserve the pinned C-text record through both NanoISA producers."""

import os
from pathlib import Path
import shutil
import tempfile
import unittest

from tests.native_process import run_captured


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/selfhost-c-text-join"
VM = ROOT / "bin/nano_vm"
SEED = Path(os.environ.get("NANOLANG_C_TEXT_TEST_SEED", ROOT / "bin/nanoc_seed.nvm")).resolve()


class SelfHostedCTextJoin(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="selfhost-c-text-join-")
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.env = {**os.environ, "NANO_VM": str(VM)}
        self.run_checked(VM, "--verify-only", SEED)

    def run_checked(self, *args):
        result = run_captured(args, cwd=self.work, env=self.env, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_historical_c_text(self):
        # I keep the exact e5b20896b343 blob and its repository-relative import.
        shutil.copytree(FIXTURES / "src_nano", self.work / "src_nano")
        driver = "minimal_join_field_driver.nano"
        shutil.copyfile(FIXTURES / driver, self.work / driver)
        (self.work / "direct.nano").write_text('''module direct
pub struct Value { text: string }
pub fn make() -> Value { return Value { text: "direct" } }
shadow make { assert (== (make).text "direct") }
''', encoding="utf-8")
        (self.work / "direct_driver.nano").write_text('''module "direct.nano" as direct
fn main() -> int {
    let value: direct.Value = (direct.make)
    (println value.text)
    return 0
}
shadow main { assert (== (main) 0) }
''', encoding="utf-8")
        producers = {
            "NanoVirt": [ROOT / "bin/nano_virt"],
            "self-hosted": [VM, SEED, "--"],
        }
        for name, producer in producers.items():
            for source, expected in ((driver, b'1|"\\101"\n'), ("direct_driver.nano", b"direct\n")):
                with self.subTest(producer=name, source=source):
                    output = f"{name}-{source}.nvm"
                    self.run_checked(*producer, source, "--emit-nvm", "-o", output)
                    self.run_checked(VM, "--verify-only", output)
                    self.assertEqual(self.run_checked(VM, output), expected)

    def test_host_array_context(self):
        source = self.work / "join.nano"
        source.write_text('''fn main() -> int {
    assert (== (str_join [] ",") "")
    assert (== (str_join ["a", "", "b"] "--") "a----b")
    return 0
}
shadow main { assert (== (main) 0) }
''', encoding="utf-8")
        output = self.work / "join.nvm"
        command = [VM, SEED, "--", source, "--emit-nvm", "-o", output]
        self.run_checked(*command)
        self.run_checked(VM, "--verify-only", output)
        self.run_checked(VM, output)
        prior = output.read_bytes()

        for invalid in ['(str_join [1] ",")', '(str_join (range 0 1) ",")', '(str_join ["a"] 1)']:
            with self.subTest(invalid=invalid):
                source.write_text(f"fn main() -> int {{ (println {invalid}) return 0 }}\n"
                                  "shadow main { assert (== (main) 0) }\n", encoding="utf-8")
                result = run_captured(command, cwd=self.work, env=self.env, timeout=120)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(output.read_bytes(), prior)


if __name__ == "__main__":
    unittest.main()
