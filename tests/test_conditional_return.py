"""I exercise conditional return values through both NanoISA producers."""

import os
from pathlib import Path
import tempfile
import unittest

from tests.native_process import run_captured


ROOT = Path(__file__).resolve().parents[1]
VIRT = ROOT / "bin/nano_virt"
VM = ROOT / "bin/nano_vm"

SCALAR = """fn select(flag: bool) -> int {
    return if flag { 1 } else { 2 }
}

shadow select {
    assert (== (select true) 1)
    assert (== (select false) 2)
}

fn main() -> int {
    assert (== (select true) 1)
    assert (== (select false) 2)
    return 0
}

shadow main {
    assert (== (main) 0)
}
"""

RECORD = """struct Item { value: int }

fn select(flag: bool) -> Item {
    return if flag { Item { value: 13 } } else { Item { value: 24 } }
}

shadow select {
    assert (== (select true).value 13)
    assert (== (select false).value 24)
}

fn main() -> int {
    let left: Item = (select true)
    let right: Item = (select false)
    assert (== left.value 13)
    assert (== right.value 24)
    return 0
}

shadow main {
    assert (== (main) 0)
}
"""


class ConditionalReturn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory(prefix="nano-conditional-return-")
        cls.addClassCleanup(scratch.cleanup)
        cls.work = Path(scratch.name)
        cls.env = {**os.environ, "NANO_VM": str(VM)}
        if seed_override := os.environ.get("NANOLANG_CONDITIONAL_RETURN_SEED"):
            seed = Path(seed_override).resolve()
        else:
            seed = cls.work / "seed.nvm"
            cls.checked(VIRT, "src_nano/nanoc_v06.nano", "--emit-nvm", "--strip-debug",
                        "-o", seed, timeout=600)
        cls.checked(VM, "--verify-only", seed)
        cls.producers = {"c": [VIRT], "pure": [VM, seed, "--"]}

    @classmethod
    def checked(cls, *args, timeout=120):
        result = run_captured(args, cwd=ROOT, env=cls.env, timeout=timeout)
        if result.returncode != 0:
            raise AssertionError(f"{result.args} exited {result.returncode}\n"
                                 f"{(result.stdout + result.stderr).decode(errors='replace')}")

    def compile_and_run(self, producer, name, program):
        source = self.work / f"{producer}-{name}.nano"
        source.write_text(program, encoding="utf-8")
        output = source.with_suffix(".nvm")
        self.checked(*self.producers[producer], source, "--emit-nvm", "-o", output)
        self.checked(VM, "--verify-only", output)
        self.checked(VM, output)
        return output

    def test_branch_values(self):
        for producer in self.producers:
            for name, program in (("scalar", SCALAR), ("record", RECORD)):
                with self.subTest(producer=producer, fixture=name):
                    self.compile_and_run(producer, name, program)

    def test_malformed_branches_preserve_output(self):
        for name, producer in self.producers.items():
            output = self.compile_and_run(name, "prior", SCALAR)
            prior = output.read_bytes()
            for branch, malformed in (("{ 1 }", "1"), ("{ 2 }", "2")):
                with self.subTest(producer=name, branch=branch):
                    source = self.work / f"{name}-malformed.nano"
                    source.write_text(SCALAR.replace(branch, malformed), encoding="utf-8")
                    result = run_captured([*producer, source, "--emit-nvm", "-o", output],
                                          cwd=ROOT, env=self.env, timeout=120)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertEqual(output.read_bytes(), prior)


if __name__ == "__main__":
    unittest.main()
