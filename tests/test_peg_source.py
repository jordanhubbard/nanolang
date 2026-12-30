"""I qualify my original PEG fixture and capture ownership through the source driver."""

import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
FIXTURE = ROOT / "tests/test_std_peg.nano"


class PegSource(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.compiler = shlex.split(os.environ.get("NANO_PEG_COMPILER", str(BIN / "nanoc_stage2")))
        self.env = {**os.environ, "NANO_SHADOW_TRACE": "1", "NANO_SHADOW_TIMEOUT_SECONDS": "120"}

    def command(self, argv, timeout=60, *, exit_code=0):
        result = run_captured(argv, cwd=ROOT, env=self.env, timeout=timeout,
                              stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode, exit_code, result.stdout.decode(errors="replace"))
        return result.stdout

    def compile(self, source, output, *flags, exit_code=0):
        return self.command([*self.compiler, source, *flags, "-o", output], 120, exit_code=exit_code)

    def test_original_peg_shadows(self):
        self.assertEqual(hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                         "f11de0f00ad9349cf171eee10eb79b20e4d5f6a7af24a126ae65d2eb61c89bb2")
        for name, flags, launcher in (
            ("peg.nvm", ["--emit-nvm"], [BIN / "nano_vm"]),
            ("peg", [], []),
        ):
            with self.subTest(product=name):
                product = self.work / name
                log = self.compile(FIXTURE, product, *flags)
                for shadow in ("peg_literal_sequence", "peg_choice", "peg_class_plus_capture"):
                    self.assertIn(f"I am testing shadow {shadow}\n".encode(), log)
                if launcher:
                    self.command([*launcher, "--verify-only", product])
                self.assertEqual(self.command([*launcher, product]), b"")

    def test_capture_lives_after_free(self):
        source = self.work / "capture.nano"
        source.write_text(r'''from "std/peg/peg.nano" import quick_match, quick_captures

fn main() -> int {
    assert (not (quick_match "(" "invalid"))
    let saved: array<string> = (quick_captures "([a-z]+)" "word")
    let missed: array<string> = (quick_captures "([a-z]+)" "12")
    assert (== (array_length missed) 0)
    assert (== (array_length saved) 1)
    assert (== (at saved 0) "word")
    return 0
}
shadow main { assert (== (main) 0) }
''')
        module, translated, native = (self.work / name for name in ("capture.nvm", "capture.c", "capture"))
        self.compile(source, module, "--emit-nvm")
        self.command([BIN / "nano_vm", "--verify-only", module])
        self.assertEqual(self.command([BIN / "nano_vm", module]), b"")
        self.compile(source, native)
        self.assertEqual(self.command([native]), b"")
        self.command([BIN / "nvm2c", module, "-o", translated], 120)
        cc = shlex.split(os.environ.get("CC", "clang"))
        host_flags = ["-rdynamic", "-ldl"] if sys.platform == "linux" else []
        self.command([*cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror",
                      "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                      translated, BIN / "nano_aot_runtime.o", "-lm", *host_flags, "-o", native], 120)
        self.assertEqual(self.command([native]), b"")

    def test_bad_peg_declarations_preserve_verified_output(self):
        source = self.work / "modules/std/peg/peg.nano"
        source.parent.mkdir(parents=True)
        product = self.work / "prior.nvm"
        source.write_text("fn main() -> int { return 0 }\n")
        self.compile(source, product, "--emit-nvm")
        previous = product.read_bytes()
        for result, diagnostic in (
            ("NlPeg", b"I require my PEG handle declaration and provider for this ABI"),
            ("int", b"I require the exact artifact result and arity"),
        ):
            with self.subTest(result=result):
                source.write_text(f'''opaque type NlPeg
extern fn nl_peg_compile(pattern: string) -> {result}
fn main() -> int {{
    unsafe {{ (nl_peg_compile "abc") }}
    return 0
}}
''')
                self.assertIn(diagnostic, self.compile(source, product, "--emit-nvm", exit_code=1))
                self.assertEqual(product.read_bytes(), previous)
                self.command([BIN / "nano_vm", "--verify-only", product])
                self.command([BIN / "nano_vm", product])


if __name__ == "__main__":
    unittest.main()
