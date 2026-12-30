"""I qualify the original readline history fixture through my source driver."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
FIXTURE = ROOT / "tests/test_repl_history.nano"
EXPECTED = b"REPL history unit tests PASSED\n"


class ReadlineHistorySource(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.compiler = shlex.split(os.environ.get(
            "NANO_READLINE_COMPILER", str(BIN / "nanoc_stage2")))
        self.env = {**os.environ, "NANO_SHADOW_TRACE": "1",
                    "NANO_SHADOW_TIMEOUT_SECONDS": "120"}

    def command(self, argv, timeout=60, *, exit_code=0):
        result = run_captured(argv, cwd=ROOT, env=self.env, timeout=timeout,
                              stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode, exit_code, result.stdout.decode(errors="replace"))
        return result.stdout

    def test_original_history(self):
        self.assertEqual(hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                         "1a0089f20ea2304c30a56fec0d1eb1ad50a699596d9c225a0d35612bf7b257ef")
        for flags, command, name in (
            (["--emit-nvm"], [BIN / "nano_vm"], "history.nvm"),
            ([], [], "history"),
        ):
            with self.subTest(product=name):
                product = self.work / name
                log = self.command([*self.compiler, FIXTURE, *flags, "-o", product], 120)
                for shadow in ("rl_hit_eof", "rl_add_history", "rl_clear_history",
                               "rl_history_length", "rl_initialize", "rl_cleanup",
                               "rl_read_history", "rl_stifle_history"):
                    self.assertRegex(log, rb"(?m)^I am testing shadow __nano_module_\d+_"
                                     + shadow.encode() + rb"$")
                for shadow in ("get_history_path", "save_session", "load_session_content",
                               "test_history_ops", "main"):
                    self.assertIn(f"I am testing shadow {shadow}\n".encode(), log)
                if flags:
                    self.command([*command, "--verify-only", product])
                self.assertEqual(self.command([*command, product]), EXPECTED)

    def test_history_file_round_trip(self):
        original = self.work / "original.history"
        written = self.work / "written.history"
        original.write_text("first command\nsecond command\n")
        source = self.work / "round-trip.nano"
        source.write_text(f"""from "modules/readline/readline.nano" import rl_read_history, rl_write_history, rl_stifle_history
fn main() -> int {{
    (rl_stifle_history 1)
    assert (== (rl_read_history {json.dumps(str(original))}) 0)
    assert (== (rl_write_history {json.dumps(str(written))}) 0)
    return 0
}}
""")
        for flags, launcher, name in (
            (["--emit-nvm"], [BIN / "nano_vm"], "round-trip.nvm"),
            ([], [], "round-trip"),
        ):
            with self.subTest(product=name):
                product = self.work / name
                self.command([*self.compiler, source, *flags, "-o", product], 120)
                if flags:
                    self.command([*launcher, "--verify-only", product])
                self.command([*launcher, product])
                self.assertEqual(written.read_text(), "second command\n")
                written.unlink()

    def test_unsupported_history_preserves_verified_output(self):
        source = self.work / "modules/readline/readline.nano"
        source.parent.mkdir(parents=True)
        product = self.work / "prior.nvm"
        source.write_text("fn main() -> int { return 0 }\n")
        command = [*self.compiler, source, "--emit-nvm", "-o", product]
        self.command(command, 120)
        previous = product.read_bytes()
        for name, param, result, value, diagnostic in (
            ("rl_stifle_history_wrapper", "int", "void", "10",
             b"I require my readline provider for this ABI"),
            ("rl_stifle_history_wrapper", "int", "int", "10",
             b"I require the exact artifact result and arity"),
            ("rl_read_history_wrapper", "int", "int", "10",
             b"I require exact operands for this artifact call"),
            ("rl_append_history_wrapper", "string", "int", '""',
             b"unsupported extern result or symbol rl_append_history_wrapper"),
        ):
            with self.subTest(name=name, param=param, result=result):
                source.write_text(f"""extern fn {name}(value: {param}) -> {result}
fn main() -> int {{
    unsafe {{ ({name} {value}) }}
    return 0
}}
""")
                self.assertIn(diagnostic, self.command(command, 120, exit_code=1))
                self.assertEqual(product.read_bytes(), previous)
                self.command([BIN / "nano_vm", "--verify-only", product])
                self.command([BIN / "nano_vm", product])

        source.write_text('''from "modules/readline/readline.nano" import rl_hit_eof
fn main() -> int {
    assert (not (rl_hit_eof))
    return 0
}
''')
        self.assertIn(b"unsupported extern result or symbol rl_hit_eof_wrapper",
                      self.command(command, 120, exit_code=1))
        self.assertEqual(product.read_bytes(), previous)
        self.command([BIN / "nano_vm", "--verify-only", product])


if __name__ == "__main__":
    unittest.main()
