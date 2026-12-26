"""I select the legacy Forth demo or REPL from stdin with no arguments (#1843)."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

if os.name == "posix":
    import pty
    import select
    import time


ROOT = Path(__file__).resolve().parents[1]
PROMPT = b"forth> "


@unittest.skipUnless(os.name == "posix", "I exercise a POSIX terminal")
class ForthInterpreterTerminal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        module = Path(work.name) / "forth.nvm"
        cls.env = os.environ.copy()
        for flag in ("FORTH_FILE", "FORTH_INTERACTIVE", "FORTH_RAW_IO"):
            cls.env.pop(flag, None)
        cls.env.update(NANO_MODULE_PATH=str(ROOT / "modules"), TERM="dumb")
        vm = ROOT / "bin/nano_vm"
        for command in (
            [ROOT / "bin/nano_virt", ROOT / "examples/language/nl_forth_interpreter.nano",
             "--emit-nvm", "-o", module],
            [vm, "--verify-only", module],
        ):
            result = subprocess.run(command, cwd=ROOT, env=cls.env, capture_output=True,
                                    text=True, timeout=120)
            if result.returncode != 0:
                raise AssertionError(result.stdout + result.stderr)
        cls.command = [vm, module]

    def test_no_arguments_with_redirected_stdin_runs_demo(self):
        result = subprocess.run(self.command, cwd=ROOT, env=self.env,
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(b"=== Forth 83 Demo ===", result.stdout)
        self.assertIn(b"=== Demo complete. Stack empty. ===", result.stdout)
        self.assertNotIn(PROMPT, result.stdout)

    def read_prompt(self, output):
        data = bytearray()
        deadline = time.monotonic() + 10
        while PROMPT not in data:
            remaining = deadline - time.monotonic()
            self.assertGreater(remaining, 0, bytes(data))
            self.assertTrue(select.select([output], [], [], remaining)[0], bytes(data))
            chunk = os.read(output.fileno(), 4096)
            self.assertTrue(chunk, bytes(data))
            data.extend(chunk)
        return bytes(data)

    def test_no_arguments_with_pty_stdin_runs_repl(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        with subprocess.Popen(self.command, cwd=ROOT, env=self.env, stdin=slave,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            try:
                banner = self.read_prompt(process.stdout)
                self.assertIn(b"FIG Forth 83 -- NanoLang interpreter", banner)
                self.assertNotIn(b"=== Forth 83 Demo ===", banner)
                os.write(master, b"2 3 + . cr\n")
                self.assertIn(b"5 \n", self.read_prompt(process.stdout))
                os.write(master, b"bye\n")
                output, _ = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, output)
            finally:
                if process.poll() is None:
                    process.kill()


if __name__ == "__main__":
    unittest.main()
