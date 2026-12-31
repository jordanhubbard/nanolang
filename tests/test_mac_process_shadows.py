"""I qualify the unchanged Source 869 MAC and launcher cases and my process ABI."""

import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
FIXTURES = {
    "test_mac_exec_once_vm": (
        "f478d7a05e765ece446002b62f41cd19281f19f8",
        b"mac exec_command runs exactly once (portable)\n",
    ),
    "test_mac_exec_once": (
        "93523e02196c8f442d6bc69b63695969df765852",
        b"mac exec_command runs exactly once\n",
    ),
}
PROCESS_SHADOWS = ("run", "exec", "spawn", "is_running", "wait", "kill_group",
                   "spawn_with_pipes", "fd_read_available", "fd_close")


class MacProcessShadows(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.compiler = shlex.split(os.environ.get("NANO_MAC_COMPILER", str(BIN / "nanoc_stage2")))
        self.env = {**os.environ, "NANO_SHADOW_TRACE": "1", "NANO_SHADOW_TIMEOUT_SECONDS": "120"}

    def command(self, command, seconds, *, refused=False):
        run = run_captured(command, cwd=ROOT, env=self.env, timeout=seconds,
                           stderr=subprocess.STDOUT)
        output = run.stdout
        if refused:
            self.assertEqual(run.returncode, 1, output.decode(errors="replace"))
        else:
            self.assertEqual(run.returncode, 0, output.decode(errors="replace"))
        return output

    def compile(self, source, output, *flags, refused=False):
        return self.command([*self.compiler, source, *flags, "-o", output], 120, refused=refused)

    def test_original_fixtures(self):
        for name, (blob, expected) in FIXTURES.items():
            source = ROOT / "tests/unit" / (name + ".nano")
            self.assertEqual(subprocess.check_output(["git", "hash-object", source]).decode().strip(), blob)
            for mode, flags, launcher in (
                ("nvm", ("--emit-nvm",), [BIN / "nano_vm"]),
                ("native", (), []),
            ):
                with self.subTest(fixture=name, mode=mode):
                    output = self.work / f"{name}.{mode}"
                    log = self.compile(source, output, *flags)
                    for dependency in (*PROCESS_SHADOWS, "exec_command"):
                        self.assertRegex(log, rb"(?m)^I am testing shadow __nano_module_\d+_"
                                         + dependency.encode() + rb"$")
                    for root in ("exec_is_live", "side_effect_runs_once", "failure_status_preserved",
                                 "offline_command_is_clean"):
                        self.assertIn(f"I am testing shadow {root}\n".encode(), log)
                    if name == "test_mac_exec_once":
                        self.assertIn(b"I am testing shadow counter_lines\n", log)
                    if launcher:
                        self.command([*launcher, "--verify-only", output], 60)
                    self.assertEqual(self.command([*launcher, output], 60), expected)

    def test_raw_shell_status_and_capture(self):
        shell = self.work / "shell.nano"
        shell.write_text('''extern fn nl_os_system(command: string) -> int
fn main() -> int {
    unsafe {
        assert (== (nl_os_system "exit 7") 1792)
        assert (== (nl_os_system "kill -TERM $$") 15)
    }
    return 0
}
shadow main { assert (== (main) 0) }
''')
        for source in (shell, ROOT / "tests/test_process.nano"):
            with self.subTest(source=source.name):
                module, translated, native = (self.work / name for name in ("test.nvm", "test.c", "test"))
                self.compile(source, module, "--emit-nvm")
                self.command([BIN / "nano_vm", "--verify-only", module], 60)
                expected = self.command([BIN / "nano_vm", module], 60)
                if source == shell:
                    self.assertEqual(expected, b"")
                else:
                    self.assertIn(b"  Stdout: hello world\n", expected)
                    self.assertIn(b"All tests passed!\n", expected)
                self.command([BIN / "nvm2c", module, "-o", translated], 120)
                cc = shlex.split(os.environ.get("CC", "clang"))
                self.command([*cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror",
                              "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                              translated, BIN / "nano_aot_runtime.o", "-lm", "-ldl", "-o", native], 120)
                self.assertEqual(self.command([native], 60), expected)

    def test_original_launcher(self):
        source = self.work / "test_launcher_capture.nano"
        source.write_bytes(subprocess.check_output([
            "git", "show",
            "869f11634fea9a618416a3173e92d36e3a59aad2:tests/unit/test_launcher_capture.nano",
        ], cwd=ROOT))
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                         "2b8d2a5a2cc138d2c4d4c42b466d4bbe59ac67379622de823be10e2bf5d19280")
        for mode, flags, launcher in (
            ("nvm", ("--emit-nvm",), [BIN / "nano_vm"]),
            ("native", (), []),
        ):
            with self.subTest(mode=mode):
                output = self.work / f"launcher.{mode}"
                log = self.compile(source, output, *flags)
                for dependency in PROCESS_SHADOWS:
                    self.assertRegex(log, rb"(?m)^I am testing shadow __nano_module_\d+_"
                                     + dependency.encode() + rb"$")
                for root in ("exit_status_survives_polling", "poll_captured_child",
                             "kill_captures_and_reaps", "kill_escalates_to_sigkill",
                             "kill_stops_descendant", "drain_large_burst",
                             "tail_keeps_diagnostic", "main"):
                    self.assertIn(f"I am testing shadow {root}\n".encode(), log)
                if launcher:
                    self.command([*launcher, "--verify-only", output], 60)
                self.assertEqual(self.command([*launcher, output], 60), b"launcher capture OK\n")

    def test_unsupported_selected_host_preserves_verified_output(self):
        source = self.work / "refusal.nano"
        module = self.work / "prior.nvm"
        source.write_text("fn main() -> int { return 0 }\n")
        self.compile(source, module, "--emit-nvm")
        prior = module.read_bytes()
        for symbol, parameter, result, argument, diagnostic in (
            ("nl_os_system", "string", "float", '"true"', b"unsupported extern result"),
            ("nl_os_system", "int", "int", "7", b"extern parameter does not match my host ABI"),
            ("foreign_process_probe", "string", "int", '"true"', b"unsupported extern result or symbol"),
            ("nl_os_process_spawn", "string", "int", '"true"', b"I require my std/process provider"),
        ):
            with self.subTest(symbol=symbol, parameter=parameter, result=result):
                selected = source
                if symbol == "nl_os_process_spawn":
                    selected = self.work / "lookalike/modules/std/process.nano"
                    selected.parent.mkdir(parents=True)
                selected.write_text(f"""extern fn {symbol}(value: {parameter}) -> {result}
fn probe() -> int {{ unsafe {{ ({symbol} {argument}) }} return 0 }}
shadow probe {{ assert (== (probe) 0) }}
fn main() -> int {{ return 0 }}
""")
                log = self.compile(selected, module, "--emit-nvm", refused=True)
                self.assertIn(b"I cannot lower shadow probe", log)
                self.assertIn(diagnostic, log)
                self.assertEqual(module.read_bytes(), prior)
                self.command([BIN / "nano_vm", "--verify-only", module], 60)
                self.command([BIN / "nano_vm", module], 60)

        source.write_text('''extern fn nl_os_process_spawn(command: string) -> int
fn main() -> int { unsafe { return (nl_os_process_spawn "true") } }
''')
        log = self.compile(source, module, "--emit-nvm", refused=True)
        self.assertIn(b"I require my std/process provider for this ABI", log)
        self.assertEqual(module.read_bytes(), prior)

        source.write_text('''extern fn nl_os_process_wait(pid: int) -> string
fn main() -> int { unsafe { (nl_os_process_wait 1) } return 0 }
''')
        log = self.compile(source, module, "--emit-nvm", refused=True)
        self.assertIn(b"I require the exact artifact result and arity", log)
        self.assertEqual(module.read_bytes(), prior)

        source.write_text('''module "modules/std/process.nano" as process
fn main() -> int {
    let status: int = (process.fd_close (- 0 1))
    return status
}
''')
        log = self.compile(source, module, "--emit-nvm", refused=True)
        self.assertIn(b"unsupported extern result or symbol nl_os_fd_close", log)
        self.assertEqual(module.read_bytes(), prior)
        self.command([BIN / "nano_vm", "--verify-only", module], 60)
        self.command([BIN / "nano_vm", module], 60)


if __name__ == "__main__":
    unittest.main()
