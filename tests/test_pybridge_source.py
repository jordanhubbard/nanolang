"""I require my original Python bridge fixtures and a live helper on both source routes."""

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
ORIGINAL = {
    "test_pybridge_smoke": "984c97ab152d358edb7e073861a9b6d851b084e859e2c201774d116ebbba953e",
    "test_pybridge_full": "26f3a989ab5423b57febb71bef1aef84e1d478f9d97f5e63433d931a45894f12",
}


class PythonBridgeSource(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.compiler = shlex.split(os.environ.get("NANO_PYBRIDGE_COMPILER", str(BIN / "nanoc_stage2")))
        self.env = {
            **os.environ,
            "NANOLANG_PYBRIDGE_HELPER": str(ROOT / "tools/nanolang_pybridge.py"),
            "NANOLANG_PYBRIDGE_PYTHON": sys.executable,
            "NANOLANG_PYBRIDGE_LOG": "1",
            "NANO_SHADOW_TRACE": "1",
            "NANO_SHADOW_TIMEOUT_SECONDS": "120",
        }

    def command(self, argv, timeout=60, *, status=0):
        result = run_captured(argv, cwd=ROOT, env=self.env, timeout=timeout,
                              stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode, status, result.stdout.decode(errors="replace"))
        return result.stdout

    def compile(self, source, output, *flags, status=0):
        return self.command([*self.compiler, source, *flags, "-o", output], 120, status=status)

    def exercise_routes(self, source, request, shadow):
        for mode in ("vm", "native"):
            with self.subTest(source=source.name, route=mode):
                product = self.work / mode
                options = ["--emit-nvm"] if mode == "vm" else []
                receipts = self.compile(source, product, *options)
                self.assertIn(f"I am testing shadow {shadow}\n".encode(), receipts)
                self.assertIn(request, receipts)
                if mode == "vm":
                    self.command([BIN / "nano_vm", "--verify-only", product])
                    output = self.command([BIN / "nano_vm", product])
                else:
                    output = self.command([product])
                self.assertIn(request, output)

    def test_original_fixtures_start_the_helper(self):
        for name, digest in ORIGINAL.items():
            source = ROOT / "tests" / f"{name}.nano"
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
            request = b'"op":"call"' if name == "test_pybridge_full" else b'"op":"ping"'
            self.exercise_routes(source, request, name)

    def test_owned_responses_survive_helper_shutdown(self):
        source = self.work / "snapshot.nano"
        source.write_text(r'''from "modules/pybridge/pybridge.nano" import pybridge_init, pybridge_import, pybridge_call, pybridge_get, pybridge_shutdown
from "modules/std/json/json.nano" import Json, parse, get, as_float, free

fn main() -> int {
    let requirements: array<string> = []
    assert (pybridge_init requirements false)
    let module_handle: int = (pybridge_import "math")
    assert (> module_handle 0)
    let response: string = (pybridge_call module_handle "sqrt" "[9]" "{}")
    let attribute: string = (pybridge_get module_handle "pi")
    (pybridge_shutdown)

    let root: Json = (parse response)
    let result: Json = (get root "result")
    let value: Json = (get result "value")
    assert (== (as_float value) 3.0)
    (free value)
    (free result)
    (free root)
    assert (>= (str_index_of attribute "3.14159") 0)
    return 0
}
shadow main { assert (== (main) 0) }
''')
        self.exercise_routes(source, b'"op":"getattr"', "main")

    def test_wrong_provider_and_signature_preserve_verified_module(self):
        source = self.work / "pybridge.nano"
        product = self.work / "prior.nvm"
        source.write_text("fn main() -> int { return 0 }\n")
        self.compile(source, product, "--emit-nvm")
        previous = product.read_bytes()
        for result, diagnostic in (
            ("int", b"I require my Python bridge provider for this ABI"),
            ("bool", b"I require the exact artifact result and arity"),
        ):
            with self.subTest(result=result):
                source.write_text(f'''extern fn nl_pybridge_init(requirements: string, privileged: int) -> {result}
fn main() -> int {{
    unsafe {{ (nl_pybridge_init "[]" 0) }}
    return 0
}}
''')
                self.assertIn(diagnostic, self.compile(source, product, "--emit-nvm", status=1))
                self.assertEqual(product.read_bytes(), previous)
                self.command([BIN / "nano_vm", "--verify-only", product])
                self.command([BIN / "nano_vm", product])
