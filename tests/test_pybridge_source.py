"""I require my original Python bridge fixtures and a live helper on both source routes."""

import base64
import hashlib
import json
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
    "test_pybridge_matplotlib_smoke": "1a67c5d15814831e0d2241c9ea543125277dfb555a2d4e25ee94ea394c74f840",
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
            "PYBRIDGE_LOG": "0",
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

    def assert_png_reply(self, output):
        prefix = b"[pybridge] response: "
        replies = [json.loads(line[len(prefix):]) for line in output.splitlines()
                   if line.startswith(prefix)]
        pngs = [reply["result"]["png"]["__pybridge_binary__"] for reply in replies
                if "png" in reply.get("result", {})]
        self.assertTrue(pngs, "I require an inline PNG from the live helper")
        for png in pngs:
            self.assertTrue(base64.b64decode(png, validate=True).startswith(b"\x89PNG\r\n\x1a\n"))

    def exercise_routes(self, source, request, shadow, *, png=False):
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
                if png:
                    self.assert_png_reply(receipts)
                    self.assert_png_reply(output)

    def test_original_fixtures_start_the_helper(self):
        requests = {
            "test_pybridge_smoke": b'"op":"ping"',
            "test_pybridge_full": b'"op":"call"',
            "test_pybridge_matplotlib_smoke": b'"op":"mpl_render_png"',
        }
        for name, request in requests.items():
            source = ROOT / "tests" / f"{name}.nano"
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), ORIGINAL[name])
            self.exercise_routes(source, request, name, png=name == "test_pybridge_matplotlib_smoke")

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

    def test_owned_png_survives_helper_shutdown(self):
        source = self.work / "owned_png.nano"
        source.write_text(r'''from "modules/pybridge_matplotlib/pybridge_matplotlib.nano" import mpl_init, mpl_render_png, mpl_shutdown
from "modules/std/json/json.nano" import Json, parse, get, as_string, free

fn main() -> int {
    assert (== (mpl_init 0) 1)
    let response: string = (mpl_render_png "{\"x\":[0,1],\"y\":[0,1]}" 1)
    (mpl_shutdown)
    let root: Json = (parse response)
    assert (!= root 0)
    let result: Json = (get root "result")
    assert (!= result 0)
    let png: Json = (get result "png")
    assert (!= png 0)
    let payload: Json = (get png "__pybridge_binary__")
    assert (!= payload 0)
    assert (str_starts_with (as_string payload) "iVBORw0KGgo")
    (free payload)
    (free png)
    (free result)
    (free root)
    return 0
}
shadow main { assert (== (main) 0) }
''')
        self.exercise_routes(source, b'"op":"mpl_render_png"', "main", png=True)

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

        source.write_text('''extern fn nl_pybridge_mpl_render_png(spec_json: string, inline_base64: int) -> string
fn main() -> int {
    unsafe { (nl_pybridge_mpl_render_png "{}" 1) }
    return 0
}
''')
        self.assertIn(b"I require my Python bridge provider for this ABI",
                      self.compile(source, product, "--emit-nvm", status=1))
        self.assertEqual(product.read_bytes(), previous)
        self.command([BIN / "nano_vm", "--verify-only", product])
        self.command([BIN / "nano_vm", product])
