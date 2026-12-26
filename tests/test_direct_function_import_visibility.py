"""I retain ordinary function visibility across direct imports."""
import os
from pathlib import Path
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
SOURCE = Path(os.environ.get("NANO_FUNCTION_VISIBILITY_COMPILER",
                             BIN / "nanoc_match_or_source")).resolve()
ROUTES = (
    ("C native", BIN / "nanoc_c", ()),
    ("NanoVirt", BIN / "nano_virt", ("--emit-nvm",)),
    ("source native", SOURCE, ()),
    ("source NanoISA", SOURCE, ("--emit-nvm",)),
)

FUNCTIONS = """\
fn hidden() -> int { return 7 }
shadow hidden { assert (== (hidden) 7) }
pub fn visible() -> int { return (+ (hidden) 34) }
shadow visible { assert (== (visible) 41) }
pub pure fn pure_value() -> int { return 41 }
shadow pure_value { assert (== (pure_value) 41) }
"""


class DirectFunctionImportVisibility(unittest.TestCase):
    def build(self, compiler, flags, source, output):
        return run_captured([compiler, source, *flags, "-o", output], cwd=ROOT,
                            text=True, timeout=60, build=True)

    def assert_runs(self, flags, output, expected):
        command = [BIN / "nano_vm", output] if flags else [output]
        result = run_captured(command, cwd=ROOT, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, expected)

    def test_declared_dependency_visibility_and_prior_output(self):
        cases = (
            ('module "library.nano" as lib', "", "visible", "lib.{}"),
            ('from "library.nano" import {} as selected', "module consuming_owner\n",
             "pure_value", "selected"),
            ('from "library.nano" import {}', "module consuming_owner\n", "visible", "{}"),
        )
        for route, compiler, flags in ROUTES:
            for imported, header, public, call in cases:
                with self.subTest(route=route, imported=imported), tempfile.TemporaryDirectory() as tmp:
                    work = Path(tmp)
                    (work / "library.nano").write_text("module defining_owner\n" + FUNCTIONS)
                    source, output = work / "main.nano", work / "product"
                    source.write_text(
                        f"{header}{imported.format(public)}\n"
                        "fn local_value() -> int { return 1 }\n"
                        "shadow local_value { assert (== (local_value) 1) }\n"
                        f"fn main() -> int {{ (println (+ ({call.format(public)}) (local_value))) return 0 }}\n"
                    )
                    result = self.build(compiler, flags, source, output)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assert_runs(flags, output, "42\n")
                    previous = output.read_bytes()

                    private_call = call.format("hidden")
                    source.write_text(f"{header}{imported.format('hidden')}\n"
                                      f"fn main() -> int {{ return ({private_call}) }}\n")
                    result = self.build(compiler, flags, source, output)
                    diagnostic = result.stdout + result.stderr
                    self.assertNotEqual(result.returncode, 0, diagnostic)
                    if compiler != SOURCE:
                        self.assertIn("E009 PRIVATE ACCESS", diagnostic)
                    elif "." in private_call:
                        self.assertIn(f"I cannot resolve a qualified function in this module: {private_call}",
                                      diagnostic)
                    else:
                        self.assertIn(f"undefined function {private_call}", diagnostic)
                    self.assertEqual(output.read_bytes(), previous)

    def test_legacy_undeclared_dependency_retains_private_functions(self):
        for route, compiler, flags in ROUTES:
            with self.subTest(route=route), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                (work / "library.nano").write_text(FUNCTIONS)
                source, output = work / "main.nano", work / "product"
                source.write_text('import "library.nano"\nfn main() -> int { (println (hidden)) return 0 }\n')
                result = self.build(compiler, flags, source, output)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assert_runs(flags, output, "7\n")


if __name__ == "__main__":
    unittest.main()
