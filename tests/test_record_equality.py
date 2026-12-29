"""I refuse record equality before publishing a program (#1705)."""

from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
DIAGNOSTIC = b"I do not support == or != on structs or tagged unions."
PRIOR = b"I retain my previous output.\x00"
DECLARATIONS = """\
struct Box { default: int }
union Choice { Some { volatile: int } }
union Outcome<T> { Value { auto: T } }
"""
OPERANDS = (
    ("Box", "Box { default: 1 }"),
    ("Choice", "Choice.Some { volatile: 1 }"),
    ("Outcome<int>", "Outcome<int>.Value { auto: 1 }"),
)


def run(*command):
    return subprocess.run(command, cwd=ROOT, capture_output=True, timeout=60)


class RecordEquality(unittest.TestCase):
    def test_record_operands_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="nano-record-equality-") as directory:
            source = Path(directory) / "program.nano"
            for kind, value in OPERANDS:
                bindings = f"let x: {kind} = {value}\nlet y: {kind} = {value}\n"
                for expression in ("(== x y)", "x != y", "(== x 0)", "0 != y"):
                    for in_shadow in (False, True):
                        body = f"{bindings}let compared: bool = {expression}\n"
                        main = "fn main() -> int { return 0 }\n"
                        shadow = "shadow main { assert (== (main) 0) }\n"
                        if in_shadow:
                            shadow = f"shadow main {{\n{body}assert compared\n}}\n"
                        else:
                            main = f"fn main() -> int {{\n{body}return 0\n}}\n"
                        source.write_text(DECLARATIONS + main + shadow)
                        routes = [
                            (BIN / "nanoc_c", Path(directory) / "native"),
                            (BIN / "nano_virt", Path(directory) / "program.nvm"),
                            (BIN / "nano", None),
                        ]
                        for compiler, output in routes:
                            with self.subTest(kind=kind, expression=expression,
                                              shadow=in_shadow, compiler=compiler.name):
                                options = []
                                if output is not None:
                                    output.write_bytes(PRIOR)
                                    options = ["-o", output]
                                result = run(compiler, source, *options)
                                self.assertNotEqual(result.returncode, 0)
                                self.assertIn(DIAGNOSTIC, result.stdout + result.stderr)
                                if output is not None:
                                    self.assertEqual(output.read_bytes(), PRIOR)

    def test_field_equality_and_opaque_null_checks(self):
        with tempfile.TemporaryDirectory(prefix="nano-record-fields-") as directory:
            source = Path(directory) / "program.nano"
            source.write_text(DECLARATIONS + """\
fn main() -> int {
    let x: Box = Box { default: 1 }
    let y: Box = Box { default: 1 }
    assert (== x.default y.default)
    let choice: Choice = Choice.Some { volatile: 2 }
    match choice {
        Some(payload) => { assert (!= payload.volatile x.default) }
    }
    return 0
}
shadow main { assert (== (main) 0) }
""")
            native = Path(directory) / "program"
            module = Path(directory) / "program.nvm"
            opaque = ROOT / "tests/selfhost/test_opaque_null_argument.nano"
            for command in (
                (BIN / "nanoc_c", source, "-o", native),
                (native,),
                (BIN / "nano_virt", source, "-o", module),
                (BIN / "nano_vm", module),
                (BIN / "nano", source),
                (BIN / "nanoc_c", opaque, "-o", native),
                (native,),
            ):
                result = run(*command)
                self.assertEqual(result.returncode, 0, (command, result.stdout, result.stderr))
