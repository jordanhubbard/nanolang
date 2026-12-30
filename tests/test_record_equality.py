"""I refuse record equality before publishing a program (#1705)."""

import os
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
MATCHED_PAYLOADS = (
    (OPERANDS[1], "Some", "volatile"),
    (OPERANDS[2], "Value", "auto"),
)


def run(*command):
    return subprocess.run(command, cwd=ROOT, capture_output=True, timeout=60)


def matched_payload_program(kind, value, variant, expression, in_shadow):
    body = f"""\
    let x: {kind} = {value}
    let y: {kind} = {value}
    match x {{
        {variant}(left) => {{
            match y {{
                {variant}(right) => {{ (println {expression}) }}
            }}
        }}
    }}
"""
    main = f"fn main() -> int {{\n{'' if in_shadow else body}    return 0\n}}\n"
    shadow = f"shadow main {{\n{body if in_shadow else ''}    assert true\n}}\n"
    return f"opaque type {variant}\n" + DECLARATIONS + main + shadow


class RecordEquality(unittest.TestCase):
    def assert_record_refusal(self, source, directory):
        for compiler, output in (
            (BIN / "nanoc_c", directory / "native"),
            (BIN / "nano_virt", directory / "program.nvm"),
            (BIN / "nano", None),
        ):
            with self.subTest(compiler=compiler.name):
                options = []
                if output is not None:
                    output.write_bytes(PRIOR)
                    options = ["-o", output]
                result = run(compiler, source, *options)
                self.assertIn(DIAGNOSTIC, result.stdout + result.stderr)
                self.assertNotEqual(result.returncode, 0)
                if output is not None:
                    self.assertEqual(output.read_bytes(), PRIOR)

    def test_record_operands_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="nano-record-equality-") as directory:
            directory = Path(directory)
            source = directory / "program.nano"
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
                        with self.subTest(kind=kind, expression=expression, shadow=in_shadow):
                            self.assert_record_refusal(source, directory)

    def test_opaque_name_does_not_hide_matched_payloads(self):
        with tempfile.TemporaryDirectory(prefix="nano-opaque-payload-equality-") as directory:
            directory = Path(directory)
            source = directory / "program.nano"
            for (kind, value), variant, _ in MATCHED_PAYLOADS:
                for expression in ("(== left right)", "left != right"):
                    for in_shadow in (False, True):
                        with self.subTest(kind=kind, expression=expression, shadow=in_shadow):
                            source.write_text(matched_payload_program(kind, value, variant, expression, in_shadow))
                            self.assert_record_refusal(source, directory)

    def test_field_equality_and_opaque_null_checks(self):
        with tempfile.TemporaryDirectory(prefix="nano-record-fields-") as directory:
            source = Path(directory) / "program.nano"
            source.write_text("opaque type Some\n" + DECLARATIONS + """\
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


class SelfHostedRecordEquality(unittest.TestCase):
    def test_matched_payloads_are_rejected(self):
        vm = BIN / "nano_vm"
        seed = Path(os.environ.get("NANOLANG_RECORD_EQUALITY_SEED", BIN / "nanoc_seed.nvm"))
        verified = run(vm, "--verify-only", seed)
        self.assertEqual(verified.returncode, 0, verified.stdout + verified.stderr)

        with tempfile.TemporaryDirectory(prefix="nano-payload-equality-") as directory:
            source = Path(directory) / "program.nano"
            output = Path(directory) / "program.nvm"
            compile_source = (vm, seed, "--", source, "--emit-nvm", "-o", output)
            opaque = ROOT / "tests/selfhost/test_opaque_null_argument.nano"
            for command in ((vm, seed, "--", opaque, "--emit-nvm", "-o", output), (vm, output)):
                result = run(*command)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            for (kind, value), variant, field in MATCHED_PAYLOADS:
                expression = f"(== left.{field} right.{field})"
                source.write_text(matched_payload_program(kind, value, variant, expression, False))
                compiled = run(*compile_source)
                self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
                executed = run(vm, output)
                self.assertEqual(executed.returncode, 0, executed.stdout + executed.stderr)
                self.assertEqual(executed.stdout, b"true\n")
                prior = output.read_bytes()

                for expression in ("(== left right)", "left != right"):
                    for in_shadow in (False, True):
                        with self.subTest(kind=kind, expression=expression, shadow=in_shadow):
                            source.write_text(matched_payload_program(kind, value, variant, expression, in_shadow))
                            result = run(*compile_source)
                            self.assertNotEqual(result.returncode, 0)
                            self.assertIn(DIAGNOSTIC, result.stdout + result.stderr)
                            self.assertEqual(output.read_bytes(), prior)
