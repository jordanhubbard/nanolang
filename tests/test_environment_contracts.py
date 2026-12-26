"""I preserve my existing environment mutations and getter snapshots across routes."""

import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
SEED = BIN / "nano_virt"
SOURCE = Path(os.environ.get("NANO_ENV_SOURCE_COMPILER", BIN / "nanoc_match_or_source"))
SANITIZERS = ("-fsanitize=address,undefined", "-fno-sanitize-recover=all")
ENV_OUTPUT = (
    r"\A=== Testing std::env ===\n\nTesting getenv:\n  PATH length: [1-9][0-9]*\n\n"
    r"Testing setenv/unsetenv:\n  setenv returned: 0\n  Value: test_value\n"
    r"  unsetenv returned: 0\n\nTesting get_argc/get_argv:\n  argc: 1\n"
    r"  argv\[0\]: [^\n]+\n\nAll tests passed!\n\Z"
)

PRODUCTION = '''extern fn nl_os_setenv(name:string,value:string,overwrite:int)->int
extern fn nl_os_unsetenv(name:string)->int
fn main()->int{
 unsafe {
  assert (== (nl_os_unsetenv "NANOLANG_ENV_CONTRACT") 0)
  assert (== (getenv "NANOLANG_ENV_CONTRACT") "")
  assert (== (nl_os_setenv "NANOLANG_ENV_CONTRACT" "first" 0) 0)
  let retained:string=(getenv "NANOLANG_ENV_CONTRACT")
  assert (== retained "first")
  assert (== (nl_os_setenv "NANOLANG_ENV_CONTRACT" "ignored" 0) 0)
  assert (== (getenv "NANOLANG_ENV_CONTRACT") "first")
  assert (== (nl_os_setenv "NANOLANG_ENV_CONTRACT" "changed" -1) 0)
  assert (== (getenv "NANOLANG_ENV_CONTRACT") "changed")
  assert (== retained "first")
  assert (== (nl_os_unsetenv "NANOLANG_ENV_CONTRACT") 0)
  assert (== retained "first")
  assert (== (getenv "NANOLANG_ENV_CONTRACT") "")
  assert (== (nl_os_setenv "" "bad" 1) -1)
  assert (== (nl_os_setenv "BAD=NAME" "bad" 1) -1)
  assert (== (nl_os_unsetenv "") -1)
  assert (== (nl_os_unsetenv "BAD=NAME") -1)
 }
 return 0
}
shadow main{assert (== (main) 0)}
'''

ORDER = '''extern fn nl_os_setenv(name: string, value: string, overwrite: int) -> int
extern fn nl_os_unsetenv(name: string) -> int

let mut trace: int = 0

fn key_arg() -> string {
    set trace (+ (* trace 10) 1)
    return "NANOLANG_ENV_ORDER"
}
shadow key_arg {
    let old: int = trace
    set trace 0
    assert (== (key_arg) "NANOLANG_ENV_ORDER")
    assert (== trace 1)
    set trace old
}

fn value_arg() -> string {
    set trace (+ (* trace 10) 2)
    return "first"
}
shadow value_arg {
    let old: int = trace
    set trace 0
    assert (== (value_arg) "first")
    assert (== trace 2)
    set trace old
}

fn overwrite_arg() -> int {
    set trace (+ (* trace 10) 3)
    return 1
}
shadow overwrite_arg {
    let old: int = trace
    set trace 0
    assert (== (overwrite_arg) 1)
    assert (== trace 3)
    set trace old
}

fn held(name: string, value: string, overwrite: int) -> int {
    return (+ (str_length name) (+ (str_length value) overwrite))
}
shadow held {
    assert (== (held "aa" "bbb" 7) 12)
}

fn kept(name: string) -> string {
    return (str_concat name "!")
}
shadow kept {
    assert (== (kept "kept") "kept!")
}

fn main() -> int {
    unsafe {
        set trace 0
        assert (== (nl_os_setenv (key_arg) (value_arg) (overwrite_arg)) 0)
        assert (== trace 123)
        assert (== (getenv "NANOLANG_ENV_ORDER") "first")
        assert (== (nl_os_setenv "NANOLANG_ENV_ORDER" "ignored" 4294967296) 0)
        assert (== (getenv "NANOLANG_ENV_ORDER") "first")
        assert (== (nl_os_setenv "NANOLANG_ENV_ORDER" "changed" 4294967297) 0)
        assert (== (getenv "NANOLANG_ENV_ORDER") "changed")
        assert (== (nl_os_unsetenv "NANOLANG_ENV_ORDER") 0)
    }
    let nl_os_setenv: fn(string, string, int) -> int = held
    assert (== (nl_os_setenv "aa" "bbb" 7) 12)
    let getenv: fn(string) -> string = kept
    assert (== (getenv "lexical") "lexical!")
    return 0
}
shadow main {
    let old: int = trace
    assert (== (main) 0)
    set trace old
}
'''

RAW = '''.entry main
.string key "NANOLANG_ENV_RAW_CONTRACT"
.string first "first"
.string second "second"
.import "" "vm_setenv" int string string
.import "" "vm_getenv" string string
.import "" "nl_os_getenv" string string
.import "" "getenv" string string
.import "" "nl_os_unsetenv" int string
.function main 0 2 0 int 1
PUSH_STR key
PUSH_STR first
CALL_EXTERN 0
PUSH_I64 0
I64_EQ
ASSERT
PUSH_STR key
CALL_EXTERN 1
STORE_LOCAL 0
PUSH_STR key
PUSH_STR second
CALL_EXTERN 0
PUSH_I64 0
I64_EQ
ASSERT
PUSH_STR key
CALL_EXTERN 2
PUSH_STR second
STR_EQ
ASSERT
PUSH_STR key
CALL_EXTERN 3
DUP
STORE_LOCAL 1
PUSH_STR second
STR_EQ
ASSERT
PUSH_STR key
CALL_EXTERN 4
PUSH_I64 0
I64_EQ
ASSERT
LOAD_LOCAL 0
PUSH_STR first
STR_EQ
ASSERT
LOAD_LOCAL 1
PUSH_STR second
STR_EQ
ASSERT
PUSH_STR key
CALL_EXTERN 1
STR_LEN
PUSH_I64 0
I64_EQ
ASSERT
PUSH_STR key
CALL_EXTERN 3
STR_LEN
PUSH_I64 0
I64_EQ
ASSERT
PUSH_I64 0
RET
.end
'''


class EnvironmentContracts(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="nano-environment-")
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.module = self.work / "program.nvm"
        self.generated = self.work / "program.c"

    def command(self, *argv, build=False, refusal=None, env=None):
        result = run_captured(argv, cwd=ROOT, text=True, timeout=60, build=build, env=env)
        message = result.stdout + result.stderr
        if refusal is None:
            self.assertEqual(result.returncode, 0, message)
        else:
            self.assertNotEqual(result.returncode, 0, message)
            self.assertRegex(message, refusal)
        return result.stdout

    def emit(self, compiler, source):
        self.command(compiler, source, "--emit-nvm", "-o", self.module, build=True)

    def exercise(self, expected=r"\A\Z"):
        self.command(BIN / "nano_vm", "--verify-only", self.module)
        self.assertRegex(self.command(BIN / "nano_vm", self.module), expected)
        self.command(BIN / "nvm2c", self.module, "-o", self.generated, build=True)
        native = self.work / "native"
        cc = shlex.split(os.environ.get("NANO_NATIVE_TEST_CC", os.environ.get("CC", "cc")))
        export_flags = ("-Wl,--export-dynamic", "-ldl") if sys.platform.startswith("linux") else ()
        for optimization in ("-O0", "-O2"):
            with self.subTest(optimization=optimization):
                self.command(*cc, "-std=c11", optimization, "-Wall", "-Wextra", "-Werror",
                             *SANITIZERS, self.generated, BIN / "nano_aot_runtime.o", "-lm",
                             *native_link_flags(), *export_flags, "-o", native, build=True)
                self.assertRegex(self.command(native), expected)

    def test_original_environment_fixtures(self):
        for name, expected in (("test_env.nano", ENV_OUTPUT),
                               ("test_setenv_shadow.nano", r"\A\Z"),
                               ("test_std_modules_simple.nano", r"\A\Z")):
            source = ROOT / "tests" / name
            before = source.read_bytes()
            for compiler in (SEED, SOURCE):
                with self.subTest(fixture=name, compiler=compiler.name):
                    self.emit(compiler, source)
                    self.exercise(expected)
            self.assertEqual(source.read_bytes(), before)

    def test_production_overwrite_errors_and_snapshots(self):
        source = self.work / "main.nano"
        source.write_text(PRODUCTION)
        direct = self.work / "direct"
        env = os.environ.copy()
        env["NANO_CFLAGS"] = " ".join((env.get("NANO_CFLAGS", ""), *SANITIZERS))
        self.command(BIN / "nanoc_c", source, "-o", direct, build=True, env=env)
        self.assertEqual(self.command(direct), "")
        for compiler in (SEED, SOURCE):
            with self.subTest(compiler=compiler.name):
                self.emit(compiler, source)
                self.exercise()

    def test_source_preserves_argument_order_lexical_calls_and_narrowing(self):
        source = self.work / "order.nano"
        source.write_text(ORDER)
        for compiler in (SEED, SOURCE):
            with self.subTest(compiler=compiler.name):
                self.emit(compiler, source)
                self.exercise()

    def assemble(self, text):
        assembly = self.work / "program.nasm"
        assembly.write_text(text)
        self.command(BIN / "nanoisa", "asm", assembly, "-o", self.module)

    def test_raw_setter_and_getter_identities(self):
        self.assemble(RAW)
        self.exercise()

    def test_source_declared_getenv_keeps_its_import_and_snapshot(self):
        source = self.work / "raw_getter.nano"
        source.write_text("extern fn getenv(name:string)->string\n" + PRODUCTION)
        self.emit(SOURCE, source)
        assembly = self.command(BIN / "nanoisa", "dump", self.module)
        self.assertIn('.import "" "getenv" string string', assembly)
        self.exercise()

    def test_bad_imports_preserve_prior_translation(self):
        cases = (
            ("foreign.so", "nl_os_setenv", "int", "string string int", ""),
            ("", "nl_os_setenv", "int", "string string int", ".import_kind 0 artifact\n"),
            ("", "nl_os_setenv", "bool", "string string int", ""),
            ("", "nl_os_setenv", "int", "string string string", ""),
            ("", "nl_os_setenv", "int", "int string int", ""),
            ("", "nl_os_setenv", "int", "string int int", ""),
            ("", "nl_os_setenv", "int", "string string", ""),
            ("", "nl_os_unsetenv", "int", "int", ""),
            ("foreign.so", "vm_setenv", "int", "string string", ""),
            ("", "vm_setenv", "int", "string int", ""),
            ("foreign.so", "getenv", "string", "string", ""),
            ("", "getenv", "string", "int", ""),
            ("", "nl_os_setenv_other", "int", "string string int", ""),
        )
        prior = b"I retain my previous native translation.\n"
        for namespace, name, result, parameters, kind in cases:
            with self.subTest(namespace=namespace, symbol=name, parameters=parameters, kind=kind):
                operands = "".join("PUSH_STR key\n" if tag == "string" else "PUSH_I64 1\n"
                                   for tag in parameters.split())
                if kind:
                    namespace = "/unused/environment.so"
                self.assemble(f'.entry main\n.string key "test"\n'
                              f'.import "{namespace}" "{name}" {result} {parameters}\n{kind}'
                              f'.function main 0 0 0 int 1\n{operands}'
                              'CALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
                self.command(BIN / "nano_vm", "--verify-only", self.module)
                self.generated.write_bytes(prior)
                self.command(BIN / "nvm2c", self.module, "-o", self.generated,
                             refusal=r"(?i)(exact|unsupported).*ABI|artifact", build=True)
                self.assertEqual(self.generated.read_bytes(), prior)

    def test_bad_source_preserves_prior_output(self):
        source = self.work / "bad.nano"
        prior = b"I retain my previous NanoISA module.\n"
        declaration = "extern fn nl_os_setenv(name:string,value:string,overwrite:int)->int"
        for header, expression, diagnostic in (
            (declaration, '(nl_os_setenv "k" "v")', r"(?i)(arity|argument|parameter)"),
            (declaration, '(nl_os_setenv "k" "v" true)', r"(?i)(type|argument|parameter)"),
            (declaration.replace("overwrite:int", "overwrite:bool"), '(nl_os_setenv "k" "v" true)',
             r"(?i)(host ABI|parameter)"),
            (declaration.replace("->int", "->bool"), '(nl_os_setenv "k" "v" 1)',
             r"(?i)(host ABI|extern result)"),
            ("extern fn getenv(name:int)->string", "(getenv 1)", r"(?i)(type|argument|parameter)"),
            ("extern fn foreign_environment_probe()->int", "(foreign_environment_probe)",
             r"unsupported extern result or symbol foreign_environment_probe"),
        ):
            with self.subTest(header=header, expression=expression):
                source.write_text(f"{header}\nfn main()->int{{unsafe {{{expression}}} return 0}}\n")
                self.module.write_bytes(prior)
                self.command(SOURCE, source, "--emit-nvm", "-o", self.module,
                             refusal=diagnostic, build=True)
                self.assertEqual(self.module.read_bytes(), prior)


if __name__ == "__main__":
    unittest.main()
