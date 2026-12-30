"""I qualify the original std integration shadows and binding controls."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

from tests.native_process import native_compile_timeout, native_link_flags, run_captured


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
VM = BIN / "nano_vm"
DUMP = BIN / "nanoisa"
TRANSLATOR = BIN / "nvm2c"
RUNTIME = BIN / "nano_aot_runtime.o"
PATH_JOIN_FIXTURE = ROOT / "tests/fixtures/std_fs_path_join_shadow.nano"
FS_FIXTURE = "tests/test_std_modules_env_process_fs_binary.nano"
FILES = {
    FS_FIXTURE:
        "5ae66a09a47859adb1ab045ed0b6a4ea06d92ffdbc74b20c362d8be937896997",
    "tests/selfhost/test_std_modules_env_fs_binary.nano":
        "efb8ac712acfb56778af8d4ef11a931ff89461a62e5b73ed57305f3b6c833f1b",
    "tests/test_all_imports.nano":
        "428c92c850f25037d826ccca25a0d735b4a296884f0e1788b07b6d199ac91600",
}
DEPENDENCIES = [ROOT / f"modules/std/{name}.nano" for name in ("env", "fs", "binary", "result")]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(work, phase, argv, *, env=None, timeout=60):
    result = run_captured(argv, cwd=ROOT, text=True, timeout=timeout, env=env)
    (work / f"{phase}.stdout").write_text(result.stdout)
    (work / f"{phase}.stderr").write_text(result.stderr)
    with (work / "commands.jsonl").open("a") as log:
        log.write(json.dumps({"phase": phase, "argv": list(map(str, argv)),
                              "exit": result.returncode}) + "\n")
    return result


class CSeedPathJoinBindings(unittest.TestCase):
    def test_interpreter_keeps_path_join_source_owners(self):
        interpreter = BIN / "nano"
        with tempfile.TemporaryDirectory(prefix="nano-path-join-interpreter-") as directory:
            work = Path(directory)
            # I build the std shared library before loading it in the interpreter.
            self.checked([BIN / "nanoc_c", PATH_JOIN_FIXTURE, "-o", work / "program"])
            interpreted = run_captured([interpreter, PATH_JOIN_FIXTURE], cwd=ROOT, text=True,
                                       env={**os.environ, "NANO_SHADOW_TRACE": "1"}, timeout=60)
            self.assertEqual(interpreted.returncode, 0, interpreted.stdout + interpreted.stderr)
            for shadow in ("path_join", "main"):
                self.assertIn(f'"event":"shadow-complete","name":"{shadow}"', interpreted.stderr)

            invalid = work / "invalid.nano"
            first, rest = PATH_JOIN_FIXTURE.read_text().split("\n", 1)
            invalid.write_text(f"{first}\nextern fn path_join(a: string, b: string) -> string\n{rest}")
            refused = run_captured([interpreter, invalid], cwd=ROOT, text=True, timeout=60)
            self.assertEqual(refused.returncode, 1, refused.stdout + refused.stderr)
            self.assertIn("Extern function 'path_join' cannot be redefined", refused.stderr)

    def test_path_join_bindings_and_prior_output(self):
        fixture = PATH_JOIN_FIXTURE.read_text()
        env = {**os.environ, "NANO_SHADOW_TRACE": "1"}
        with tempfile.TemporaryDirectory(prefix="nano-path-join-") as directory:
            work = Path(directory)
            for compiler, flags, name in (
                (BIN / "nanoc_c", [], "program"),
                (BIN / "nano_virt", ["--emit-nvm"], "program.nvm"),
            ):
                with self.subTest(compiler=compiler.name):
                    output = work / name
                    command = [compiler, PATH_JOIN_FIXTURE, *flags, "-o", output]
                    compiled = run_captured(command, cwd=ROOT, text=True, env=env, timeout=120)
                    self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
                    if flags:
                        for shadow in ("join", "path_join", "main"):
                            self.assertRegex(compiled.stderr, rf"(?m)^I am testing shadow \$shadow_\d+_{shadow}$")
                        self.check_bytecode(output)
                    else:
                        for shadow in ("join", "path_join", "main"):
                            self.assertIn(f'"event":"shadow-complete","name":"{shadow}"', compiled.stderr)
                    executable = [VM, output] if flags else [output]
                    self.checked(executable)
                    previous = output.read_bytes()
                    invalid = work / "invalid.nano"
                    for declaration, diagnostic in (
                        ('extern fn path_join(a: string, b: string) -> int', "exact path_join FFI signature"),
                        ('extern fn path_join(a: int, b: string) -> string', "exact path_join FFI signature"),
                        ('extern fn path_join(a: string) -> string', "exact path_join FFI signature"),
                        ('extern fn path_join(a: string, b: string) -> string', "cannot be redefined"),
                    ):
                        with self.subTest(declaration=declaration):
                            first, rest = fixture.split("\n", 1)
                            invalid.write_text(f"{first}\n{declaration}\n{rest}")
                            refused = run_captured([compiler, invalid, *flags, "-o", output],
                                                   cwd=ROOT, text=True, timeout=120)
                            self.assertEqual(refused.returncode, 1, refused.stdout + refused.stderr)
                            self.assertIn(diagnostic, refused.stderr)
                            self.assertEqual(output.read_bytes(), previous)

                    # I check the artifact's empty right operand through main
                    # and its shadow. The legacy runtime helper adds a slash.
                    probe = work / "artifact.nano"
                    probe.write_text(fixture.replace("    return 0", '''    assert (== (fs.join "a" "") "a")
    return 0'''))
                    self.checked([compiler, probe, *flags, "-o", output])
                    self.checked(executable)

    def checked(self, command):
        result = run_captured(command, cwd=ROOT, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def check_bytecode(self, output):
        self.checked([VM, "--verify-only", output])
        assembly = self.checked([DUMP, "dump", output])
        bodies = dict(re.findall(r"(?ms)^\.function (\S+) [^\n]+\n(.*?)^\.end$", assembly))
        functions = list(bodies)
        for target in ("path_join", "join"):
            self.assertRegex(bodies["main"], rf"(?m)^  CALL {functions.index(target)}$")
        imports = [shlex.split(line) for line in re.findall(r"(?m)^\.import .+$", assembly)]
        path_imports = [(index, entry) for index, entry in enumerate(imports) if entry[2] == "path_join"]
        self.assertEqual(len(path_imports), 1, imports)
        index, entry = path_imports[0]
        self.assertIn(Path(entry[1]).name, {"libstd.so", "libstd.dylib", "libstd.dll"})
        self.assertEqual(entry[3:], ["string", "string", "string"])
        self.assertRegex(assembly, rf"(?m)^\.import_kind {index} artifact$")
        self.assertRegex(bodies["join"], rf"(?m)^  CALL_EXTERN {index}$")


class StdIntegrationShadowBindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        evidence = ROOT / ".test_output/std-integration-shadow-bindings"
        evidence.mkdir(parents=True, exist_ok=True)
        cls.evidence = Path(tempfile.mkdtemp(prefix="replay-", dir=evidence))
        cls.env = {**os.environ, "NANO_VM": str(VM), "NANO_SHADOW_TRACE": "1"}
        supplied = os.environ.get("NANO_STD_SHADOW_PRODUCER")
        cls.producer = Path(supplied).resolve() if supplied else cls.evidence / "nanoc_seed.nvm"
        if not supplied:
            seed = run(cls.evidence, "emit-producer", [BIN / "nano_virt", "src_nano/nanoc_v06.nano",
                       "--emit-nvm", "--strip-debug", "-o", cls.producer],
                       env=cls.env, timeout=1800)
            if seed.returncode:
                raise AssertionError(seed.stdout + seed.stderr)
        verified = run(cls.evidence, "verify-producer", [VM, "--verify-only", cls.producer])
        if verified.returncode:
            raise AssertionError(verified.stdout + verified.stderr)
        paths = [ROOT / path for path in FILES]
        paths.extend([*DEPENDENCIES, cls.producer, VM, DUMP, TRANSLATOR, RUNTIME])
        cls.inputs = {path: digest(path) for path in paths}
        cls.addClassCleanup(cls.verify_inputs)

    @classmethod
    def verify_inputs(cls):
        after = {path: digest(path) for path in cls.inputs}
        for name, values in (("inputs-before", cls.inputs), ("inputs-after", after)):
            (cls.evidence / f"{name}.sha256").write_text(
                "".join(f"{checksum}  {path}\n" for path, checksum in values.items()))
        if cls.inputs != after:
            raise AssertionError("I require unchanged source and provider bytes.")

    def setUp(self):
        self.work = self.evidence / self._testMethodName
        self.work.mkdir()
        self.product = self.work / "program.nvm"

    def record_products(self, *paths):
        (self.work / "products.sha256").write_text(
            "".join(f"{digest(path)}  {path.name}\n" for path in paths))

    def checked(self, phase, argv, *, env=None, timeout=60):
        result = run(self.work, phase, argv, env=env, timeout=timeout)
        self.assertEqual(result.returncode, 0, f"{phase}\n{result.stdout}{result.stderr}")
        return result

    def emit(self, source, product, phase):
        return run(self.work, phase, [VM, self.producer, "--", source, "--emit-nvm", "-o", product],
                   env=self.env, timeout=120)

    def prior_output(self):
        prior = self.work / "prior.nano"
        prior.write_text("fn main() -> int { return 17 }\nshadow main { assert (== (main) 17) }\n")
        control = self.emit(prior, self.product, "emit-prior")
        self.assertEqual(control.returncode, 0, control.stdout + control.stderr)
        self.checked("verify-prior", [VM, "--verify-only", self.product])
        return self.product.read_bytes()

    def refuse(self, source, diagnostic):
        previous = self.prior_output()
        result = self.emit(source, self.product, "refused-source")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertRegex(result.stdout + result.stderr, diagnostic)
        self.assertFalse(self.product.is_symlink())
        self.assertEqual(self.product.read_bytes(), previous)
        self.checked("verify-preserved", [VM, "--verify-only", self.product])
        prior = run(self.work, "run-preserved", [VM, self.product])
        self.assertEqual(prior.returncode, 17, prior.stdout + prior.stderr)
        self.record_products(self.product)

    def original(self, source):
        self.assertEqual(digest(ROOT / source), FILES[source])
        return source

    def qualify_original_integration(self, source):
        emitted = self.execute(source)
        for shadow in ("std_fs_walkdir_glob_normalize", "std_binary_int_and_string", "std_binary_int_array"):
            self.assertIn(f"I am testing shadow {shadow}\n", emitted.stderr)
        native = self.work / "program"
        compiled = self.checked("publish-native", [VM, self.producer, "--", source, "-o", native],
                                env=self.env, timeout=120)
        self.assertIn("I am testing shadow std_binary_int_array\n", compiled.stderr)
        self.assertEqual(self.checked("run-native", [native]).stdout, "")
        self.record_products(ROOT / source, self.product, native)

    def test_original_fs_and_binary_shadows(self):
        source = self.work / Path(FS_FIXTURE).name
        source.write_bytes(subprocess.check_output(
            ["git", "show", f"869f11634fea9a618416a3173e92d36e3a59aad2:{FS_FIXTURE}"], cwd=ROOT))
        self.assertEqual(digest(source), "8554bea37da33a70c9caa108e25926364fcb134737c048e5f9905605f6ceaad9")
        self.qualify_original_integration(source)

    def test_original_selfhost_binary_shadows(self):
        self.qualify_original_integration(self.original("tests/selfhost/test_std_modules_env_fs_binary.nano"))

    def test_legacy_path_join_evaluates_each_path_once(self):
        source = self.work / "paths.nano"
        source.write_text('''let mut order: int = 0
fn next_path(value: string, digit: int) -> string {
    set order (+ (* order 10) digit)
    return value
}
shadow next_path {
    set order 0
    assert (== (next_path "a" 1) "a")
    assert (== order 1)
}
fn main() -> int {
    set order 0
    assert (== (path_join (next_path "a" 1) (next_path "b" 2)) "a/b")
    assert (== order 12)
    assert (== (path_join "" "b") "b")
    assert (== (path_join "a/" "b") "a/b")
    assert (== (path_join "a" "") "a/")
    return 0
}
shadow main { assert (== (main) 0) }
''')
        self.execute(source)
        assembly = self.checked("inspect-builtin", [DUMP, "dump", self.product]).stdout
        self.assertNotIn("CALL_EXTERN", assembly)
        self.assertIn("STR_ENDS_WITH", assembly)
        generated, native = self.work / "paths.c", self.work / "paths"
        self.translate_sanitized(self.product, generated, native)
        self.assertEqual(self.run_sanitized(native).stdout, "")
        self.record_products(self.product, generated, native)

    def test_result_helper_requires_a_result(self):
        source = self.work / "not-result.nano"
        source.write_text('''union Choice { Ok { value: int }, Err { error: string } }
fn main() -> int {
    assert (result_is_ok Choice.Ok { value: 7 })
    return 0
}
''')
        self.refuse(source, "I require one concrete Result for this result helper")

    def test_result_unwrap_checks_variant_before_projection(self):
        source = self.work / "unwrap.nano"
        sentinel = self.work / "allow-ok"
        sentinel.touch()
        source.write_text('''from "modules/std/result.nano" import Result

fn pick(ok: bool) -> Result<int, string> {
    if ok { return Result.Ok { value: 7 } }
    return Result.Err { error: "bad" }
}
shadow pick {
    assert (result_is_ok (pick true))
    assert (result_is_err (pick false))
}
fn main() -> int {
    let ok: bool = (file_exists "sentinel")
    let result: Result<int, string> = (pick ok)
    assert (== (result_unwrap result) 7)
    return 0
}
'''.replace('"sentinel"', json.dumps(str(sentinel))))
        self.execute(source)
        generated, native = self.work / "unwrap.c", self.work / "unwrap"
        self.translate_sanitized(self.product, generated, native)
        self.assertEqual(self.run_sanitized(native).stdout, "")
        sentinel.unlink()
        for mode, command, diagnostic in (
            ("vm", [VM, self.product], "I could not execute the module: Assertion failed"),
            ("native", [native], "I stopped at a native invariant in nl_main"),
        ):
            refused = run(self.work, f"unwrap-err-{mode}", command)
            self.assertNotEqual(refused.returncode, 0, refused.stdout + refused.stderr)
            self.assertIn(diagnostic, refused.stderr)
        self.record_products(source, self.product, generated, native)

    def test_inexact_artifact_declaration_preserves_output(self):
        source = self.work / "wrong-signature.nano"
        source.write_text('''extern fn path_join(a: string, b: string) -> int
fn main() -> int { return 0 }
shadow main { unsafe { assert (== (path_join "a" "b") 0) } }
''')
        self.refuse(source, r"I require the exact artifact result and arity")

    def execute(self, source):
        emitted = self.emit(source, self.product, "emit-source")
        self.assertEqual(emitted.returncode, 0, emitted.stdout + emitted.stderr)
        self.checked("verify-module", [VM, "--verify-only", self.product])
        result = self.checked("run-vm", [VM, self.product])
        self.assertEqual(result.stdout, "")
        return emitted

    def test_local_path_join_alongside_filesystem_artifact(self):
        previous = self.prior_output()
        emitted = self.execute(PATH_JOIN_FIXTURE)
        self.assertNotEqual(self.product.read_bytes(), previous)
        for target in (r"\w+_join", "path_join", "main"):
            self.assertRegex(emitted.stderr, rf"(?m)^I am testing shadow {target}$")
        assembly = self.checked("inspect-bindings", [DUMP, "dump", self.product]).stdout
        functions = re.findall(r"(?m)^\.function (\S+)", assembly)
        self.assertIn("path_join", functions)
        self.assertRegex(assembly, rf"(?m)^  CALL {functions.index('path_join')}$")
        imports = re.findall(r'(?m)^\.import .+$', assembly)
        path_imports = [(index, shlex.split(line)[2:])
                        for index, line in enumerate(imports) if '"path_join"' in line]
        self.assertEqual(len(path_imports), 1, imports)
        index, signature = path_imports[0]
        self.assertEqual(signature, ["path_join", "string", "string", "string"])
        self.assertRegex(assembly, rf"(?m)^\.import_kind {index} artifact$")
        self.assertRegex(assembly, rf"(?m)^  CALL_EXTERN {index}$")
        self.record_products(self.product)

    def test_qualified_calls_keep_their_declarations(self):
        source = self.work / "qualified.nano"
        source.write_text('''module "modules/std/fs.nano" as fs
module "modules/std/binary.nano" as binary

fn join(a: string, b: string) -> string { return (+ a b) }
shadow join { assert (== (join "a" "b") "ab") }
fn decode_int(value: array<u8>) -> int { return (array_length value) }
shadow decode_int {
    let sample: array<u8> = [7]
    assert (== (decode_int sample) 1)
}

fn main() -> int {
    assert (== (join "a" "b") "ab")
    assert (== (fs.join "a" "b") "a/b")
    let bytes: array<u8> = (binary.encode_int (- 0 12))
    assert (> (decode_int bytes) 0)
    match (binary.decode_int bytes) {
        Ok(item) => { assert (== item.value (- 0 12)) }
        Err(item) => { assert false }
    }
    let empty: array<u8> = []
    match (binary.decode_int empty) {
        Ok(item) => { assert false }
        Err(item) => { assert (== item.error "empty") }
    }
    return 0
}
shadow main { assert (== (main) 0) }
''')
        emitted = self.execute(source)
        self.assertRegex(emitted.stderr, r"(?m)^I am testing shadow \w+_join$")
        assembly = self.checked("inspect-bindings", [DUMP, "dump", self.product]).stdout
        imports = re.findall(r'(?m)^\.import .+$', assembly)
        path_imports = [(index, line) for index, line in enumerate(imports) if '"path_join"' in line]
        self.assertEqual(len(path_imports), 1, imports)
        index, declaration = path_imports[0]
        _, library, *signature = shlex.split(declaration)
        self.assertEqual(signature, ["path_join", "string", "string", "string"])
        provider = Path(library)
        self.assertEqual(provider, provider.resolve(strict=True))
        self.assertIn(provider.name, {"libstd.so", "libstd.dylib"})
        (self.work / "filesystem-provider.sha256").write_text(f"{digest(provider)}  {provider}\n")
        self.record_products(self.product)
        self.assertRegex(assembly, rf"(?m)^\.import_kind {index} artifact$")

    def translate_sanitized(self, module, generated, native, *, producer=False):
        timeout = native_compile_timeout() if producer else 120
        self.checked("translate-native", [TRANSLATOR, module, "-o", generated], timeout=timeout)
        compiler = shlex.split(os.environ.get("NANO_NATIVE_TEST_CC", os.environ.get("CC", "cc")))
        flags = ["-O1", "-g"]
        if producer:
            # I use sanitizer callbacks to keep the generated compiler within the host build budget.
            version = self.checked("identify-cc", [*compiler, "--version"]).stdout
            outline = ("-fsanitize-address-outline-instrumentation" if "clang" in version else
                       "--param=asan-instrumentation-with-call-threshold=0")
            flags = ["-O0", "-g0", outline]
        self.checked("link-sanitized", [*compiler, "-std=c11", *flags, "-Wall", "-Wextra", "-Werror",
                     "-fsanitize=address,undefined", "-fno-sanitize-recover=all", generated, RUNTIME,
                     "-lm", *native_link_flags(), *(["-Wl,--export-dynamic", "-ldl"]
                     if sys.platform.startswith("linux") else []), "-o", native], timeout=timeout)

    def run_sanitized(self, native, *args, vm="/absent"):
        return self.checked("run-sanitized", [native, *args], env={**os.environ, "NANO_VM": str(vm),
                            "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                            "UBSAN_OPTIONS": "halt_on_error=1"})

    def test_original_all_imports_vm_and_sanitized_native(self):
        emitted = self.execute(self.original("tests/test_all_imports.nano"))
        for target in ("set_env", "walkdir", "normalize"):
            self.assertRegex(emitted.stderr, rf"(?m)^I am testing shadow \w+_{re.escape(target)}$")
        self.assertIn("I am testing shadow main\n", emitted.stderr)
        generated, native = self.work / "program.c", self.work / "program"
        self.translate_sanitized(self.product, generated, native)
        result = self.run_sanitized(native)
        self.assertEqual(result.stdout + result.stderr, "")
        self.record_products(self.product, generated, native)

    def bound_copy(self, fixture):
        source = (ROOT / self.original(fixture)).read_text()
        original_fs_import = 'from "modules/std/fs.nano" import walkdir, glob, normalize\n'
        source = source.replace(original_fs_import, original_fs_import.rstrip() + ", path_join\n")
        helpers = ['from "modules/std/result.nano" import Result\n']
        for suffix, kind, example, default, ok_check, err_check in (
            ("int", "int", "12", "0", "(unwrap_int ok) 12", "(unwrap_int err) 0"),
            ("string", "string", '"hello"', '""', '(unwrap_string ok) "hello"', '(unwrap_string err) ""'),
            ("ints", "array<int>", "[12]", "[]", "(at (unwrap_ints ok) 0) 12",
             "(array_length (unwrap_ints err)) 0"),
        ):
            helpers.append(f"""
fn is_ok_{suffix}(result: Result<{kind}, string>) -> bool {{
    return match result {{
        Ok(item) => true
        Err(item) => false
    }}
}}

shadow is_ok_{suffix} {{
    let ok: Result<{kind}, string> = Result.Ok {{ value: {example} }}
    let err: Result<{kind}, string> = Result.Err {{ error: "error" }}
    assert (is_ok_{suffix} ok)
    assert (not (is_ok_{suffix} err))
}}

fn unwrap_{suffix}(result: Result<{kind}, string>) -> {kind} {{
    return match result {{
        Ok(item) => item.value
        Err(item) => {default}
    }}
}}

shadow unwrap_{suffix} {{
    let ok: Result<{kind}, string> = Result.Ok {{ value: {example} }}
    let err: Result<{kind}, string> = Result.Err {{ error: "error" }}
    assert (== {ok_check})
    assert (== {err_check})
}}
""")
        for old, new in {
            "(result_is_ok ri)": "(is_ok_int ri)",
            "(result_is_ok rs)": "(is_ok_string rs)",
            "(result_is_ok ra)": "(is_ok_ints ra)",
            "(result_is_err rs_trunc)": "(not (is_ok_string rs_trunc))",
            "(result_unwrap ri)": "(unwrap_int ri)",
            "(result_unwrap rs)": "(unwrap_string rs)",
            "(result_unwrap ra)": "(unwrap_ints ra)",
        }.items():
            self.assertEqual(source.count(old), 1)
            source = source.replace(old, new)
        copy = self.work / Path(fixture).name
        copy.write_text(source.replace("\nfn array_contains_string", "\n" + "".join(helpers)
                                       + "\nfn array_contains_string", 1))
        return copy

    def qualify_bound_shadows(self, fixture):
        source = self.bound_copy(fixture)
        shadow = self.work / "shadows.nvm"
        wrapper = self.work / "capture-vm"
        wrapper.write_text(f"""#!{sys.executable}
import os
import shutil
import sys

if len(sys.argv) != 3 or sys.argv[1] != "--check-shadows":
    sys.exit("I require the selected shadow invocation.")
shutil.copyfile(sys.argv[2], {str(shadow)!r})
os.execv({str(VM)!r}, [{str(VM)!r}, *sys.argv[1:]])
""")
        wrapper.chmod(0o700)
        emitted = run(self.work, "emit-and-capture", [VM, self.producer, "--", source,
                      "--emit-nvm", "-o", self.product], env={**self.env, "NANO_VM": str(wrapper)},
                      timeout=120)
        self.assertEqual(emitted.returncode, 0, emitted.stdout + emitted.stderr)
        for target in ("std_env_get_set_unset", "std_fs_walkdir_glob_normalize",
                       "std_binary_int_and_string", "std_binary_int_array"):
            self.assertIn(f"I am testing shadow {target}\n", emitted.stderr)
        self.checked("verify-shadow", [VM, "--verify-only", shadow])
        self.checked("run-shadow-vm", [VM, "--check-shadows", shadow])
        before = shadow.read_bytes()
        generated, native = self.work / "shadows.c", self.work / "shadows"
        generated.write_bytes(b"int main(void) { return 17; }\n")
        previous = generated.read_bytes()
        if os.environ.get("NANO_STD_SHADOW_BASELINE") == "1":
            result = run(self.work, "refused-native", [TRANSLATOR, shadow, "-o", generated])
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("I cannot join proved finite storage with unproved payload provenance",
                          result.stderr)
            self.assertEqual(generated.read_bytes(), previous)
            self.record_products(source, shadow, generated)
            return
        self.translate_sanitized(shadow, generated, native)
        result = self.run_sanitized(native)
        self.assertEqual(result.stdout + result.stderr, "")
        self.assertEqual(shadow.read_bytes(), before)
        self.record_products(source, self.product, shadow, generated, native)

    def test_bound_selfhost_shadows(self):
        self.qualify_bound_shadows("tests/selfhost/test_std_modules_env_fs_binary.nano")

    def test_bound_fs_shadows(self):
        self.qualify_bound_shadows("tests/test_std_modules_env_process_fs_binary.nano")


    def test_verified_producer_sanitized_native(self):
        generated, native = self.work / "producer.c", self.work / "producer"
        self.translate_sanitized(self.producer, generated, native, producer=True)
        self.run_sanitized(native, "examples/language/nl_hello.nano", "--emit-nvm",
                           "-o", self.product, vm=VM)
        self.checked("verify-produced-module", [VM, "--verify-only", self.product])
        result = self.checked("run-produced-module", [VM, self.product])
        self.assertEqual(result.stdout, "Hello from NanoLang!\n")
        self.record_products(self.producer, generated, native, self.product)
