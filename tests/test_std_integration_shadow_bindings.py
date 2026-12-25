"""I retain the two original std integration shadow refusals and binding controls."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
VM = BIN / "nano_vm"
DUMP = BIN / "nanoisa"
TRANSLATOR = BIN / "nvm2c"
RUNTIME = BIN / "nano_aot_runtime.o"
FILES = {
    "tests/test_std_modules_env_process_fs_binary.nano":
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
        self.record_products(self.product)

    def original(self, source):
        self.assertEqual(digest(ROOT / source), FILES[source])
        return source

    def test_original_fs_artifact_refusal(self):
        self.refuse(self.original("tests/test_std_modules_env_process_fs_binary.nano"),
                    r"(?m)^I cannot lower the selected shadows: I cannot lower shadow "
                    r"std_fs_walkdir_glob_normalize at merged line \d+: "
                    r"I require a bound declaration for this artifact call$")

    def test_original_selfhost_result_refusal(self):
        self.refuse(self.original("tests/selfhost/test_std_modules_env_fs_binary.nano"),
                    r"(?m)^I cannot lower the selected shadows: I cannot lower shadow "
                    r"std_binary_int_and_string at merged line \d+: undefined function result_is_ok$")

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
        source = self.work / "source.nano"
        source.write_text('''module "modules/std/fs.nano" as fs
fn path_join(a: string, b: string) -> string { return (+ a b) }
shadow path_join { assert (== (path_join "a" "b") "ab") }
fn main() -> int {
    assert (== (path_join "a" "b") "ab")
    assert (== (fs.join "a" "b") "a/b")
    return 0
}
shadow main { assert (== (main) 0) }
''')
        previous = self.prior_output()
        emitted = self.execute(source)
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

    def test_original_all_imports_vm_and_sanitized_native(self):
        emitted = self.execute(self.original("tests/test_all_imports.nano"))
        for target in ("set_env", "walkdir", "normalize"):
            self.assertRegex(emitted.stderr, rf"(?m)^I am testing shadow \w+_{re.escape(target)}$")
        self.assertIn("I am testing shadow main\n", emitted.stderr)
        generated, native = self.work / "program.c", self.work / "program"
        self.checked("translate-native", [TRANSLATOR, self.product, "-o", generated])
        compiler = shlex.split(os.environ.get("NANO_NATIVE_TEST_CC", os.environ.get("CC", "cc")))
        self.checked("link-sanitized", [*compiler, "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                     "-fsanitize=address,undefined", "-fno-sanitize-recover=all", generated, RUNTIME,
                     "-lm", *native_link_flags(), *(["-Wl,--export-dynamic", "-ldl"]
                     if sys.platform.startswith("linux") else []), "-o", native], timeout=120)
        result = self.checked("run-sanitized", [native], env={**os.environ, "NANO_VM": "/absent",
                              "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                              "UBSAN_OPTIONS": "halt_on_error=1"})
        self.assertEqual(result.stdout + result.stderr, "")
        self.record_products(self.product, generated, native)
