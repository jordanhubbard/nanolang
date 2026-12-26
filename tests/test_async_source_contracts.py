"""I retain actual scalar async contracts through C and source-created VM/native routes."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts

ORIGINAL = ROOT / "tests/test_async.nano"
ORIGINAL_SHA256 = "b08bbc39f3f3c7356e3edca84b861ab555856ad3a0d72bc6c60c3fa7f550b643"


class AsyncContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise
    output_options = (("--emit-nvm",),)

    def test_unchanged_original_async_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, "async/await tests PASSED\n", source_path=ORIGINAL)

    def test_scalar_types_primary_binding_and_once_only_effects(self):
        self.exercise('''let mut trace:int=0
fn mark(value:int,digit:int)->int{
 set trace (+ (* trace 10) digit)
 return value
}
shadow mark{set trace 0 assert (== (mark 7 1) 7) assert (== trace 1)}
async fn compute(value:int)->int{
 return (+ await (mark value 1) await (mark 2 2))
}
shadow compute{set trace 0 assert (== (compute 40) 42) assert (== trace 12)}
async fn text(value:string)->string{return await value}
shadow text{assert (== (text "held") "held")}
async fn decimal(value:float)->float{return await value}
shadow decimal{assert (== (decimal 1.5) 1.5)}
async fn truth(value:bool)->bool{return await value}
shadow truth{assert (truth true) assert (not (truth false))}
fn main()->int{
 set trace 0
 assert (== (compute 40) 42)
 assert (== trace 12)
 assert (== (text "retained") "retained")
 assert (== (decimal 2.5) 2.5)
 assert (truth true)
 let async_value:int=await 40 + 2
 let awaitable:int=await await async_value
 assert (== awaitable 42)
 return 0
}
shadow main{assert (== (main) 0)}
''')

    def workspace(self, label):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=label + "-", dir=output))

    def refuse(self, work, path, options, diagnostic):
        label = "refuse-vm" if options else "refuse-native"
        product = work / "previous-product"
        previous = b"I retain my previous async program.\n"
        product.write_bytes(previous)
        inputs = [*work.glob("*.nano"), self.compiler]
        before = {str(item): hashlib.sha256(item.read_bytes()).hexdigest() for item in inputs}
        try:
            result = self.command(work, label, [self.compiler, path, *options, "-o", product],
                                  build=True, accepted=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertRegex(result.stdout + result.stderr, diagnostic)
            self.assertEqual(product.read_bytes(), previous)
        finally:
            after = {str(item): hashlib.sha256(item.read_bytes()).hexdigest() for item in inputs}
            preserved = product.is_file() and product.read_bytes() == previous
            (work / (label + "-inputs.json")).write_text(json.dumps({
                "scope": self.scope, "before": before, "after": after,
                "previous_output_preserved": preserved,
            }, indent=2) + "\n")
            self.assertEqual(before, after)

    def test_refusals_preserve_prior_output(self):
        cases = {
            "missing-fn": ("async let value:int=1", r"(?i)(parse|followed by 'fn')"),
            "missing-name": ("async fn", r"(?i)(parse|function name|expected)"),
            "public-async": ("pub async fn bad()->int{return 1}", r"(?i)(parse|pub.*followed)"),
            "missing-operand": ("async fn bad()->int{return await}", r"(?i)(parse|unexpected|expression)"),
            "wrong-return": ("async fn bad()->int{return await true}", r"(?i)(return|type mismatch)"),
            "wrong-binding": ('fn main()->int{let value:int=await "wrong" return value}',
                              r"(?i)(type mismatch|expected int|expected a value of type `int`)"),
            "wrong-argument": ("async fn value(n:int)->int{return await n} fn main()->int{return (value true)}",
                               r"(?i)(argument|expected int|type mismatch)"),
            "coroutine": ('async fn value()->int{return 1} fn main()->int{return await (coro_spawn "value")}',
                          r"(?i)(coro_spawn|coroutine)"),
            "failed-shadow": ("async fn bad()->int{return await 1} shadow bad{assert false} fn main()->int{return 0}",
                              r"(?i)(shadow|assert)"),
        }
        for label, (source, diagnostic) in cases.items():
            with self.subTest(case=label):
                work = self.workspace(label)
                path = work / "main.nano"
                path.write_text(source + "\n")
                for options in self.output_options:
                    with self.subTest(options=options):
                        self.refuse(work, path, options, diagnostic)

    def test_dependency_async_shadow_selection(self):
        work = self.workspace("shadow-selection")
        path = work / "main.nano"
        dependency = work / "answers.nano"
        dependency.write_text("""module answers
async fn answer()->int{return await 42}
shadow answer{assert false}
pub fn read_answer()->int{return (answer)}
shadow read_answer{assert (== (read_answer) 42)}
""")
        path.write_text("""module "answers.nano" as answers
fn main()->int{assert (== (answers.read_answer) 42) return 0}
shadow main{assert (== (main) 0)}
""")
        for options in self.output_options:
            with self.subTest(options=options):
                self.refuse(work, path, options, r"(?i)(shadow|assert)")
                product = work / ("root.nvm" if options else "root-native")
                self.command(work, product.name, [
                    self.compiler, path, *options, "--root-shadows-only", "-o", product,
                ], build=True)
                command = [BIN / "nano_vm", product] if options else [product]
                self.assertEqual(self.command(work, "run-" + product.name, command).stdout, "")

    def test_private_async_declaration_is_not_exported(self):
        work = self.workspace("private")
        (work / "answers.nano").write_text(
            "module answers\nasync fn answer()->int{return await 42}\n")
        path = work / "main.nano"
        path.write_text('module "answers.nano" as answers\n'
                        'fn main()->int{return await (answers.answer)}\n')
        for options in self.output_options:
            with self.subTest(options=options):
                self.refuse(work, path, options, r"I cannot (?:find|resolve).*answers\.answer")


class CSeedAsyncContracts(AsyncContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    artifact_directory = "async-cseed-contracts"
    scope = "I execute C-created NanoISA in NanoVM and O0/O2 sanitized native products."


class SourceAsyncContracts(AsyncContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_ASYNC_COMPILER", BIN / "nanoc_match_or_source")).resolve()
    artifact_directory = "async-source-" + compiler.name
    scope = "I execute source-created NanoISA in NanoVM and O0/O2 sanitized native products."
    output_options = (("--emit-nvm",), ())

    def test_unsupported_foreign_abi_preserves_prior_output(self):
        work = self.workspace("foreign-abi")
        path = work / "main.nano"
        path.write_text('extern fn foreign_answer()->string\n'
                        'async fn answer()->string{return await (foreign_answer)}\n'
                        'fn main()->int{let text:string=(answer) assert (== text "held") return 0}\n')
        for options in self.output_options:
            with self.subTest(options=options):
                self.refuse(work, path, options, r"unsupported extern result or symbol foreign_answer")

    def test_original_fixture_with_default_native_emission(self):
        work = self.workspace("original-native")
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        product = work / "async-native"
        self.command(work, "build-native", [self.compiler, ORIGINAL, "-o", product], build=True)
        run = self.command(work, "run-native", [product])
        self.assertEqual(run.stdout, "async/await tests PASSED\n")


if __name__ == "__main__":
    unittest.main()
