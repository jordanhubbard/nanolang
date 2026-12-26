"""I retain the whole original runtime-template formatting fixture."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts

ORIGINAL = ROOT / "tests/test_format.nano"
ORIGINAL_SHA256 = "1984ce3aef297581ba6821bf51743cc847d786e2b00ee961954051b38294ca08"
EXPECTED = ("PASS: test_format_string\nPASS: test_format_int\n"
            "PASS: test_format_float\nPASS: test_format_multiple\n"
            "PASS: test_format_no_args\nResults: 5 passed, 0 failed\n")


class FormatSourceContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise
    direct_seed = False

    def workspace(self, label):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=label + "-", dir=output))

    def test_original_complete_format_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, EXPECTED, source_path=ORIGINAL, check_direct=True)

    def test_runtime_template_order_and_unused_arguments(self):
        self.exercise('''let mut trace:int=0
fn template()->string{set trace (+ (* trace 10) 1) return "%s %d"}
shadow template{let old:int=trace set trace 0 assert (== (template) "%s %d") assert (== trace 1) set trace old}
fn first()->string{set trace (+ (* trace 10) 2) return "é"}
shadow first{let old:int=trace set trace 0 assert (== (first) "é") assert (== trace 2) set trace old}
fn second()->int{set trace (+ (* trace 10) 3) return 7}
shadow second{let old:int=trace set trace 0 assert (== (second) 7) assert (== trace 3) set trace old}
fn extra()->float{set trace (+ (* trace 10) 4) return -0.0}
shadow extra{let old:int=trace set trace 0 assert (== (float_to_bits (extra)) -9223372036854775808) assert (== trace 4) set trace old}
fn main()->int{
 set trace 0
 let result:string=(format (template) (first) (second) (extra))
 assert (== result "é 7")
 assert (== trace 1234)
 return 0
}
shadow main{let old:int=trace assert (== (main) 0) set trace old}
''', expected_opcode='STR_CHAR_AT', check_direct=True)

    def test_raw_conversion_policy_and_runtime_literal_spans(self):
        self.exercise('''fn main()->int{
 let markers:string="%g/%f/%s/%d"
 assert (== (format markers 2.0 -0.0 true -9223372036854775808) "2/-0/true/-9223372036854775808")
 assert (== (float_to_string 2.0) "2.0")
 assert (== (format "%g" (float_from_bits -2251799813685182)) "-nan")
 assert (== (format "%s/%d" "é🙂") "é🙂/%d")
 assert (== (format "%%s %q %" "value") "%value %q %")
 assert (== (format "%q %g %s" 7) "%q 7 %s")
 assert (== (format "" "unused") "")
 assert (== (format "%s" "") "")
 assert (== (format "%s/%f/%") "%s/%f/%")
 assert (== (format (format "[%s]" "%s") (format "[%d]" 7)) "[[7]]")
 assert (== (format "[%s]" [1,2]) "[]")
 let mut literal:string="é"
 while (< (str_length literal) 8192){set literal (str_concat literal literal)}
 assert (== (format literal 7) literal)
 let decorated:string=(str_concat literal "%s%")
 assert (== (format decorated "末") (str_concat literal "末%"))
 return 0
}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_lexical_binding_keeps_its_signature(self):
        self.exercise('''fn truth(value:int)->bool{return (== value 7)}
shadow truth{assert (truth 7)}
fn main()->int{
 let format:fn(int)->bool=truth
 assert (format 7)
 return 0
}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_declared_result_preserves_string_metadata(self):
        self.exercise('''fn render(value:int)->string{return (format "%d" value)}
shadow render{assert (== (render 7) "7")}
fn main()->int{assert (== (render 7) "7") return 0}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_void_operands_keep_effects_and_contribute_empty_text(self):
        self.exercise('''let mut count:int=0
fn touch()->void{set count (+ count 1)}
shadow touch{let saved:int=count (touch) assert (== count (+ saved 1)) set count saved}
fn main()->int{
 set count 0
 let extra:fn()->void=touch
 assert (== (format "[%s]" (touch) (extra)) "[]")
 assert (== count 2)
 return 0
}
shadow main{let saved:int=count assert (== (main) 0) set count saved}
''', check_direct=True)

    def test_many_format_sites_share_scan_locals(self):
        work = self.workspace("many-formats")
        path, module = work / "main.nano", work / "main.nvm"
        sites = '    assert (== (format "[%d]" 7) "[7]")\n' * 147
        path.write_text("fn check_formats() -> int {\n" + sites + "    return 0\n}\n"
                        "shadow check_formats { assert (== (check_formats) 0) }\n"
                        "fn main() -> int { return (check_formats) }\n")
        self.command(work, "emit", [self.compiler, path, "--emit-nvm", "-o", module], build=True)
        self.command(work, "verify", [BIN / "nano_vm", "--verify-only", module])
        self.command(work, "vm", [BIN / "nano_vm", module])
        self.command(work, "translate", [BIN / "nvm2c", module, "-o", work / "main.c"], build=True)

    def refuse_source(self, label, source, compiler, flags, diagnostic):
        work = self.workspace(label)
        path, product = work / "main.nano", work / "prior-output"
        path.write_text(source)
        previous = b"I keep my prior format output.\n"
        product.write_bytes(previous)
        result = self.command(work, "refuse", [compiler, path, *flags, "-o", product],
                              build=True, accepted=False)
        self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(diagnostic, result.stdout + result.stderr)
        self.assertEqual(product.read_bytes(), previous)

    def test_template_arity_and_type_preserve_prior_output(self):
        for expression in ["(format)", "(format 7)", '(format true "value")']:
            with self.subTest(expression=expression):
                source = "fn main()->int{" + expression + " return 0}"
                self.refuse_source("template", source, self.compiler, ("--emit-nvm",),
                                   "I require a string template")
                if self.direct_seed:
                    self.refuse_source("template-direct", source, BIN / "nanoc_c", (),
                                       "I require a string template")


class CSeedFormatContracts(FormatSourceContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    artifact_directory = "format-source-cseed"
    scope = "I execute the C frontend's verified NanoISA and sanitized native products."
    direct_seed = True

    def test_reserved_definition_preserves_prior_output(self):
        source = "fn format(value:string)->string{return value} fn main()->int{return 0}"
        for compiler, flags in [(self.compiler, ("--emit-nvm",)), (BIN / "nanoc_c", ())]:
            with self.subTest(compiler=compiler.name):
                self.refuse_source("reserved", source, compiler, flags,
                                   "Cannot redefine built-in function 'format'")

    def test_raw_format_import_remains_refused_by_native_translator(self):
        work = self.workspace("raw-import")
        assembly, module, generated = [work / name for name in ("main.nasm", "main.nvm", "main.c")]
        assembly.write_text('''.entry main
.string "%s"
.string "value"
.import "" "vm_format" string string array
.function main 0 0 0 int 1
PUSH_STR 0
ARR_NEW 5
PUSH_STR 1
ARR_PUSH
CALL_EXTERN 0
POP
PUSH_I64 0
RET
.end
''')
        self.command(work, "assemble", [BIN / "nanoisa", "asm", assembly, "-o", module])
        self.command(work, "verify", [BIN / "nano_vm", "--verify-only", module])
        self.command(work, "vm", [BIN / "nano_vm", module])
        previous = b"I keep my prior native output.\n"
        generated.write_bytes(previous)
        result = self.command(work, "translate", [BIN / "nvm2c", module, "-o", generated],
                              build=True, accepted=False)
        self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("vm_format) requires an exact builtin host ABI", result.stderr)
        self.assertEqual(generated.read_bytes(), previous)


class SourceFormatContracts(FormatSourceContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_FORMAT_COMPILER", BIN / "nanoc_match_or_source")).resolve()
    artifact_directory = "format-source-" + compiler.name
    scope = "I execute the Nano frontend's verified NanoISA and sanitized native products."

    def test_original_native_driver(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        work = self.workspace("original-native")
        product = work / "original-native"
        self.command(work, "build-native", [self.compiler, ORIGINAL, "-o", product], build=True)
        product_sha256 = hashlib.sha256(product.read_bytes()).hexdigest()
        self.assertEqual(self.command(work, "run-native", [product]).stdout, EXPECTED)
        self.assertEqual(hashlib.sha256(product.read_bytes()).hexdigest(), product_sha256)
        (work / "artifact.sha256").write_text(f"{product_sha256}  {product.name}\n")
