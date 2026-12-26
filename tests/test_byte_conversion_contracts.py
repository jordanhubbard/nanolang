"""I run the original byte conversion fixture and independent production controls."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts

ORIGINAL = ROOT / "tests/test_bytes_conversion.nano"
ORIGINAL_SHA256 = "7bc407a334f470daeabb100cd82eb1096a926aee19bf8e4735ecf844685e116d"


class ByteConversionContracts:
    command = OrPatternContracts.command
    exercise = OrPatternContracts.exercise

    def test_original_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, source_path=ORIGINAL, check_direct=True)

    def test_production_conversion(self):
        self.exercise('''let mut trace:int=0
fn input_text(value:string)->string{set trace (+ (* trace 10) 1) return value}
shadow input_text{set trace 0 assert (== (input_text "Hi") "Hi") assert (== trace 1)}
fn encode(value:string)->array<u8>{return (bytes_from_string (input_text value))}
shadow encode{assert (== (array_length (encode "Hi")) 2)}
fn input_bytes(bytes:array<u8>)->array<u8>{set trace (+ (* trace 10) 2) return bytes}
shadow input_bytes{set trace 0 let bytes:array<u8> = [] assert (== (array_length (input_bytes bytes)) 0) assert (== trace 2)}
fn decode(bytes:array<u8>)->string{return (string_from_bytes (input_bytes bytes))}
shadow decode{let bytes:array<u8> = (encode "Hi") assert (== (decode bytes) "Hi")}
fn main()->int{
 assert (== (array_length (encode "")) 0)
 assert (== (string_from_bytes []) "")
 set trace 0
 let original:string="Aé茶"
 let bytes:array<u8> = (encode original)
 assert (== (array_length bytes) 6)
 assert (== (at bytes 0) 65) assert (== (at bytes 1) 195)
 assert (== (at bytes 2) 169) assert (== (at bytes 3) 232)
 assert (== (at bytes 4) 140) assert (== (at bytes 5) 182)
 assert (== trace 1)
 let text:string=(decode bytes)
 assert (== trace 12)
 let changed:u8=66
 (array_set bytes 0 changed)
 assert (== original "Aé茶") assert (== text "Aé茶")
 assert (== (decode bytes) "Bé茶")
 let zero:u8=0 let invalid:u8=255
 let with_nul:array<u8> = [changed,zero,invalid]
 assert (== (decode with_nul) "B")
 let invalid_bytes:array<u8> = [invalid]
 let recovered:array<u8> = (encode (decode invalid_bytes))
 assert (== (array_length recovered) 1) assert (== (at recovered 0) 255)
 return 0
}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_complete_string_above_former_scan_cap(self):
        self.exercise('''fn repeated(doublings:int)->string{
 let mut text:string="a"
 for index in (range 0 doublings) { set text (+ text text) }
 return text
}
shadow repeated{assert (== (repeated 0) "a") assert (== (repeated 3) "aaaaaaaa")}
fn main()->int{
 let at_cap:string=(repeated 26)
 assert (== (array_length (bytes_from_string (str_substring at_cap 0 67108863))) 67108863)
 assert (== (array_length (bytes_from_string at_cap)) 67108864)
 let above:string=(+ at_cap "Z")
 let bytes:array<u8> = (bytes_from_string above)
 assert (== (array_length bytes) 67108865)
 assert (== (at bytes 67108864) 90)
 return 0
}
''', check_direct=True)

    def test_lexically_bound_conversions(self):
        self.exercise('''fn keep(value:int)->int{return (+ value 2)}
shadow keep{assert (== (keep 7) 9)}
fn main()->int{
 let bytes_from_string:fn(int)->int=keep
 let string_from_bytes:fn(int)->int=keep
 assert (== (bytes_from_string 7) 9)
 assert (== (string_from_bytes 7) 9)
 return 0
}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_production_file_imports(self):
        self.exercise('''from "modules/std/fs.nano" import write, delete
fn main()->int{
 let first:string=(mktemp "nano_byte_contract_")
 let second:string=(mktemp "")
 assert (!= first "") assert (!= second "") assert (!= first second)
 assert (str_starts_with first (+ (tmp_dir) "/nano_byte_contract_"))
 assert (str_starts_with second (+ (tmp_dir) "/nanolang_"))
 assert (== (write first "Aé茶") 0)
 let bytes:array<u8> = (file_read_bytes first)
 assert (== (array_length bytes) 6) assert (== (at bytes 1) 195)
 assert (== (string_from_bytes bytes) "Aé茶")
 assert (== (write first "") 0)
 assert (== (array_length (file_read_bytes first)) 0)
 assert (== (delete first) 0) assert (== (delete second) 0)
 assert (== (array_length (file_read_bytes first)) 0)
 return 0
}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_source_refusals_preserve_previous_output(self):
        for expression in (
            '(bytes_from_string)', '(bytes_from_string true)', '(bytes_from_string "a" "b")',
            '(string_from_bytes)', '(string_from_bytes [1])', '(string_from_bytes [true])',
            '(string_from_bytes values [])', '(string_from_bytes [[1]])',
            '(string_from_bytes (if true { values } else { [1] }))',
            'let wrong:array<int> = (bytes_from_string "Hi")',
        ):
            with self.subTest(expression=expression), tempfile.TemporaryDirectory() as directory:
                work = Path(directory)
                path = work / "input.nano"
                product = work / "previous"
                path.write_text('fn main()->int{let values:array<u8> = [] '
                                + expression + ' return 0}\n')
                previous = b"I retain my previous conversion program.\n"
                for compiler, options in self.refusal_providers:
                    product.write_bytes(previous)
                    result = self.command(work, "refusal", [compiler, path, *options, "-o", product],
                                          build=True, accepted=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertRegex(result.stderr + result.stdout,
                                     r"(?i)(operand|parameter|argument|arity|array<u8>)")
                    self.assertEqual(product.read_bytes(), previous)


    def test_exact_byte_array_expressions(self):
        self.exercise('''fn decode(flag:bool)->string{
 let octet:u8=65
 let bytes:array<u8> = [octet]
 return (string_from_bytes (if flag { bytes } else { (bytes_from_string "B") }))
}
shadow decode{assert (== (decode true) "A") assert (== (decode false) "B")}
fn main()->int{
 assert (== (decode true) "A") assert (== (decode false) "B")
 let octet:u8=67
 assert (== (string_from_bytes (at [[octet]] 0)) "C")
 return 0
}
''', check_direct=True)


class CSeedByteConversion(ByteConversionContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    scope = "I exercise the C seed routes."
    artifact_directory = "byte-conversion-cseed"
    direct_seed = True
    refusal_providers = ((compiler, ("--emit-nvm",)), (BIN / "nanoc_c", ()))


class SourceByteConversion(ByteConversionContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_BYTE_COMPILER", BIN / "nanoc_stage2")).resolve()
    scope = "I exercise a source-built compiler, NanoVM and sanitized native code."
    artifact_directory = "byte-conversion-" + compiler.name
    direct_seed = False
    refusal_providers = ((compiler, ("--emit-nvm",)), (compiler, ()))

    def test_declared_conversion_import_must_match_exact_host_abi(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "bad-import.nano"
            source.write_text('extern fn vm_bytes_from_string(value:string)->array<int>\n'
                              'fn main()->int{unsafe { (vm_bytes_from_string "Hi") } return 0}\n')
            product = work / "prior"
            previous = b"I retain my previous compiler output.\n"
            for compiler, options in self.refusal_providers:
                product.write_bytes(previous)
                result = self.command(work, "refuse-declared-import", [
                    compiler, source, *options, "-o", product,
                ], build=True, accepted=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertRegex(result.stdout + result.stderr, r"(?i)(extern|host ABI)")
                self.assertEqual(product.read_bytes(), previous)

    def test_original_native_driver(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            product = work / "original-native"
            self.command(work, "compile", [self.compiler, ORIGINAL, "-o", product], build=True)
            self.command(work, "run", [product])

class NativeByteConversionRefusals(unittest.TestCase):
    command = OrPatternContracts.command

    def test_wrong_imports_and_storage_preserve_previous_c(self):
        for library, name, signature, operand in (
            ("other.so", "vm_bytes_from_string", "array string", "PUSH_STR text"),
            ("", "vm_bytes_from_string", "array int", "PUSH_I64 1"),
            ("", "vm_bytes_from_string", "string string", "PUSH_STR text"),
            ("", "vm_bytes_from_string", "array string string", "PUSH_STR text\nDUP"),
            ("other.so", "vm_string_from_bytes", "string array", "ARR_NEW 2"),
            ("", "vm_string_from_bytes", "array array", "ARR_NEW 2"),
            ("", "vm_string_from_bytes", "string string", "PUSH_STR text"),
            ("", "vm_string_from_bytes", "string array array", "ARR_NEW 2\nDUP"),
            ("", "vm_string_from_bytes", "string array", "ARR_NEW 1"),
            ("", "vm_string_from_bytes", "string array", "ARR_NEW 3"),
            ("", "vm_string_from_bytes", "string array", "ARR_NEW 4"),
            ("", "vm_string_from_bytes", "string array", "ARR_NEW 5"),
            ("other.so", "vm_mktemp", "string string", "PUSH_STR text"),
            ("", "vm_mktemp", "string int", "PUSH_I64 1"),
            ("", "vm_mktemp", "int string", "PUSH_STR text"),
            ("", "vm_mktemp", "string string string", "PUSH_STR text\nDUP"),
        ):
            with self.subTest(library=library, name=name, signature=signature, operand=operand):
                with tempfile.TemporaryDirectory() as directory:
                    work = Path(directory)
                    source, module, product = (work / item for item in ("input.nasm", "input.nvm", "prior.c"))
                    source.write_text(f'.import "{library}" "{name}" {signature}\n'
                                      '.string text "value"\n.entry main\n.function main 0 0 0 int 1\n'
                                      f'{operand}\nCALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
                    self.command(work, "assemble", [BIN / "nanoisa", "asm", source, "-o", module])
                    self.command(work, "verify", [BIN / "nano_vm", "--verify-only", module])
                    previous = b"I retain my previous C translation.\n"
                    product.write_bytes(previous)
                    result = self.command(work, "translate", [BIN / "nvm2c", module, "-o", product],
                                          accepted=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertRegex(result.stdout + result.stderr,
                                     r"exact builtin host ABI|proven byte-array storage")
                    self.assertEqual(product.read_bytes(), previous)
