"""I execute the original character fixture and exact host controls."""
import hashlib
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from tests.test_match_or_source_contracts import BIN, ROOT, OrPatternContracts

ORIGINAL = ROOT / "tests/unit/test_stdlib_comprehensive.nano"
ORIGINAL_SHA256 = "12d72cbd9164a4a155d366a2df74957584246827c406440af12d101f70d57cc8"
EXPECTED_OUTPUT = "All standard library tests passed!\n"
PREDICATES = ("is_digit", "is_alpha", "is_alnum", "is_whitespace", "is_upper", "is_lower")
INT_RESULTS = ("digit_value", "char_to_lower", "char_to_upper")


class CharacterContracts:
    exercise = OrPatternContracts.exercise
    direct_seed = False

    def command(self, work, label, argv, **kwargs):
        result = OrPatternContracts.command(self, work, label, argv, **kwargs)
        if ORIGINAL in argv and label in {"emit", "build-direct", "build-native"}:
            expected = re.findall(r"(?m)^shadow (\w+)\s*\{", ORIGINAL.read_text())
            output = result.stdout + result.stderr
            executed = re.findall(r"(?m)^I am testing shadow (?:\$shadow_\d+_)?(\w+)$", output)
            executed += re.findall(r'"event":"shadow-complete","name":"([^"]+)"', output)
            self.assertEqual(executed, expected)
        return result

    def workspace(self, label):
        output = ROOT / ".test_output" / self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=label + "-", dir=output))

    @patch.dict(os.environ, {"NANO_SHADOW_TRACE": "1"})
    def test_original_complete_standard_library_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, EXPECTED_OUTPUT, source_path=ORIGINAL, check_direct=True)

    def test_exhaustive_byte_oracles_and_full_integer_boundaries(self):
        members = {
            'is_digit': b'0123456789',
            'is_alpha': b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz',
            'is_alnum': b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789',
            'is_whitespace': b' \t\n\r',
            'is_upper': b'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
            'is_lower': b'abcdefghijklmnopqrstuvwxyz',
        }
        lines = ['fn main()->int{']
        for name, accepted in members.items():
            expected = ','.join('true' if code in accepted else 'false' for code in range(256))
            lines.append('let expected_'+name+':array<bool> = ['+expected+']')
        for name, values in {
                'digit_value': [code-48 if code in b'0123456789' else -1 for code in range(256)],
                'char_to_lower': list(bytes(range(256)).lower()),
                'char_to_upper': list(bytes(range(256)).upper())}.items():
            lines.append('let expected_'+name+':array<int> = ['+','.join(map(str, values))+']')
        lines.append('for code in (range 0 256){')
        for name in (*members, 'digit_value', 'char_to_lower', 'char_to_upper'):
            lines.append('assert (== ('+name+' code) (at expected_'+name+' code))')
        lines.append('}')
        boundaries = [-1, 256, 288, 65536, -(2**63), 2**63-1, 2**32+65, 2**32+97, 2**32+48, 2**32+32]
        for code in boundaries:
            spelling = '(- -9223372036854775807 1)' if code == -(2**63) else str(code)
            narrowed = (code+2**31) % 2**32-2**31
            for name, accepted in members.items():
                actual_code = code if name == 'is_whitespace' else narrowed
                expected = 'true' if 0 <= actual_code <= 255 and actual_code in accepted else 'false'
                lines.append('assert (== ('+name+' '+spelling+') '+expected+')')
            for name in ('digit_value', 'char_to_lower', 'char_to_upper'):
                # These three existing VM contracts preserve the complete INT input.
                lines.append('assert (== ('+name+' '+spelling+') '+('-1' if name == 'digit_value' else spelling)+')')
        lines += ['return 0}', 'shadow main{assert (== (main) 0)}']
        self.exercise('\n'.join(lines)+'\n', expected_opcode='CALL_EXTERN')

    def test_once_only_operands_and_bound_function_identity(self):
        self.exercise('''let mut trace:int=0
fn note(value:int,digit:int)->int{set trace (+ (* trace 10) digit) return value}
shadow note{let old:int=trace set trace 0 assert (== (note 48 7) 48) assert (== trace 7) set trace old}
fn kept(value:string)->string{return value}
shadow kept{assert (== (kept "kept") "kept")}
fn main()->int{
 set trace 0
 assert (is_digit (note 48 1))
 assert (== (char_to_lower (note 65 2)) 97)
 assert (== trace 12)
 let bytes:array<u8> = (bytes_from_string "é")
 let first:int = (char_at "é" 0)
 assert (== first (cast_int (at bytes 0)))
 assert (== first 195)
 assert (not (is_alpha first))
 assert (== (char_to_upper first) 195)
 let is_digit:fn(string)->string=kept
 let char_to_lower:fn(string)->string=kept
 assert (== (is_digit "first") "first")
 assert (== (char_to_lower "second") "second")
 assert (== trace 12)
 return 0
}
shadow main{let old:int=trace assert (== (main) 0) set trace old}
''')

    def refuse_source(self, work, source, compiler, flags, diagnostic):
        path, product = work / "main.nano", work / "prior-output"
        path.write_text(source)
        previous = b"I retain my previous program.\n"
        product.write_bytes(previous)
        label = "refuse-" + compiler.name + ("-vm" if flags else "-native")
        result = self.command(work, label, [compiler, path, *flags, "-o", product],
                              build=True, accepted=False)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout + result.stderr, diagnostic)
        self.assertEqual(product.read_bytes(), previous)

    def test_wrong_operands_and_arities_preserve_prior_output(self):
        for name in (*PREDICATES, *INT_RESULTS):
            for arguments in ("", "48 49", "true", '"wrong"', "code"):
                with self.subTest(name=name, arguments=arguments):
                    declaration = "let code:u8=48 " if arguments == "code" else ""
                    source = f"fn main()->int{{{declaration}({name} {arguments}) return 0}}\n"
                    self.refuse_source(self.workspace(name), source, self.compiler, ("--emit-nvm",),
                                       r"I require one INT character operand")

    def test_reserved_definition_preserves_prior_output(self):
        source = "fn is_digit(value:int)->bool{return true} fn main()->int{return 0}\n"
        self.refuse_source(self.workspace("reserved"), source, self.compiler, ("--emit-nvm",),
                           r"(?i)(reserved|cannot redefine built-in)")

    def test_conflicting_host_declarations_preserve_prior_output(self):
        for builtin, signature, arguments in (
            ("is_digit", "(code:int)->int", "48"),
            ("digit_value", "(code:bool)->int", "true"),
            ("char_to_lower", "(code:int)->bool", "48"),
            ("char_to_upper", "(code:int,other:int)->int", "48 49"),
        ):
            host = "vm_" + builtin
            calls = (f"({builtin} 48)", f"unsafe{{({host} {arguments})}}")
            for order in (calls, calls[::-1], calls[:1]):
                with self.subTest(host=host, order=order):
                    source = (f"extern fn {host}{signature}\n"
                              f"fn main()->int{{{' '.join(order)} return 0}}\n")
                    self.refuse_source(self.workspace(host), source, self.compiler, ("--emit-nvm",),
                                       r"I require the exact character host ABI")

    def test_compatible_host_declarations_share_exact_import(self):
        for builtin, result, expected in (("is_digit", "bool", "true"),
                                          ("char_to_lower", "int", "97")):
            host = "vm_" + builtin
            code = 48 if result == "bool" else 65
            calls = (f"assert (== ({builtin} {code}) {expected})",
                     f"unsafe{{assert (== ({host} {code}) {expected})}}")
            for order in (calls, calls[::-1]):
                with self.subTest(host=host, order=order):
                    work = self.workspace(host)
                    source, module = work / "main.nano", work / "program.nvm"
                    source.write_text(f"extern fn {host}(code:int)->{result}\n"
                                      f"fn main()->int{{{' '.join(order)} return 0}}\n")
                    self.command(work, "emit", [self.compiler, source, "--emit-nvm", "-o", module],
                                 build=True)
                    dump = self.command(work, "dump", [BIN / "nanoisa", "dump", module]).stdout
                    imports = re.findall(r'(?m)^\.import .* "' + host + r'" .*$', dump)
                    self.assertEqual(imports, [f'.import "" "{host}" {result} int'])
                    self.assertEqual(len(re.findall(r"(?m)^\s+CALL_EXTERN 0(?:\s|$)", dump)), 2)
                    self.command(work, "verify", [BIN / "nano_vm", "--verify-only", module])
                    self.command(work, "run-vm", [BIN / "nano_vm", module])

    def test_host_operand_is_scalar_int(self):
        for declaration in ("extern fn vm_is_digit(code:u8)->bool",
                            "enum Code { Digit } extern fn vm_is_digit(code:Code)->bool"):
            with self.subTest(declaration=declaration):
                self.refuse_source(self.workspace("host-operand"),
                                   declaration + "\nfn main()->int{assert (is_digit 48) return 0}\n",
                                   self.compiler, ("--emit-nvm",),
                                   r"I require the exact character host ABI for vm_is_digit")


class CSeedCharacterContracts(CharacterContracts, unittest.TestCase):
    compiler = BIN / "nano_virt"
    artifact_directory = "character-cseed"
    scope = "I execute C-created NanoISA and sanitized native products."
    direct_seed = True

    def test_module_import_cannot_replace_character_host(self):
        work = self.workspace("provider")
        (work / "foreign.nano").write_text("extern fn vm_is_digit(code:int)->bool\n")
        source = 'module "foreign.nano" as foreign\nfn main()->int{assert (is_digit 48) return 0}\n'
        self.refuse_source(work, source, self.compiler, ("--emit-nvm",),
                           r"I require the exact character host ABI for vm_is_digit")

    def test_unused_dependency_character_declarations_preserve_prior_output(self):
        for transitive in (False, True):
            for signature in ("(code:int)->bool", "(code:int)->int", "(code:u8)->bool"):
                for root_declaration in ("", "extern fn vm_is_digit(code:int)->bool\n"):
                    with self.subTest(transitive=transitive, signature=signature,
                                      root_declaration=bool(root_declaration)):
                        work = self.workspace("dependency-host")
                        (work / "foreign.nano").write_text(f"extern fn vm_is_digit{signature}\n")
                        imported = "foreign.nano"
                        if transitive:
                            imported = "bridge.nano"
                            (work / imported).write_text('module "foreign.nano" as foreign\n')
                        source = (root_declaration + f'module "{imported}" as dependency\n'
                                  'fn main()->int{return 0}\n')
                        diagnostic = r"I require the exact character host ABI for vm_is_digit"
                        if root_declaration and signature != "(code:int)->bool":
                            diagnostic += r"|Extern function 'vm_is_digit' cannot be redefined"
                        self.refuse_source(work, source, self.compiler, ("--emit-nvm",),
                                           diagnostic)

    def test_foreign_declaration_keeps_its_identity(self):
        work = self.workspace("foreign")
        source, module = work / "main.nano", work / "program.nvm"
        source.write_text('extern fn is_digit(code:string)->bool\n'
                          'fn main()->int{unsafe{(is_digit "48")} return 0}\n')
        self.command(work, "emit", [self.compiler, source, "--emit-nvm", "-o", module], build=True)
        dump = self.command(work, "dump", [BIN / "nanoisa", "dump", module]).stdout
        self.assertIn('.import "" "is_digit" bool string\n', dump)
        self.assertNotIn('"vm_is_digit"', dump)
        self.assertRegex(dump, r"(?m)^\s+CALL_EXTERN 0(?:\s|$)")
        self.command(work, "verify", [BIN / "nano_vm", "--verify-only", module])


class SourceCharacterContracts(CharacterContracts, unittest.TestCase):
    compiler = Path(os.environ.get("NANO_CHARACTER_COMPILER", BIN / "nanoc_match_or_source")).resolve()
    artifact_directory = "character-source-" + compiler.name
    scope = "I execute Nano-source-created NanoISA and sanitized native products."

    def test_dependency_cannot_claim_character_host(self):
        cases = (
            ("direct", 'module "foreign.nano" as foreign\n'
                       'fn main()->int{assert (is_digit 48) return 0}\n'),
            ("qualified", 'module "foreign.nano" as foreign\n'
                          'fn main()->int{unsafe{assert (foreign.vm_is_digit 48)} return 0}\n'),
            ("transitive", 'module "bridge.nano" as bridge\nfn main()->int{return 0}\n'),
            ("duplicate", 'extern fn vm_is_digit(code:int)->bool\n'
                          'module "foreign.nano" as foreign\n'
                          'fn main()->int{assert (is_digit 48) return 0}\n'),
        )
        for label, source in cases:
            for flags in (("--emit-nvm",), ()):
                with self.subTest(case=label, flags=flags):
                    work = self.workspace("dependency-host")
                    (work / "foreign.nano").write_text("pub extern fn vm_is_digit(code:int)->bool\n")
                    (work / "bridge.nano").write_text('module "foreign.nano" as foreign\n')
                    self.refuse_source(work, source, self.compiler, flags,
                                       r"I require the exact character host ABI for vm_is_digit")

    @patch.dict(os.environ, {"NANO_SHADOW_TRACE": "1"})
    def test_default_native_driver_runs_original_fixture(self):
        work = self.workspace("original-native")
        product = work / "original-native"
        self.command(work, "build-native", [self.compiler, ORIGINAL, "-o", product], build=True)
        self.assertEqual(self.command(work, "run-native", [product]).stdout, EXPECTED_OUTPUT)

    def test_foreign_declaration_keeps_its_identity(self):
        source = ('extern fn is_digit(code:int)->bool\n'
                  'fn main()->int{unsafe{assert (is_digit 48)} return 0}\n')
        self.refuse_source(self.workspace("foreign"), source, self.compiler, ("--emit-nvm",),
                           r"unsupported extern result or symbol is_digit")


class NativeCharacterRefusals(unittest.TestCase):
    command = OrPatternContracts.command

    def test_wrong_signature_or_library_preserves_generated_c(self):
        for name in ("vm_char_to_lower", "vm_char_to_upper"):
            for library, signature, operand in (
                ("", "int bool", "PUSH_BOOL 1"),
                ("", "bool int", "PUSH_I64 65"),
                ("", "int int int", "PUSH_I64 65\nPUSH_I64 66"),
                ("libcharacters.so", "int int", "PUSH_I64 65"),
            ):
                with self.subTest(name=name, signature=signature, library=library):
                    with tempfile.TemporaryDirectory() as directory:
                        work = Path(directory)
                        source, module, product = (work / name for name in ("input.nasm", "input.nvm", "prior.c"))
                        source.write_text(f'.import "{library}" "{name}" {signature}\n'
                                          '.entry main\n.function main 0 0 0 int 1\n'
                                          f'{operand}\nCALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
                        self.command(work, "assemble", [BIN / "nanoisa", "asm", source, "-o", module])
                        self.command(work, "verify", [BIN / "nano_vm", "--verify-only", module])
                        previous = b"I retain my previous C translation.\n"
                        product.write_bytes(previous)
                        result = self.command(work, "translate", [BIN / "nvm2c", module, "-o", product],
                                              accepted=False)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertRegex(result.stdout + result.stderr, r"exact builtin host ABI")
                        self.assertEqual(product.read_bytes(), previous)
