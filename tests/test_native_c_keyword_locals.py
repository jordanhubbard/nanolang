"""I keep legal NanoLang locals that are C keywords working in native C (#1254).

`let signed: array<int> = ...` is a valid NanoLang binding. My C-seed native
emitter used to print raw `signed` as a C identifier, so the C compiler
refused the program. I now give such locals and parameters a private
`__nl_kw_` spelling. I compare pure native fixtures against NanoVirt/VM and
exercise a pair of foreign calls with colliding C spellings in a native fixture.

A nested binding may also read the outer binding of the same name in its own
initializer (#1633). C starts the new variable's scope before its
initializer, so I evaluate such an initializer into a private
`__nl_shadow_init_` temporary first.
"""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/native_c_keyword_locals'
EXPECTED = {
    'locals_params.nano': '40\n14\n',
    'bindings.nano': '105\n5\n60\n6\n42\nhey0!0!0!\n',
    'effect_handler.nano': '1004\n1002\n2002\n1000\n',
    'shadow_initializers.nano': 'nanolang\n4\n37\n12\n14\n100\n101\nnano\n4\n7\n10\n7\n5\n42\n',
    'private_prefix.nano': '48\n307\n',
    'gnu_alignof.nano': '42\n',
    'gnu_complex.nano': '42\n',
    'compiler_extensions.nano': '42\n',
}
SELF_READING_SHADOWS = set(EXPECTED) - {'private_prefix.nano', 'gnu_alignof.nano', 'gnu_complex.nano'}
GNU_COMPLEX_KEYWORDS = ('__real', '__real__', '__imag', '__imag__', '__complex', '__complex__')
COMPILER_EXTENSIONS = (
    '__typeof_unqual', '__typeof_unqual__', '_ExtInt', '_Float16', '_Float32', '_Float32x',
    '_Float64', '_Float64x', '_Float128', '_Float128x', '__bf16', '__float128', '__ibm128',
    '__int128', '__regcall', '__builtin_bit_cast', '__builtin_choose_expr',
    '__builtin_convertvector', '__builtin_shufflevector', '__builtin_types_compatible_p',
    '__builtin_vectorelements', '__null', '_Pragma',
)
HEADER_PROBE = r'''
#include "native_local_names.h"
#include <stdio.h>
#include <string.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "I fail at line %d\n", __LINE__); return 1; } } while (0)
int main(void) {
    static const char *keywords[] = {"signed", "unsigned", "int", "default", "static",
        "register", "volatile", "restrict", "sizeof", "goto", "_Bool", "typeof",
        "__alignof", "__alignof__", "__auto_type", "__real", "__real__", "__imag",
        "__imag__", "__complex", "__complex__", "NULL", "true", "bool"};
    for (size_t i = 0; i < sizeof keywords / sizeof keywords[0]; ++i) {
        const char *mapped = nl_native_c_keyword_name(keywords[i]);
        CHECK(strncmp(mapped, "__nl_kw_", 8) == 0 && strcmp(mapped + 8, keywords[i]) == 0);
        CHECK(nl_native_c_keyword_name(keywords[i]) == mapped);
    }
    static const char *ordinary[] = {"x", "_", "signed_values", "Signed", "int_",
        "__nl_kw_signed", "real", "imag", ""};
    for (size_t i = 0; i < sizeof ordinary / sizeof ordinary[0]; ++i)
        CHECK(nl_native_c_keyword_name(ordinary[i]) == ordinary[i]);
    CHECK(strcmp(nl_native_c_keyword_name("_ExtInt"), "__nl_kw__ExtInt") == 0);
    CHECK(strcmp(nl_native_c_field_name("_ExtInt"), "_ExtInt") == 0);
    CHECK(strcmp(nl_native_c_field_name("__nl_kw__ExtInt"), "__nl_kw__ExtInt") == 0);
    CHECK(nl_native_c_keyword_name(NULL) == NULL);
    int __nl_kw_signed = 3;  /* the private spelling is itself a legal C identifier */
    CHECK(__nl_kw_signed == 3);
    puts("NATIVE-NAMES-OK");
    return 0;
}
'''


class NativeCKeywordLocals(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='nano-c-keyword-')
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def run_checked(self, args, timeout=300, env=None):
        result = subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True,
                                text=True, timeout=timeout, env=env)
        self.assertEqual(result.returncode, 0,
                         f'{args}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}')
        return result

    def test_header_maps_only_c_keywords(self):
        source, binary = self.work / 'probe.c', self.work / 'probe'
        source.write_text(HEADER_PROBE)
        cc = os.environ.get('CC', 'cc')
        self.run_checked([cc, '-std=c99', '-Wall', '-Wextra', '-Werror', '-pedantic',
                          '-I', ROOT / 'src', source, '-o', binary])
        self.assertEqual(self.run_checked([binary], timeout=10).stdout, 'NATIVE-NAMES-OK\n')

    def test_keyword_locals_build_and_match_vm(self):
        for name, expected in EXPECTED.items():
            with self.subTest(fixture=name):
                fixture = FIXTURES / name
                stem = self.work / fixture.stem
                generated = Path(str(stem) + '.c')
                sentinel = b'I retain my previous native product.\n'
                stem.write_bytes(sentinel)
                self.run_checked([ROOT / 'bin/nanoc_c', fixture, '-o', stem, '--keep-c'])
                self.assertNotEqual(stem.read_bytes(), sentinel)
                native = self.run_checked([stem], timeout=10)
                self.assertEqual(native.stdout, expected)
                module = Path(str(stem) + '.nvm')
                self.run_checked([ROOT / 'bin/nano_virt', fixture, '-o', module])
                vm = self.run_checked([ROOT / 'bin/nano_vm', module], timeout=10)
                self.assertEqual(vm.stdout, native.stdout)
                text = generated.read_text()
                self.assertIn('__nl_kw_', text)
                self.assertNotRegex(
                    text, r'\b(?:int64_t|DynArray\*)\s+(?:signed|unsigned|__alignof(?:__)?)\b')
                if name == 'gnu_complex.nano':
                    for keyword in GNU_COMPLEX_KEYWORDS:
                        self.assertRegex(text, rf'\bint64_t __nl_kw_{keyword}\b')
                        self.assertNotRegex(text, rf'\bint64_t {keyword}\b')
                if name == 'compiler_extensions.nano':
                    for keyword in COMPILER_EXTENSIONS:
                        self.assertRegex(text, rf'\bint64_t __nl_kw_{keyword}\b')
                        self.assertNotRegex(text, rf'\bint64_t {keyword}\b')
                    self.run_checked([os.environ.get('CC', 'cc'), '-std=gnu99', '-Wall',
                                      '-Wextra', '-Werror', '-fsyntax-only', '-I', ROOT / 'src',
                                      generated])
                    self.run_checked([ROOT / 'bin/nano_vm', '--verify-only', module])
                if name in SELF_READING_SHADOWS:
                    self.assertIn('__nl_shadow_init_', text)

    def test_keyword_parameter_keeps_foreign_callees_visible(self):
        header = self.work / 'foreign.h'
        header.write_text('''#include <stdint.h>
static inline int64_t __nl_kw_signed(int64_t value) { return value + 4; }
static inline int64_t __nl_kw___nl_kw_signed(int64_t value) { return value * 2; }
''')
        env = os.environ.copy()
        env['NANO_CFLAGS'] = (env.get('NANO_CFLAGS', '') +
                              ' -D_GNU_SOURCE -include ' + shlex.quote(str(header)))
        fixture = FIXTURES / 'foreign_prefix.nano'
        binary = self.work / 'foreign_prefix'
        self.run_checked([ROOT / 'bin/nanoc_c', fixture, '-o', binary, '--keep-c'], env=env)
        self.assertEqual(self.run_checked([binary], timeout=10).stdout, '42\n')
        generated = binary.with_suffix('.c').read_text()
        self.assertIn('nl_total(int64_t __nl_kw___nl_kw___nl_kw_signed', generated)
        for foreign in ('__nl_kw_signed', '__nl_kw___nl_kw_signed'):
            self.assertIn(f'extern int64_t {foreign}(', generated)
        module = binary.with_suffix('.nvm')
        self.run_checked([ROOT / 'bin/nano_virt', fixture, '-o', module])
        self.run_checked([ROOT / 'bin/nano_vm', '--verify-only', module])


if __name__ == '__main__':
    unittest.main()
