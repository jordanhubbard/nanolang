"""I keep legal NanoLang record fields that are C keywords working in native C (#1632).

`struct Box { default: int }` and `union Shape { Small { volatile: int } }`
are valid NanoLang records. My C-seed native emitter used to print raw
`default` and `volatile` as C members, so the C compiler refused the program.
I now give such fields the same private `__nl_kw_` spelling that #1254 gave
locals. I prepend that prefix to source fields that already start with it.
Member declarations, constructors, field reads and `set` writes,
spread, destructuring, match payloads, generic unions and the generated
to-string helpers all use it; labels and source names stay unchanged.

I compare my native and NanoVirt/VM outputs for every fixture. I also compare
the exact record output with my interpreter, including nested and empty
records and fields written out of declaration order (#1704).
"""
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/native_c_keyword_fields'
VM_PARITY = {
    'records.nano': '4\nhi\ntrue\n7\n4\n40\nhi\n54\n40\n',
    'generics.nano': '5\nodd\ndirect\n',
    'private_prefix.nano': (
        '17\n25\n37\n'
        'Box { default: 17, __nl_kw_default: 25, __nl_kw___nl_kw_default: 37 }\n'
        '41\n53\n'
        'Shape.Small { default: 41, __nl_kw_default: 53 }\n'
    ),
    # main asserts every keyword field and NanoVirt's borrow profile (#1691)
    # admits only straight-line scalar main, so the exit status is the check.
    'resource_fields.nano': '',
    'to_string.nano': (
        'Box { default: 4, static: hi, signed: true, double: 1.5 }\n'
        'Shape.Small { volatile: 7 }\n'
        'Shape.Big { register: q, unsigned: false }\n'
        'Shape.Empty\n'
        'P { x: 1, y: a }\n'
        'S.A { n: 2 }\n'
        'Nested { point: P { x: 4, y: c }, wrapped: S.Wrapped { point: P { x: 3, y: b }, '
        'shape: Shape.Small { volatile: 9 } }, empty: Empty {}, measure: 2.0 }\n'
        'Choice.Some { item: 8 }\n'
        'GenericHolder { choice: Choice.Some { item: 8 } }\n'
        'RecordArrays { points: [P { x: 5, y: d }, P { x: 6, y: e }], '
        'shapes: [[Shape.Empty, Shape.Small { volatile: 10 }]] }\n'
        'RecordArrays { points: [], shapes: [] }\n'
        'RecordBatch.Items { records: [Choice.Some { item: 8 }, Choice.Some { item: 11 }] }\n'
        'RecordBatch.Items { records: [Choice.Some { item: 11 }, Choice.Some { item: 8 }] }\n'
    ),
}
KEYWORD_FIELDS = ('default', 'static', 'signed', 'volatile', 'register', 'unsigned',
                  'char', 'typedef', 'NULL', 'auto', 'goto', 'double')
RAW_MEMBER = re.compile(r'(?:\.|->)\s*(?:%s)\b' % '|'.join(KEYWORD_FIELDS))
RAW_DECLARATION = re.compile(r'^\s+[A-Za-z_][\w ]*\**\s+(?:%s)\s*;' % '|'.join(KEYWORD_FIELDS),
                             re.M)
HEADER_PROBE = r'''
#include "native_local_names.h"
#include <stdio.h>
#include <string.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "I fail at line %d\n", __LINE__); return 1; } } while (0)
struct probe { int __nl_kw_default; int x; };
int main(void) {
    static const char *keywords[] = {"default", "static", "signed", "volatile", "register",
        "unsigned", "char", "typedef", "auto", "goto", "double", "NULL", "true", "bool"};
    for (size_t i = 0; i < sizeof keywords / sizeof keywords[0]; ++i) {
        const char *mapped = nl_native_c_field_name(keywords[i]);
        CHECK(strncmp(mapped, "__nl_kw_", 8) == 0 && strcmp(mapped + 8, keywords[i]) == 0);
        /* One spelling policy: a field and a local of the same name agree. */
        CHECK(strcmp(mapped, nl_native_c_keyword_name(keywords[i])) == 0);
    }
    /* Every legal C member keeps its name, so existing layouts are unchanged. */
    static const char *ordinary[] = {"x", "value", "error", "default_value", "Static",
        "tv_sec", "__nl_kw_default", ""};
    for (size_t i = 0; i < sizeof ordinary / sizeof ordinary[0]; ++i)
        CHECK(nl_native_c_field_name(ordinary[i]) == ordinary[i]);
    CHECK(nl_native_c_field_name(NULL) == NULL);
    struct probe p = { .__nl_kw_default = 3, .x = 4 };
    CHECK(p.__nl_kw_default + p.x == 7);
    puts("NATIVE-FIELD-NAMES-OK");
    return 0;
}
'''


class NativeCKeywordFields(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='nano-c-keyword-fields-')
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def run_checked(self, args, timeout=300, cwd=ROOT, env=None):
        result = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True,
                                text=True, timeout=timeout, env=env)
        self.assertEqual(result.returncode, 0,
                         f'{args}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}')
        return result

    def build_native(self, name):
        fixture = FIXTURES / name
        stem = self.work / fixture.stem
        sentinel = b'I retain my previous native product.\n'
        stem.write_bytes(sentinel)
        self.run_checked([ROOT / 'bin/nanoc_c', fixture, '-o', stem, '--keep-c'])
        self.assertNotEqual(stem.read_bytes(), sentinel)
        text = Path(str(stem) + '.c').read_text()
        self.assertIn('__nl_kw_', text)
        self.assertIsNone(RAW_MEMBER.search(text), RAW_MEMBER.search(text))
        self.assertIsNone(RAW_DECLARATION.search(text), RAW_DECLARATION.search(text))
        return fixture, stem

    def test_header_maps_only_c_keywords(self):
        source, binary = self.work / 'probe.c', self.work / 'probe'
        source.write_text(HEADER_PROBE)
        cc = os.environ.get('CC', 'cc')
        self.run_checked([cc, '-std=c99', '-Wall', '-Wextra', '-Werror', '-pedantic',
                          '-I', ROOT / 'src', source, '-o', binary])
        self.assertEqual(self.run_checked([binary], timeout=10).stdout,
                         'NATIVE-FIELD-NAMES-OK\n')

    def test_keyword_fields_build_and_match_vm(self):
        for name, expected in VM_PARITY.items():
            with self.subTest(fixture=name):
                fixture, stem = self.build_native(name)
                native = self.run_checked([stem], timeout=10)
                self.assertEqual(native.stdout, expected)
                module = Path(str(stem) + '.nvm')
                self.run_checked([ROOT / 'bin/nano_virt', fixture, '-o', module])
                vm = self.run_checked([ROOT / 'bin/nano_vm', module], timeout=10)
                self.assertEqual(vm.stdout, native.stdout)
                if name == 'to_string.nano':
                    interpreted = self.run_checked([ROOT / 'bin/nano', fixture], timeout=10)
                    self.assertEqual(interpreted.stdout, expected)
                    text = Path(str(stem) + '.c').read_text()
                    self.assertIn('v.__nl_kw_default', text)
                    self.assertIn('u.data.Small.__nl_kw_volatile', text)
                    self.assertIn('"default: "', text)

    def test_imported_record_uses_same_c_members_as_provider(self):
        fixture = FIXTURES / 'imported_private_prefix.nano'
        binary = self.work / fixture.stem
        build = self.run_checked([ROOT / 'bin/nanoc_c', fixture, '-o', binary,
                                  '--keep-c', '--verbose'], cwd=self.work)
        retained = re.findall(r'^  C source kept at: (.+)$', build.stdout, re.M)
        self.assertEqual(len(retained), 1, build.stdout)
        provider = (self.work / retained[0]).read_text()
        importer = binary.with_suffix('.c').read_text()
        declaration = re.compile(r'^struct \w*SharedFields \{\n[^}]+\};', re.M)
        provider_record = declaration.search(provider)
        importer_record = declaration.search(importer)
        self.assertIsNotNone(provider_record)
        self.assertIsNotNone(importer_record)
        self.assertEqual(provider_record[0], importer_record[0])

        module = binary.with_suffix('.nvm')
        self.run_checked([ROOT / 'bin/nano_virt', fixture, '-o', module])
        vm = self.run_checked([ROOT / 'bin/nano_vm', module], timeout=10)
        native = self.run_checked([binary], timeout=10)
        self.assertEqual(vm.stdout, '17\n25\n37\nSharedFields { default: 17, __nl_kw_default: 25 }\n')
        self.assertEqual(native.stdout, vm.stdout)

    def test_extern_records_use_c_member_names(self):
        header = self.work / 'foreign.h'
        header.write_text('''#include <stdint.h>
typedef struct { int64_t __nl_kw_default; } nl_ForeignFields;
enum { nl_ForeignShape_TAG_Small = 0 };
typedef struct { int64_t __nl_kw_default; } nl_ForeignShape_Small;
typedef struct { int tag; union { nl_ForeignShape_Small Small; } data; } nl_ForeignShape;
''')
        source = self.work / 'foreign.nano'
        source.write_text('''extern struct ForeignFields { __nl_kw_default: int }
extern union ForeignShape { Small { __nl_kw_default: int } }

fn main() -> int {
    let fields: ForeignFields = ForeignFields { __nl_kw_default: 29 }
    (println fields.__nl_kw_default)
    let shape: ForeignShape = ForeignShape.Small { __nl_kw_default: 41 }
    match shape {
        Small(payload) => { (println payload.__nl_kw_default) }
    }
    return 0
}

shadow main { assert (== (main) 0) }
''')
        env = os.environ.copy()
        env['NANO_CFLAGS'] = (env.get('NANO_CFLAGS', '') +
                              ' -D_GNU_SOURCE -include ' + shlex.quote(str(header)))
        binary = self.work / 'foreign'
        self.run_checked([ROOT / 'bin/nanoc_c', source, '-o', binary], env=env)
        self.assertEqual(self.run_checked([binary], timeout=10).stdout, '29\n41\n')

    def test_target_c_keyword_bindings_and_fields_match_vm(self):
        fixture = FIXTURES / 'c_source.nano'
        source, binary, module = (self.work / name for name in
                                  ('keyword.c', 'keyword', 'keyword.nvm'))
        self.run_checked([ROOT / 'bin/nanoc_c', '--target', 'c', fixture, '-o', source])
        self.run_checked([os.environ.get('CC', 'cc'), '-std=c11', '-pedantic-errors',
                          source, '-o', binary, '-lm'])
        self.run_checked([ROOT / 'bin/nano_virt', fixture, '-o', module])
        vm = self.run_checked([ROOT / 'bin/nano_vm', module], timeout=10)
        native = self.run_checked([binary], timeout=10)
        self.assertEqual(vm.stdout, '22\n8\n9\n9\n')
        self.assertEqual(native.stdout, vm.stdout)


if __name__ == '__main__':
    unittest.main()
