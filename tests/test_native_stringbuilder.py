"""I bind only the declared StringBuilder ABI and release owned provider text."""
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import tempfile
import unittest
from tests import test_collection_aot as collections
from tests import test_native_projection_width as support
from tests import test_native_record_variant as variants

ROOT = Path(__file__).resolve().parents[1]
SIGNATURES = {
    'nl_sb_new': 'opaque', 'nl_sb_with_capacity': 'opaque int',
    'nl_sb_append': 'void opaque string', 'nl_sb_append_char': 'void opaque int',
    'nl_sb_clear': 'void opaque', 'nl_sb_length': 'int opaque',
    'nl_sb_capacity': 'int opaque', 'nl_sb_to_string': 'string opaque', 'nl_sb_free': 'void opaque',
}


class NativeStringBuilder(unittest.TestCase):
    checked = classmethod(support.NativeProjectionWidth.checked.__func__)
    @classmethod
    def compile(cls, source, output):
        host_flags = ['-rdynamic', '-ldl'] if sys.platform.startswith('linux') else ['-Wl,-E'] if sys.platform.startswith('freebsd') else []
        cls.checked([*shlex.split(os.environ.get('CC', 'cc')), '-std=c11', '-O1', '-g',
            '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
            '-fno-sanitize-recover=all', source, ROOT/'bin/nano_aot_runtime.o', '-lm',
            *host_flags, '-o', output])

    paired = variants.NativeRecordVariant.paired
    collection_main_arguments = '0, NULL'
    command = collections.CollectionAot.command
    native_product = collections.CollectionAot.native_product
    library = collections.CollectionAot.library
    module = collections.CollectionAot.module
    translate = collections.CollectionAot.translate
    build = collections.CollectionAot.build
    run_native = collections.CollectionAot.run_native

    @classmethod
    def setUpClass(cls):
        retained = os.environ.get('NANO_STRINGBUILDER_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve()
            cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='native-stringbuilder-')
            cls.addClassCleanup(cls.temporary.cleanup)
            cls.work = Path(cls.temporary.name)
        cls.operations, cls.products = [], {}
        cls.cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC') or os.environ.get('CC', 'cc'))

    def imports(self, library, signatures=SIGNATURES):
        return ''.join('.import '+json.dumps(str(library))+' '+json.dumps(name)+' '+signature+
                       '\n.import_kind '+str(i)+' artifact\n' for i, (name, signature) in enumerate(signatures.items()))

    def test_original_sources_and_retained_snapshot(self):
        for name in ['test_import_aliasing', 'test_std_collections', 'test_std_lib_collections']:
            with self.subTest(name=name):
                self.paired((ROOT/'tests'/(name+'.nano')).read_text(), name)
        self.paired((ROOT/'tests/fixtures/native_stringbuilder.nano').read_text(), 'snapshot', collections=True)

    def test_exact_provider_vm_and_sanitized_native(self):
        indices = {name: i for i, name in enumerate(SIGNATURES)}
        def call(name): return 'CALL_EXTERN '+str(indices[name])+'\n'
        def integer(n): return 'PUSH_I64 '+str(n)+'\nEQ\nASSERT\n'
        body = call('nl_sb_new')+'STORE_LOCAL 0\nLOAD_LOCAL 0\n'+call('nl_sb_capacity')+integer(256)
        body += 'LOAD_LOCAL 0\nPUSH_STR kept\n'+call('nl_sb_append')
        body += 'LOAD_LOCAL 0\nPUSH_I64 33\n'+call('nl_sb_append_char')
        body += 'LOAD_LOCAL 0\n'+call('nl_sb_length')+integer(5)
        body += 'LOAD_LOCAL 0\n'+call('nl_sb_to_string')+'STORE_LOCAL 1\n'
        body += 'LOAD_LOCAL 0\n'+call('nl_sb_clear')+'LOAD_LOCAL 0\n'+call('nl_sb_length')+integer(0)
        body += 'LOAD_LOCAL 0\n'+call('nl_sb_free')+'LOAD_LOCAL 0\n'+call('nl_sb_length')+integer(0)
        body += 'LOAD_LOCAL 0\n'+call('nl_sb_free')
        body += 'PUSH_I64 1\n'+call('nl_sb_with_capacity')+'STORE_LOCAL 2\n'
        body += 'LOAD_LOCAL 2\n'+call('nl_sb_capacity')+integer(16)
        body += 'LOAD_LOCAL 0\nLOAD_LOCAL 2\nEQ\nNOT\nASSERT\n'
        body += 'LOAD_LOCAL 2\n'+call('nl_sb_free')+'LOAD_LOCAL 1\nPUSH_STR expected\nEQ\nASSERT\n'
        for sanitized in [False, True]:
            label = 'provider-'+str(sanitized)
            library = self.library(label, ['modules/std/collections/collections.c', *collections.RUNTIME], sanitized=sanitized)
            text = self.imports(library)+'.string kept "kept"\n.string expected "kept!"\n'
            text += '.entry main\n.function main 0 3 0 int 1\n'+body+'PUSH_I64 0\nRET\n.end\n'
            module = self.module(label, text)
            if not sanitized:
                self.command(label+'-vm', [ROOT/'bin/nano_vm', module])
            else:
                generated = self.translate(label, module)
                for optimization in ['-O0', '-O2']:
                    self.run_native(label+'-'+optimization, self.build(label, generated, optimization),
                        env={**os.environ, 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1'})

    def test_all_malformed_signatures_preserve_output(self):
        for name, signature in SIGNATURES.items():
            parts = signature.split()
            changes = [('result', ['string' if parts[0] != 'string' else 'int', *parts[1:]]),
                       ('arity', [*parts, 'int'])]
            for position, tag in enumerate(parts[1:], 1):
                changed = parts.copy()
                changed[position] = 'int' if tag != 'int' else 'string'
                changes.append(('parameter-'+str(position), changed))
            for label, fields in changes:
                with self.subTest(name=name, label=label):
                    module = self.module(name+'-'+label, self.imports(Path('/absent/provider.so'), {name: ' '.join(fields)})+
                        '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
                    output = self.work/(name+'-'+label+'.c')
                    output.write_bytes(b'prior C\0')
                    result = self.command(name+'-'+label+'-refuse', [ROOT/'bin/nvm2c', module, '-o', output], expected=None)
                    self.assertIn(b'refuses CALL_EXTERN', result.stderr)
                    self.assertEqual(output.read_bytes(), b'prior C\0')

    def test_changed_provider_hash_refuses_before_calling_it(self):
        marker = self.work/'hash-provider.called'
        source = self.work/'hash-provider-source.c'
        source.write_text('#define _GNU_SOURCE\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n'
            'void *nl_sb_new(void) { return NULL; }\n'
            'const char *nl_sb_to_string(void *p) { (void)p; FILE *f=fopen('+json.dumps(str(marker))+
            ',"w"); if(f)fclose(f); return strdup("owned"); }\n'
            'void nl_sb_to_string__nano_string_release_v1(const char *p) { free((void *)p); }\n')
        library = self.library('hash-provider', [source])
        module = self.module('hash-provider', self.imports(library,
            {'nl_sb_new': 'opaque', 'nl_sb_to_string': 'string opaque'})+
            '.entry main\n.function main 0 0 0 int 1\nCALL_EXTERN 0\nCALL_EXTERN 1\nSTR_LEN\nPUSH_I64 5\nEQ\nASSERT\nPUSH_I64 0\nRET\n.end\n')
        generated = self.translate('hash-provider', module)
        native = self.build('hash-provider', generated, '-O1')
        self.run_native('hash-provider-valid', native)
        self.assertTrue(marker.exists())
        marker.unlink()
        before = library.read_bytes()
        library.with_name('hash-provider-before'+library.suffix).write_bytes(before)
        library.write_bytes(before+b'private changed artifact hash')
        result = self.command('hash-provider-changed', [native], expected=None)
        self.assertEqual(result.returncode, -signal.SIGABRT)
        self.assertIn(b'I stopped at a native invariant', result.stderr)
        self.assertNotIn(b'ERROR: AddressSanitizer', result.stderr)
        self.assertFalse(marker.exists())

    def test_builtin_namespace_and_unknown_called_names_refuse(self):
        for name, signature in SIGNATURES.items():
            with self.subTest(name=name):
                module = self.module(name+'-builtin', '.import "" '+json.dumps(name)+' '+signature+'\n'+
                    '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
                output = self.work/(name+'-builtin.c')
                output.write_bytes(b'prior C\0')
                self.command(name+'-builtin-refuse', [ROOT/'bin/nvm2c', module, '-o', output], expected=None)
                self.assertEqual(output.read_bytes(), b'prior C\0')
        module = self.module('unknown-called', self.imports(Path('/absent/provider.so'), {'nl_sb_unknown': 'opaque'})+
            '.entry main\n.function main 0 0 0 int 1\nCALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
        output = self.work/'unknown-called.c'
        output.write_bytes(b'prior C\0')
        self.command('unknown-called-refuse', [ROOT/'bin/nvm2c', module, '-o', output], expected=None)
        self.assertEqual(output.read_bytes(), b'prior C\0')

    def test_owned_string_release_is_required_from_the_same_library(self):
        for dependent in [False, True]:
            label = 'release-'+str(dependent)
            marker = self.work/(label+'.called')
            body = '#include <stdio.h>\n#include <stdlib.h>\nvoid *nl_sb_new(void) { return NULL; }\n'
            body += 'const char *nl_sb_to_string(void *p) { (void)p; FILE *f=fopen('+json.dumps(str(marker))+',"w"); if(f)fclose(f); abort(); }\n'
            extra = []
            if dependent:
                dependency = self.work/(label+'-dependency.c')
                dependency.write_text('int dependency_anchor(void) { return 1; }\nvoid nl_sb_to_string__nano_string_release_v1(const char *p) { (void)p; }\n')
                dep = self.library(label+'-dependency', [dependency])
                body += 'extern int dependency_anchor(void);\nint force_dependency(void) { return dependency_anchor(); }\n'
                extra = [dep, '-Wl,-rpath,'+str(self.work)]
            source = self.work/(label+'-provider.c')
            source.write_text(body)
            library = self.library(label, [source], extra=extra)
            module = self.module(label, self.imports(library, {'nl_sb_new': 'opaque', 'nl_sb_to_string': 'string opaque'})+
                '.entry main\n.function main 0 0 0 int 1\nCALL_EXTERN 0\nCALL_EXTERN 1\nPOP\nPUSH_I64 0\nRET\n.end\n')
            generated = self.translate(label, module)
            result = self.run_native(label+'-refuse', self.build(label, generated, '-O1'), expected=None)
            self.assertEqual(result.returncode, -signal.SIGABRT)
            self.assertIn(b'I stopped at a native invariant', result.stderr)
            self.assertNotIn(b'ERROR: AddressSanitizer', result.stderr)
            self.assertFalse(marker.exists())


if __name__ == '__main__':
    unittest.main()
