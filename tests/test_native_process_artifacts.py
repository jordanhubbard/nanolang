"""I copy owned process arrays, preserve child status and snapshot borrowed fd text."""
import json
import os
from pathlib import Path
import shlex
import signal
import tempfile
import unittest
from tests import test_collection_aot as collections
from tests import test_native_projection_width as support
from tests import test_native_record_variant as variants
from tests import test_native_stringbuilder as builder

ROOT = Path(__file__).resolve().parents[1]
SIGNATURES = {
    'nl_os_process_run': 'array string', 'nl_os_process_spawn': 'int string',
    'nl_os_process_is_running': 'int int', 'nl_os_process_wait': 'int int',
    'nl_os_process_kill_group': 'int int int', 'nl_os_process_spawn_with_pipes': 'array string',
    'nl_os_fd_read_available': 'string int', 'nl_os_fd_close': 'int int',
}


class NativeProcessArtifacts(unittest.TestCase):
    checked = classmethod(support.NativeProjectionWidth.checked.__func__)
    compile = classmethod(builder.NativeStringBuilder.compile.__func__)
    paired = variants.NativeRecordVariant.paired
    collection_main_arguments = '0, NULL'
    command = collections.CollectionAot.command
    native_product = collections.CollectionAot.native_product
    library = collections.CollectionAot.library
    module = collections.CollectionAot.module
    translate = collections.CollectionAot.translate
    build = collections.CollectionAot.build
    imports = builder.NativeStringBuilder.imports

    @classmethod
    def setUpClass(cls):
        retained = os.environ.get('NANO_PROCESS_ARTIFACT_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve()
            cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='native-process-artifacts-')
            cls.addClassCleanup(cls.temporary.cleanup)
            cls.work = Path(cls.temporary.name)
        cls.operations, cls.products = [], {}
        cls.cc = shlex.split(os.environ.get('CC', 'cc'))

    def test_original_sources_and_lifetimes(self):
        for name in ['test_launcher_capture', 'test_mac_exec_once', 'test_mac_exec_once_vm']:
            with self.subTest(name=name):
                self.paired((ROOT/'tests/unit'/(name+'.nano')).read_text(), name)
        fixture = ROOT/'tests/fixtures/native_process_artifacts.nano'
        self.paired(fixture.read_text(), 'lifetime', collections=True)
        output = self.work/'lifetime-c-seed'
        self.checked([ROOT/'bin/nanoc_c', fixture, '-o', output])
        self.checked([output])

    def test_all_signature_and_namespace_refusals(self):
        for name, signature in {**SIGNATURES, 'nl_os_system':'int string'}.items():
            fields = signature.split()
            changes = [['string' if fields[0] != 'string' else 'int', *fields[1:]], [*fields, 'int']]
            for i, tag in enumerate(fields[1:], 1):
                changed = fields.copy()
                changed[i] = 'int' if tag != 'int' else 'string'
                changes.append(changed)
            for number, changed in enumerate(changes):
                with self.subTest(name=name, mutation=number):
                    label = name+'-'+str(number)
                    declaration = ('.import "" '+json.dumps(name)+' '+' '.join(changed)+'\n') if name == 'nl_os_system' else self.imports(Path('/absent/provider.so'), {name:' '.join(changed)})
                    module = self.module(label, declaration+'.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
                    output = self.work/(label+'.c')
                    output.write_bytes(b'prior C\0')
                    result = self.command(label+'-refuse', [ROOT/'bin/nvm2c', module, '-o', output], expected=None)
                    self.assertIn(b'refuses CALL_EXTERN', result.stderr)
                    self.assertEqual(output.read_bytes(), b'prior C\0')
            label = name+'-namespace'
            declaration = self.imports(Path('/absent/provider.so'), {name:signature}) if name == 'nl_os_system' else '.import "" '+json.dumps(name)+' '+signature+'\n'
            module = self.module(label, declaration+'.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
            output = self.work/(label+'.c')
            output.write_bytes(b'prior C\0')
            self.command(label+'-refuse', [ROOT/'bin/nvm2c', module, '-o', output], expected=None)
            self.assertEqual(output.read_bytes(), b'prior C\0')

    def test_real_provider_cleanup_refusals_and_c_caller_compatibility(self):
        source = self.work/'provider-probe.c'
        source.write_text('''#define _POSIX_C_SOURCE 200809L
#include "modules/std/process.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    int local = 0;
    assert(!nl_os_process_run__nano_array_release_v1(NULL));
    assert(!nl_os_process_run__nano_array_release_v1(&local));
    DynArray *ordinary = dyn_array_new(ELEM_STRING);
    assert(!nl_os_process_run__nano_array_release_v1(ordinary));
    gc_release(ordinary);
    DynArray *result = nl_os_process_run("printf out; printf err >&2; exit 7");
    assert(result && result->length == 3);
    assert(!strcmp(dyn_array_get_string(result, 0), "7"));
    gc_retain(result);
    assert(!nl_os_process_run__nano_array_release_v1(result));
    gc_release(result);
    result->length = 2;
    assert(!nl_os_process_run__nano_array_release_v1(result));
    result->length = 3;
    result->elem_type = ELEM_INT;
    assert(!nl_os_process_run__nano_array_release_v1(result));
    result->elem_type = ELEM_STRING;
    assert(nl_os_process_run__nano_array_release_v1(result));
    assert(!nl_os_process_run__nano_array_release_v1(result));
    result = nl_os_process_spawn_with_pipes(NULL);
    assert(result && result->length == 3);
    for(int i=0;i<3;++i) assert(!strcmp(dyn_array_get_string(result,i),"-1"));
    assert(nl_os_process_spawn_with_pipes__nano_array_release_v1(result));
    result = nl_os_process_spawn_with_pipes("printf first; printf second >&2");
    assert(result && result->length == 3);
    int64_t pid = strtoll(dyn_array_get_string(result,0),NULL,10);
    int64_t out = strtoll(dyn_array_get_string(result,1),NULL,10);
    int64_t err = strtoll(dyn_array_get_string(result,2),NULL,10);
    assert(pid>0 && out>=0 && err>=0);
    assert(nl_os_process_spawn_with_pipes__nano_array_release_v1(result));
    assert(nl_os_process_wait(pid)==0);
    assert(!strcmp(nl_os_fd_read_available(out),"first"));
    assert(!strcmp(nl_os_fd_read_available(err),"second"));
    assert(nl_os_fd_close(out)==0 && nl_os_fd_close(err)==0);
    result = nl_os_process_run("true");
    for(int64_t i=0;i<result->length;++i) free((void*)dyn_array_get_string(result,i));
    gc_release(result);
    gc_shutdown();
    return 0;
}
''')
        for optimization in ['-O0','-O2']:
            native = self.work/('provider-probe'+optimization)
            self.command('provider-build'+optimization, [*self.cc, '-std=c99', optimization, '-g', '-Wall', '-Wextra', '-Werror',
                '-I.', '-Isrc', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', source,
                ROOT/'modules/std/process.c', *[ROOT/p for p in collections.RUNTIME], '-lm', '-o', native])
            self.command('provider-run'+optimization, [native], env={**os.environ, 'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1'})

    def test_marker_release_and_origin_required_before_call(self):
        for name in ['nl_os_process_run','nl_os_process_spawn_with_pipes']:
            for mode in ['missing-marker','wrong-marker','missing-release','foreign-release']:
                label = name+'-'+mode
                marker = self.work/(label+'.called')
                source = self.work/(label+'.c')
                body = '#include "runtime/dyn_array.h"\n#include <stdio.h>\n#include <stdlib.h>\n'
                body += 'DynArray *'+name+'(const char *s) { (void)s; FILE *f=fopen('+json.dumps(str(marker))+',"w"); if(f)fclose(f); abort(); }\n'
                if mode != 'missing-marker':
                    body += 'const uint32_t '+name+'__nano_array_abi = '+('2' if mode == 'wrong-marker' else '1')+';\n'
                extra = []
                release = 'bool '+name+'__nano_array_release_v1(void *p) { (void)p; return true; }\n'
                if mode == 'foreign-release':
                    dependency = self.work/(label+'-dependency.c')
                    dependency.write_text('#include <stdbool.h>\nint dependency_anchor(void){return 1;}\n'+release)
                    dep = self.library(label+'-dependency',[dependency])
                    body += 'extern int dependency_anchor(void);\nint keep_dependency(void){return dependency_anchor();}\n'
                    extra = [dep, '-Wl,-rpath,'+str(self.work)]
                elif mode != 'missing-release':
                    body += release
                source.write_text(body)
                library = self.library(label,[source],extra=extra)
                module = self.module(label,self.imports(library,{name:'array string'})+
                    '.string command "true"\n.entry main\n.function main 0 0 0 int 1\nPUSH_STR command\nCALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
                native = self.build(label,self.translate(label,module),'-O1')
                result = self.command(label+'-refuse',[native],expected=None)
                self.assertEqual(result.returncode,-signal.SIGABRT)
                self.assertIn(b'I stopped at a native invariant',result.stderr)
                self.assertNotIn(b'ERROR: AddressSanitizer',result.stderr)
                self.assertFalse(marker.exists())

    def test_changed_hash_and_scalar_only_binding(self):
        marker = self.work/'hash.called'
        source = self.work/'hash-provider.c'
        source.write_text('#include <stdint.h>\n#include <stdio.h>\nint64_t nl_os_fd_close(int64_t fd){(void)fd;FILE*f=fopen('+json.dumps(str(marker))+',"w");if(f)fclose(f);return -1;}\n')
        library = self.library('hash-provider',[source])
        module = self.module('hash-provider',self.imports(library,{'nl_os_fd_close':'int int'})+
            '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 -1\nCALL_EXTERN 0\nPUSH_I64 -1\nEQ\nASSERT\nPUSH_I64 0\nRET\n.end\n')
        native = self.build('hash-provider',self.translate('hash-provider',module),'-O1')
        self.command('hash-valid',[native])
        self.assertTrue(marker.exists())
        marker.unlink()
        raw = library.read_bytes()
        library.with_name('hash-provider-before'+library.suffix).write_bytes(raw)
        library.write_bytes(raw+b'changed artifact hash')
        result = self.command('hash-refuse',[native],expected=None)
        self.assertEqual(result.returncode,-signal.SIGABRT)
        self.assertFalse(marker.exists())


if __name__ == '__main__':
    unittest.main()
