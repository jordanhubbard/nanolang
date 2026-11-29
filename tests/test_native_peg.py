"""I preserve PEG contexts, inputs and uniquely owned capture snapshots."""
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
SIGNATURES = {'nl_peg_compile':'opaque string', 'nl_peg_match':'int opaque string',
              'nl_peg_captures':'array opaque string', 'nl_peg_free':'void opaque'}


class NativePeg(unittest.TestCase):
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
        retained = os.environ.get('NANO_PEG_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve()
            cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='native-peg-')
            cls.addClassCleanup(cls.temporary.cleanup)
            cls.work = Path(cls.temporary.name)
        cls.operations, cls.products = [], {}
        cls.cc = shlex.split(os.environ.get('CC', 'cc'))

    def test_original_and_active_capture_lifetimes(self):
        self.paired((ROOT/'tests/test_std_peg.nano').read_text(),'original')
        self.paired((ROOT/'tests/fixtures/native_peg.nano').read_text(),'lifetime',collections=True)

    def test_every_signature_and_namespace_refusal(self):
        for name, signature in SIGNATURES.items():
            fields = signature.split()
            changes = [['string' if fields[0] != 'string' else 'int', *fields[1:]], [*fields, 'int']]
            for i, tag in enumerate(fields[1:],1):
                changed = fields.copy()
                changed[i] = 'int' if tag != 'int' else 'string'
                changes.append(changed)
            for number, changed in enumerate(changes):
                with self.subTest(name=name,mutation=number):
                    label = name+'-'+str(number)
                    module = self.module(label,self.imports(Path('/absent/provider.so'),{name:' '.join(changed)})+
                        '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
                    output = self.work/(label+'.c')
                    output.write_bytes(b'prior C\0')
                    self.command(label+'-refuse',[ROOT/'bin/nvm2c',module,'-o',output],expected=None)
                    self.assertEqual(output.read_bytes(),b'prior C\0')
            label = name+'-builtin'
            module = self.module(label,'.import "" '+json.dumps(name)+' '+signature+'\n'+
                '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
            output = self.work/(label+'.c')
            output.write_bytes(b'prior C\0')
            self.command(label+'-refuse',[ROOT/'bin/nvm2c',module,'-o',output],expected=None)
            self.assertEqual(output.read_bytes(),b'prior C\0')

    def test_capture_provider_cleanup_and_c_compatibility(self):
        source = self.work/'provider-probe.c'
        source.write_text(r'''#include "modules/std/peg/peg.h"
#include <assert.h>
#include <string.h>
#include <stdlib.h>
int main(void) {
    int local=0;
    assert(!nl_peg_captures__nano_array_release_v1(NULL));
    assert(!nl_peg_captures__nano_array_release_v1(&local));
    DynArray *plain=dyn_array_new(ELEM_STRING);
    assert(!nl_peg_captures__nano_array_release_v1(plain));gc_release(plain);
    void *peg=nl_peg_compile("([a-z]+) \":\" ([0-9]+)");assert(peg);
    char input[]="word:42";
    DynArray *result=nl_peg_captures(peg,input);assert(result&&result->length==2);
    memset(input,'x',sizeof(input)-1);nl_peg_free(peg);
    assert(!strcmp(dyn_array_get_string(result,0),"word"));
    assert(!strcmp(dyn_array_get_string(result,1),"42"));
    gc_retain(result);assert(!nl_peg_captures__nano_array_release_v1(result));gc_release(result);
    result->length=-1;assert(!nl_peg_captures__nano_array_release_v1(result));result->length=2;
    result->elem_type=ELEM_INT;assert(!nl_peg_captures__nano_array_release_v1(result));result->elem_type=ELEM_STRING;
    assert(nl_peg_captures__nano_array_release_v1(result));
    assert(!nl_peg_captures__nano_array_release_v1(result));
    result=nl_peg_captures(NULL,NULL);assert(result&&result->length==0);
    assert(nl_peg_captures__nano_array_release_v1(result));
    peg=nl_peg_compile("[a-z]+");assert(peg);
    result=nl_peg_captures(peg,"123");assert(result&&result->length==0);
    assert(nl_peg_captures__nano_array_release_v1(result));
    result=nl_peg_captures(peg,"word");assert(result&&result->length==0);
    gc_release(result);nl_peg_free(peg);
    peg=nl_peg_compile("([a-z]+)");assert(peg);
    result=nl_peg_captures(peg,"word");assert(result&&result->length==1);
    free((void*)dyn_array_get_string(result,0));gc_release(result);nl_peg_free(peg);
    assert(nl_peg_compile("[")==NULL);
    assert(nl_peg_match(NULL,"x")==-1);nl_peg_free(NULL);
    assert(gc_get_stats().num_objects==0);gc_shutdown();return 0;
}
''')
        for opt in ['-O0','-O2']:
            native = self.work/('provider-probe'+opt)
            self.command('provider-build'+opt,[*self.cc,'-std=c99','-D_GNU_SOURCE',opt,'-g','-Wall','-Wextra','-Werror',
                '-I.','-Isrc','-fsanitize=address,undefined','-fno-sanitize-recover=all',source,
                ROOT/'modules/std/peg/peg.c',*[ROOT/p for p in collections.RUNTIME],'-lm','-o',native])
            self.command('provider-run'+opt,[native],env={**os.environ,'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1'})

    def test_capture_marker_release_and_origin_before_call(self):
        for mode in ['missing-marker','wrong-marker','missing-release','foreign-release']:
            marker = self.work/(mode+'.called')
            source = self.work/(mode+'.c')
            body = '#include "runtime/dyn_array.h"\n#include <stdlib.h>\n#include <stdio.h>\n'
            body += 'void *nl_peg_compile(const char *p){(void)p;return NULL;}\n'
            body += 'DynArray *nl_peg_captures(void *p,const char*s){(void)p;(void)s;FILE*f=fopen('+json.dumps(str(marker))+',"w");if(f)fclose(f);abort();}\n'
            if mode != 'missing-marker':
                body += 'const uint32_t nl_peg_captures__nano_array_abi='+('2' if mode=='wrong-marker' else '1')+';\n'
            release = 'bool nl_peg_captures__nano_array_release_v1(void*p){(void)p;return true;}\n'
            extra = []
            if mode=='foreign-release':
                dep = self.work/(mode+'-dependency.c')
                dep.write_text('#include <stdbool.h>\nint dependency_anchor(void){return 1;}\n'+release)
                library = self.library(mode+'-dependency',[dep])
                body += 'extern int dependency_anchor(void);\nint keep_dependency(void){return dependency_anchor();}\n'
                extra = [library,'-Wl,-rpath,'+str(self.work)]
            elif mode!='missing-release':
                body += release
            source.write_text(body)
            library = self.library(mode,[source],extra=extra)
            module = self.module(mode,self.imports(library,{'nl_peg_compile':'opaque string','nl_peg_captures':'array opaque string'})+
                '.string text "x"\n.entry main\n.function main 0 0 0 int 1\nPUSH_STR text\nCALL_EXTERN 0\nPUSH_STR text\nCALL_EXTERN 1\nPOP\nPUSH_I64 0\nRET\n.end\n')
            native = self.build(mode,self.translate(mode,module),'-O1')
            result = self.command(mode+'-refuse',[native],expected=None)
            self.assertEqual(result.returncode,-signal.SIGABRT)
            self.assertIn(b'I stopped at a native invariant',result.stderr)
            self.assertNotIn(b'ERROR: AddressSanitizer',result.stderr)
            self.assertFalse(marker.exists())

    def test_minimal_opaque_constructor_and_changed_hash(self):
        marker = self.work/'hash.called'
        source = self.work/'hash-provider.c'
        source.write_text('#include <stdio.h>\n#include <stdlib.h>\nvoid *nl_peg_compile(const char*p){(void)p;FILE*f=fopen('+json.dumps(str(marker))+',"w");if(f)fclose(f);return NULL;}\n')
        library = self.library('hash-provider',[source])
        module = self.module('hash-provider',self.imports(library,{'nl_peg_compile':'opaque string'})+
            '.string pattern "x"\n.entry main\n.function main 0 0 0 int 1\nPUSH_STR pattern\nCALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
        native = self.build('hash-provider',self.translate('hash-provider',module),'-O1')
        self.command('hash-valid',[native]);self.assertTrue(marker.exists());marker.unlink()
        raw=library.read_bytes();library.with_name('hash-provider-before'+library.suffix).write_bytes(raw)
        library.write_bytes(raw+b'changed provider hash')
        result=self.command('hash-refuse',[native],expected=None)
        self.assertEqual(result.returncode,-signal.SIGABRT);self.assertFalse(marker.exists())


if __name__ == '__main__':
    unittest.main()
