"""I preserve exact bridge arguments and release independent JSON responses."""
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import sys
import tempfile
import unittest
from tests import test_collection_aot as collections
from tests import test_native_projection_width as support
from tests import test_native_stringbuilder as builder
from tests import test_native_record_variant as variants

ROOT = Path(__file__).resolve().parents[1]
SIGNATURES = {
    'nl_pybridge_init':'int string int', 'nl_pybridge_request':'string string string',
    'nl_pybridge_import':'int string', 'nl_pybridge_call':'string int string string string',
    'nl_pybridge_get':'string int string', 'nl_pybridge_set':'int int string string',
    'nl_pybridge_release':'int int', 'nl_pybridge_ping':'string',
    'nl_pybridge_sysinfo':'string', 'nl_pybridge_deps':'string', 'nl_pybridge_shutdown':'void',
    'mpl_init':'int int', 'mpl_render_png':'string string int', 'mpl_shutdown':'void',
}
OWNED = [name for name, sig in SIGNATURES.items() if sig.startswith('string')]


class NativePybridge(unittest.TestCase):
    checked = classmethod(support.NativeProjectionWidth.checked.__func__)
    compile = classmethod(builder.NativeStringBuilder.compile.__func__)
    paired = variants.NativeRecordVariant.paired
    collection_main_arguments = "0, NULL"
    command = collections.CollectionAot.command
    native_product = collections.CollectionAot.native_product
    library = collections.CollectionAot.library
    module = collections.CollectionAot.module
    translate = collections.CollectionAot.translate
    build = collections.CollectionAot.build
    imports = builder.NativeStringBuilder.imports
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


    @classmethod
    def setUpClass(cls):
        retained = os.environ.get('NANO_PYBRIDGE_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve(); cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='native-pybridge-')
            cls.addClassCleanup(cls.temporary.cleanup); cls.work = Path(cls.temporary.name)
        cls.operations, cls.products = [], {}
        cls.cc = shlex.split(os.environ.get('CC', 'cc'))
        cls.backend_env = dict(os.environ)
        home = cls.work/'home'; home.mkdir()
        for req in [b'[]', b'[\"matplotlib\"]']:
            h = 1469598103934665603
            for c in req: h = ((h ^ c)*1099511628211) & ((1<<64)-1)
            binary = home/'.nanolang/python/venvs'/f'{h:016x}'/'bin';binary.mkdir(parents=True)
            (binary/'python').symlink_to(sys.executable)
        cls.backend_env.update(HOME=str(home), NANOLANG_PYBRIDGE_HELPER=str(ROOT/'tools/nanolang_pybridge.py'))
        cls.backend_env.pop('PYBRIDGE_PRIVILEGED', None)
        (cls.work/'backend-environment.json').write_text(json.dumps({
            'python':sys.executable, 'helper':str(ROOT/'tools/nanolang_pybridge.py'),
            'requirements':'[]', 'provisioning':'I preprovision an isolated empty-requirements interpreter; I test no package installation.',
            'privileged':False},indent=2)+'\n')

    def program(self, library):
        body = '''PUSH_STR req
PUSH_I64 0
CALL_EXTERN 0
PUSH_I64 1
EQ
ASSERT
PUSH_STR op
PUSH_STR params
CALL_EXTERN 1
STORE_LOCAL 0
PUSH_STR module
CALL_EXTERN 2
PUSH_I64 701
EQ
ASSERT
PUSH_I64 701
PUSH_STR method
PUSH_STR args
PUSH_STR kwargs
CALL_EXTERN 3
STORE_LOCAL 1
PUSH_I64 701
PUSH_STR attr
CALL_EXTERN 4
STORE_LOCAL 2
PUSH_I64 701
PUSH_STR attr
PUSH_STR value
CALL_EXTERN 5
PUSH_I64 1
EQ
ASSERT
CALL_EXTERN 7
POP
CALL_EXTERN 8
POP
CALL_EXTERN 9
POP
PUSH_I64 701
CALL_EXTERN 6
PUSH_I64 1
EQ
ASSERT
CALL_EXTERN 10
PUSH_I64 7
CALL_EXTERN 11
PUSH_I64 1
EQ
ASSERT
PUSH_STR spec
PUSH_I64 9
CALL_EXTERN 12
STORE_LOCAL 3
CALL_EXTERN 13
'''
        for index in range(4):body += 'LOAD_LOCAL '+str(index)+'\nPUSH_STR expected\nEQ\nASSERT\n'
        strings = {'req':'[]','op':'ping','params':'{"x":3}','module':'math','method':'sqrt',
                   'args':'[9]','kwargs':'{"distinct":4}','attr':'pi','value':'123',
                   'spec':'{"title":"independent"}','expected':'owned snapshot'}
        return self.imports(library,SIGNATURES)+''.join('.string '+k+' '+json.dumps(v)+'\n' for k,v in strings.items())+\
            '.entry main\n.function main 0 4 0 int 1\n'+body+'PUSH_I64 0\nRET\n.end\n'

    def test_exact_mixed_arguments_and_cleanup_vm_native(self):
        source = self.work/'exact-provider.c'
        text = r'''#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static int released, rendered;
static const char *owned(void) {return strdup("owned snapshot");}
int64_t nl_pybridge_init(const char *r,int64_t p){assert(!strcmp(r,"[]")&&p==0);return 1;}
const char *nl_pybridge_request(const char *o,const char *p){assert(!strcmp(o,"ping")&&!strcmp(p,"{\"x\":3}"));return owned();}
int64_t nl_pybridge_import(const char *m){assert(!strcmp(m,"math"));return 701;}
const char *nl_pybridge_call(int64_t h,const char*m,const char*a,const char*k){assert(h==701&&!strcmp(m,"sqrt")&&!strcmp(a,"[9]")&&!strcmp(k,"{\"distinct\":4}"));return owned();}
const char *nl_pybridge_get(int64_t h,const char*a){assert(h==701&&!strcmp(a,"pi"));return owned();}
int64_t nl_pybridge_set(int64_t h,const char*a,const char*v){assert(h==701&&!strcmp(a,"pi")&&!strcmp(v,"123"));return 1;}
int64_t nl_pybridge_release(int64_t h){assert(h==701&&released==6);return 1;}
const char *nl_pybridge_ping(void){return owned();}
const char *nl_pybridge_sysinfo(void){return owned();}
const char *nl_pybridge_deps(void){return owned();}
void nl_pybridge_shutdown(void){assert(released==6);}
int64_t mpl_init(int64_t p){assert(p==7);return 1;}
const char *mpl_render_png(const char*s,int64_t i){assert(!strcmp(s,"{\"title\":\"independent\"}")&&i==9);rendered++;return owned();}
void mpl_shutdown(void){assert(released==7&&rendered==1);}
'''
        for name in OWNED:
            text += 'void '+name+'__nano_string_release_v1(const char *p){assert(p);free((void*)p);released++;}\n'
        source.write_text(text)
        for sanitized in [False,True]:
            label = 'exact-'+str(sanitized)
            library = self.library(label,[source],sanitized=sanitized,extra=['-D_GNU_SOURCE'])
            module = self.module(label,self.program(library))
            if not sanitized: self.command(label+'-vm',[ROOT/'bin/nano_vm',module])
            else:
                generated = self.translate(label,module)
                for opt in ['-O0','-O2']:
                    native = self.build(label,generated,opt)
                    self.command(label+opt,[native],env={**os.environ,'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1'})

    def test_actual_unprivileged_provider_and_owned_errors(self):
        source = self.work/'actual-provider.c'
        source.write_text(r'''#include "modules/pybridge/pybridge.h"
#include "src/cJSON.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
static cJSON *result(const char *text) {
 cJSON *root=cJSON_Parse(text);assert(root);assert(!cJSON_GetObjectItem(root,"error"));return root;
}
int main(void) {
 const char *old=getenv("HOME");assert(old);char *saved=strdup(old);assert(saved);
 char long_home[5000];memset(long_home,'x',sizeof(long_home)-1);long_home[sizeof(long_home)-1]=0;
 assert(setenv("HOME",long_home,1)==0);assert(nl_pybridge_init("[]",0)==0);
 assert(setenv("HOME",saved,1)==0);free(saved);
 const char *before=nl_pybridge_ping();cJSON *root=cJSON_Parse(before);assert(root&&cJSON_GetObjectItem(root,"error"));cJSON_Delete(root);
 assert(nl_pybridge_init("[]",0)==1);assert(nl_pybridge_init("[]",0)==1);
 int64_t math=nl_pybridge_import("math"),types=nl_pybridge_import("types");assert(math>0&&types>0&&math!=types);
 const char *called=nl_pybridge_call(math,"sqrt","[9]","{}");root=result(called);
 cJSON *value=cJSON_GetObjectItem(cJSON_GetObjectItem(root,"result"),"value");assert(cJSON_IsNumber(value)&&value->valuedouble==3);cJSON_Delete(root);
 const char *got=nl_pybridge_get(math,"pi");root=result(got);value=cJSON_GetObjectItem(cJSON_GetObjectItem(root,"result"),"value");assert(cJSON_IsNumber(value)&&value->valuedouble>3.14);cJSON_Delete(root);
 assert(nl_pybridge_set(types,"nanolang_owned_test","123")==1);
 const char *set=nl_pybridge_get(types,"nanolang_owned_test");root=result(set);value=cJSON_GetObjectItem(cJSON_GetObjectItem(root,"result"),"value");assert(cJSON_IsNumber(value)&&value->valuedouble==123);cJSON_Delete(root);
 const char *denied=nl_pybridge_request("eval","{\"code\":\"1+1\"}");root=cJSON_Parse(denied);assert(root&&cJSON_GetObjectItem(root,"error"));cJSON_Delete(root);
 for(int i=0;i<20;i++){
 const char *p=nl_pybridge_ping();root=result(p);cJSON_Delete(root);nl_pybridge_ping__nano_string_release_v1(p);
 p=nl_pybridge_sysinfo();root=result(p);cJSON_Delete(root);nl_pybridge_sysinfo__nano_string_release_v1(p);
 p=nl_pybridge_deps();root=result(p);cJSON_Delete(root);nl_pybridge_deps__nano_string_release_v1(p);
 }
 assert(nl_pybridge_release(math)==1);assert(nl_pybridge_release(types)==1);nl_pybridge_shutdown();nl_pybridge_shutdown();
 root=result(called);cJSON_Delete(root);root=result(got);cJSON_Delete(root);root=result(set);cJSON_Delete(root);
 nl_pybridge_ping__nano_string_release_v1(before);nl_pybridge_call__nano_string_release_v1(called);
 nl_pybridge_get__nano_string_release_v1(got);nl_pybridge_get__nano_string_release_v1(set);nl_pybridge_request__nano_string_release_v1(denied);
 return 0;
}
''')
        for opt in ['-O0','-O2']:
            native=self.work/('actual-provider'+opt)
            self.command('actual-build'+opt,[*self.cc,'-std=c99','-D_GNU_SOURCE',opt,'-g','-Wall','-Wextra','-Werror',
                '-I.','-Isrc','-fsanitize=address,undefined','-fno-sanitize-recover=all',source,
                ROOT/'modules/pybridge/pybridge.c',ROOT/'src/cJSON.c','-lm','-o',native])
            self.command('actual-run'+opt,[native],env={**self.backend_env,'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1'})

    def test_actual_matplotlib_private_backend_and_owned_errors(self):
        probe=self.work/'mpl-probe.c'
        probe.write_text(r'''#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "src/cJSON.h"
int64_t mpl_init(int64_t);
const char *mpl_render_png(const char*,int64_t);
void mpl_shutdown(void);
void mpl_render_png__nano_string_release_v1(const char*);
int main(void){
 const char *before=mpl_render_png("{}",1);cJSON *root=cJSON_Parse(before);
 assert(root&&cJSON_GetObjectItem(root,"error"));cJSON_Delete(root);
 assert(mpl_init(0)==1);
 const char *invalid=mpl_render_png("null",0);root=cJSON_Parse(invalid);
 assert(root&&cJSON_GetObjectItem(root,"error"));cJSON_Delete(root);
 mpl_shutdown();mpl_shutdown();
 root=cJSON_Parse(before);assert(root&&cJSON_GetObjectItem(root,"error"));cJSON_Delete(root);
 root=cJSON_Parse(invalid);assert(root&&cJSON_GetObjectItem(root,"error"));cJSON_Delete(root);
 mpl_render_png__nano_string_release_v1(before);mpl_render_png__nano_string_release_v1(invalid);return 0;}
''')
        for opt in ['-O0','-O2']:
            native=self.work/('mpl-probe'+opt)
            self.command('mpl-build'+opt,[*self.cc,'-std=c99','-D_GNU_SOURCE',opt,'-g','-Wall','-Wextra','-Werror',
                '-I.','-Isrc','-Imodules/pybridge','-fsanitize=address,undefined','-fno-sanitize-recover=all',probe,
                ROOT/'modules/pybridge_matplotlib/pybridge_matplotlib.c',ROOT/'src/cJSON.c','-lm','-o',native])
            self.command('mpl-run'+opt,[native],env={**self.backend_env,'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1'})

    def test_active_source_backend_without_guarded_init_success(self):
        original = (ROOT/'tests/test_pybridge_full.nano').read_text()
        guard = '    if (not ok) {\n        return 0\n    }'
        self.assertIn(guard, original)
        active = original.replace(guard, '    assert ok')
        before = '    (pybridge_shutdown)\n    return 0'
        self.assertIn(before, active)
        active = active.replace(before, '''    let mut count: int = 0
    while (< count 8000) {
        let temporary: string = (str_concat "bridge-churn-" (int_to_string count))
        assert (> (str_length temporary) 10)
        set count (+ count 1)
    }
    let retained: Json = (pybridge_extract_result_object call_resp)
    assert (object_has retained "value")
    (free retained)
    (pybridge_shutdown)
    return 0''')
        old = dict(os.environ)
        try:
            os.environ.clear(); os.environ.update(self.backend_env)
            self.paired(active, 'active-full', collections=True)
        finally:
            os.environ.clear(); os.environ.update(old)

    def test_minimal_integer_adapter_and_changed_hash(self):
        marker=self.work/'hash.called';source=self.work/'hash-provider.c'
        source.write_text('#include <stdint.h>\n#include <stdio.h>\nint64_t mpl_init(int64_t p){FILE*f=fopen('+json.dumps(str(marker))+',"w");if(f)fclose(f);return p==7;}\n')
        library=self.library('hash-provider',[source])
        module=self.module('hash-provider',self.imports(library,{'mpl_init':'int int'})+
            '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 7\nCALL_EXTERN 0\nPUSH_I64 1\nEQ\nASSERT\nPUSH_I64 0\nRET\n.end\n')
        native=self.build('hash-provider',self.translate('hash-provider',module),'-O1')
        self.command('hash-valid',[native]);self.assertTrue(marker.exists());marker.unlink()
        raw=library.read_bytes();library.with_name('hash-provider-before'+library.suffix).write_bytes(raw)
        library.write_bytes(raw+b'changed provider hash')
        result=self.command('hash-refuse',[native],expected=None)
        self.assertEqual(result.returncode,-signal.SIGABRT);self.assertFalse(marker.exists())

    def test_owned_cleanup_missing_or_from_dependency_refuses_before_call(self):
        for dependent in [False,True]:
            label='cleanup-'+str(dependent);marker=self.work/(label+'.called')
            source=self.work/(label+'.c')
            body='#include <stdio.h>\n#include <stdlib.h>\nconst char *nl_pybridge_get(long h,const char*a){(void)h;(void)a;FILE*f=fopen('+json.dumps(str(marker))+',"w");if(f)fclose(f);abort();}\n'
            extra=[]
            if dependent:
                dep=self.work/(label+'-dependency.c');dep.write_text('int anchor(void){return 1;}\nvoid nl_pybridge_get__nano_string_release_v1(const char*p){(void)p;}\n')
                lib=self.library(label+'-dependency',[dep]);extra=[lib,'-Wl,-rpath,'+str(self.work)]
                body+='extern int anchor(void);\nint force(void){return anchor();}\n'
            source.write_text(body);lib=self.library(label,[source],extra=extra)
            module=self.module(label,self.imports(lib,{'nl_pybridge_get':'string int string'})+
                '.string attr "x"\n.entry main\n.function main 0 0 0 int 1\nPUSH_I64 1\nPUSH_STR attr\nCALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
            native=self.build(label,self.translate(label,module),'-O1')
            result=self.command(label+'-refuse',[native],expected=None)
            self.assertEqual(result.returncode,-signal.SIGABRT);self.assertFalse(marker.exists())


if __name__ == '__main__':unittest.main()
