"""I snapshot borrowed readline text and bind only its fifteen exact wrappers."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import tempfile
import unittest
from tests import test_collection_aot as collections
from tests import test_native_stringbuilder as builder
from tests import test_native_projection_width as support
from tests import test_native_record_variant as variants
from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
SIGNATURES = {
    'rl_readline_wrapper': 'string string', 'rl_hit_eof_wrapper': 'int',
    'rl_raw_getline_wrapper': 'string string', 'rl_add_history_wrapper': 'void string',
    'rl_clear_history_wrapper': 'void', 'rl_history_length_wrapper': 'int',
    'rl_history_get_wrapper': 'string int', 'rl_initialize_wrapper': 'int',
    'rl_cleanup_wrapper': 'void', 'rl_input_available_wrapper': 'int',
    'rl_set_prompt_wrapper': 'void string', 'rl_read_history_wrapper': 'int string',
    'rl_write_history_wrapper': 'int string', 'rl_stifle_history_wrapper': 'void int',
    'rl_append_history_wrapper': 'int int string',
}


class NativeReadline(unittest.TestCase):
    checked = classmethod(support.NativeProjectionWidth.checked.__func__)
    compile = classmethod(builder.NativeStringBuilder.compile.__func__)
    command = collections.CollectionAot.command
    native_product = collections.CollectionAot.native_product
    library = collections.CollectionAot.library
    module = collections.CollectionAot.module
    translate = collections.CollectionAot.translate
    build = collections.CollectionAot.build
    imports = builder.NativeStringBuilder.imports
    paired = variants.NativeRecordVariant.paired
    collection_main_arguments = '0, NULL'

    @classmethod
    def setUpClass(cls):
        retained = os.environ.get('NANO_READLINE_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve()
            cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='native-readline-')
            cls.addClassCleanup(cls.temporary.cleanup)
            cls.work = Path(cls.temporary.name)
        cls.operations, cls.products = [], {}
        cls.cc = shlex.split(os.environ.get('CC', 'cc'))

    def with_input(self, label, argv, data, *, timeout=60, expected=0, env=None):
        path = self.work/(label+'.input')
        path.write_bytes(data)
        argv = list(map(str, argv))
        with path.open('rb') as stream:
            result = run_captured(argv, cwd=ROOT, stdin=stream, timeout=timeout, env=env)
        (self.work/(label+'.stdout')).write_bytes(result.stdout)
        (self.work/(label+'.stderr')).write_bytes(result.stderr)
        self.operations.append({'label': label, 'argv': argv, 'returncode': result.returncode,
            'input_sha256': hashlib.sha256(data).hexdigest(), 'timeout_seconds': timeout})
        (self.work/'operations.json').write_text(json.dumps(self.operations, indent=2)+'\n')
        self.assertEqual(result.returncode, expected, result.stderr.decode(errors='replace'))
        return result

    def source_routes(self, name, body, data):
        source = self.work/(name+'.nano')
        source.write_text('module "modules/readline/readline.nano" as rl\nfn main() -> int {\n'+body+
            '\nreturn 0\n}\nshadow main { assert (== (main) 0) }\n')
        for producer in ['nanoc_c', 'nano_virt']:
            output = self.work/(name+'-'+producer+('.nvm' if producer == 'nano_virt' else ''))
            flags = ['--emit-nvm'] if producer == 'nano_virt' else []
            self.with_input(name+'-'+producer+'-produce', [ROOT/'bin'/producer, source, *flags, '-o', output], data, timeout=120)
            if producer == 'nanoc_c':
                self.with_input(name+'-c-native', [output], data)
            else:
                self.checked([ROOT/'bin/nano_vm', '--verify-only', output])
                self.with_input(name+'-vm', [ROOT/'bin/nano_vm', output], data)
                generated = self.translate(name, output)
                native = self.work/(name+'-native')
                self.compile(generated, native)
                self.with_input(name+'-native', [native], data,
                    env={**os.environ, 'NANO_VM': '/absent', 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1'})

    def test_raw_snapshots_blank_eof_crlf_and_original_chunk_limit(self):
        self.source_routes('raw', '''
let first: string = (rl.rl_raw_getline "")
let second: string = (rl.rl_raw_getline "")
let blank: string = (rl.rl_raw_getline "")
assert (not (rl.rl_hit_eof))
let crlf: string = (rl.rl_raw_getline "")
let chunk: string = (rl.rl_raw_getline "")
let tail: string = (rl.rl_raw_getline "")
assert (== (rl.rl_raw_getline "") "")
assert (rl.rl_hit_eof)
(rl.rl_cleanup)
assert (== first "first")
assert (== second "second")
assert (== blank "")
assert (== crlf "crlf")
assert (== (str_length chunk) 4095)
assert (== (str_length tail) 905)
''', b'first\nsecond\n\ncrlf\r\n'+b'x'*5000+b'\n')

    def test_core_read_snapshots_survive_replacement_eof_and_cleanup(self):
        self.source_routes('core', '''
let first: string = (rl.rl_readline "")
let second: string = (rl.rl_readline "")
let blank: string = (rl.rl_readline "")
assert (not (rl.rl_hit_eof))
assert (== (rl.rl_readline "") "")
assert (rl.rl_hit_eof)
(rl.rl_cleanup)
(rl.rl_cleanup)
assert (== (rl.rl_initialize) 0)
(rl.rl_cleanup)
assert (== first "first")
assert (== second "second")
assert (== blank "")
''', b'first\nsecond\n\n')

    def test_history_snapshots_survive_clear_and_original_history_source(self):
        self.source_routes('history', '''
(rl.rl_clear_history)
(rl.rl_add_history "kept")
let kept: string = (rl.rl_history_get 0)
(rl.rl_clear_history)
assert (== (rl.rl_history_length) 0)
assert (== (rl.rl_history_get 0) "")
(rl.rl_cleanup)
assert (== kept "kept")
''', b'')
        source = ROOT/'tests/test_repl_history.nano'
        module = self.work/'original-history.nvm'
        self.with_input('original-history-produce', [ROOT/'bin/nano_virt', source, '--emit-nvm', '-o', module], b'', timeout=120)
        self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        self.with_input('original-history-vm', [ROOT/'bin/nano_vm', module], b'')
        native = self.work/'original-history'
        self.compile(self.translate('original-history', module), native)
        self.with_input('original-history-native', [native], b'', env={**os.environ, 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1'})

    def test_all_malformed_signatures_and_namespaces_preserve_output(self):
        for name, signature in SIGNATURES.items():
            fields = signature.split()
            changes = [['int' if fields[0] != 'int' else 'string', *fields[1:]], [*fields, 'int']]
            for i, tag in enumerate(fields[1:], 1):
                changed = fields.copy()
                changed[i] = 'string' if tag != 'string' else 'int'
                changes.append(changed)
            for number, changed in enumerate(changes):
                with self.subTest(name=name, mutation=number):
                    label = name+'-'+str(number)
                    module = self.module(label, self.imports(Path('/absent/provider.so'), {name: ' '.join(changed)})+
                        '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
                    output = self.work/(label+'.c')
                    output.write_bytes(b'prior C\0')
                    self.command(label+'-refuse', [ROOT/'bin/nvm2c', module, '-o', output], expected=None)
                    self.assertEqual(output.read_bytes(), b'prior C\0')
            label = name+'-builtin'
            module = self.module(label, '.import "" '+json.dumps(name)+' '+signature+'\n'+
                '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
            output = self.work/(label+'.c')
            output.write_bytes(b'prior C\0')
            self.command(label+'-refuse', [ROOT/'bin/nvm2c', module, '-o', output], expected=None)
            self.assertEqual(output.read_bytes(), b'prior C\0')

    def test_all_exact_wrappers_with_sanitized_provider(self):
        library = self.library('readline-provider', ['modules/readline/readline_helpers.c'], sanitized=True, extra=['-lreadline'])
        names = {name: i for i, name in enumerate(SIGNATURES)}
        def call(name): return 'CALL_EXTERN '+str(names[name])+'\n'
        def check(n): return 'PUSH_I64 '+str(n)+'\nEQ\nASSERT\n'
        history = str(self.work/'actual-history')
        text = self.imports(library, SIGNATURES)+'.string empty ""\n.string kept "kept"\n.string path '+json.dumps(history)+'\n'
        body = call('rl_initialize_wrapper')+check(0)+'PUSH_STR empty\n'+call('rl_set_prompt_wrapper')
        body += call('rl_clear_history_wrapper')+'PUSH_STR kept\n'+call('rl_add_history_wrapper')
        body += call('rl_history_length_wrapper')+check(1)+'PUSH_I64 0\n'+call('rl_history_get_wrapper')+'STORE_LOCAL 0\n'
        body += 'PUSH_STR path\n'+call('rl_write_history_wrapper')+check(0)
        body += 'PUSH_I64 1\nPUSH_STR path\n'+call('rl_append_history_wrapper')+check(0)
        body += call('rl_clear_history_wrapper')+'PUSH_STR path\n'+call('rl_read_history_wrapper')+check(0)
        body += 'PUSH_I64 1\n'+call('rl_stifle_history_wrapper')+call('rl_history_length_wrapper')+check(1)
        body += call('rl_input_available_wrapper')+'PUSH_I64 0\nGE\nASSERT\n'
        body += 'PUSH_STR empty\n'+call('rl_readline_wrapper')+'STR_LEN\n'+check(0)+call('rl_hit_eof_wrapper')+check(1)
        body += 'PUSH_STR empty\n'+call('rl_raw_getline_wrapper')+'STR_LEN\n'+check(0)
        body += call('rl_cleanup_wrapper')+'LOAD_LOCAL 0\nPUSH_STR kept\nEQ\nASSERT\nPUSH_I64 0\nRET\n'
        module = self.module('all-wrappers', text+'.entry main\n.function main 0 1 0 int 1\n'+body+'.end\n')
        generated = self.translate('all-wrappers', module)
        for optimization in ['-O0', '-O2']:
            native = self.build('all-wrappers', generated, optimization)
            self.with_input('all-wrappers-'+optimization, [native], b'', env={**os.environ, 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1'})

    def test_unknown_called_wrapper_preserves_output(self):
        module = self.module('unknown', self.imports(Path('/absent/provider.so'), {'rl_unknown_wrapper': 'int'})+
            '.entry main\n.function main 0 0 0 int 1\nCALL_EXTERN 0\nRET\n.end\n')
        output = self.work/'unknown.c'
        output.write_bytes(b'prior C\0')
        result = self.command('unknown-refuse', [ROOT/'bin/nvm2c', module, '-o', output], expected=None)
        self.assertIn(b'refuses CALL_EXTERN', result.stderr)
        self.assertEqual(output.read_bytes(), b'prior C\0')

    def test_returned_history_snapshot_survives_measured_collections(self):
        self.paired('''module "modules/readline/readline.nano" as rl
fn snapshot(text: string) -> string {
    (rl.rl_clear_history)
    (rl.rl_add_history text)
    let kept: string = (rl.rl_history_get 0)
    (rl.rl_cleanup)
    return kept
}
shadow snapshot { assert (== (snapshot "kept") "kept") }
fn churn(limit: int) -> int {
    let mut i: int = 0
    while (< i limit) {
        let text: string = (+ "readline-churn" (int_to_string i))
        assert (> (str_length text) 13)
        set i (+ i 1)
    }
    return i
}
shadow churn { assert (== (churn 3) 3) }
fn main() -> int {
    let kept: string = (snapshot (+ "ke" "pt"))
    assert (== (churn 8000) 8000)
    assert (== kept "kept")
    return 0
}
shadow main { assert (== (main) 0) }
''', 'history-collection', collections=True)

    def test_changed_provider_hash_refuses_before_foreign_execution(self):
        marker = self.work/'hash-provider.called'
        source = self.work/'hash-provider.c'
        source.write_text('#include <stdio.h>\n#include <stdint.h>\n'
            'int64_t rl_initialize_wrapper(void) { FILE *f=fopen('+json.dumps(str(marker))+
            ',"w"); if(f)fclose(f); return 0; }\n')
        library = self.library('hash-provider', [source])
        module = self.module('hash-provider', self.imports(library, {'rl_initialize_wrapper': 'int'})+
            '.entry main\n.function main 0 0 0 int 1\nCALL_EXTERN 0\nRET\n.end\n')
        generated = self.translate('hash-provider', module)
        native = self.build('hash-provider', generated, '-O1')
        self.with_input('hash-valid', [native], b'')
        self.assertTrue(marker.exists())
        marker.unlink()
        before = library.read_bytes()
        library.with_name('hash-provider-before'+library.suffix).write_bytes(before)
        library.write_bytes(before+b'changed artifact hash')
        result = self.with_input('hash-changed', [native], b'', expected=-signal.SIGABRT)
        self.assertIn(b'I stopped at a native invariant', result.stderr)
        self.assertNotIn(b'ERROR: AddressSanitizer', result.stderr)
        self.assertFalse(marker.exists())


if __name__ == '__main__':
    unittest.main()
