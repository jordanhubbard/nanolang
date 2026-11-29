"""I preserve the shared process-capture contract in standalone native output."""
import json
import os
import shutil
import sys
from pathlib import Path
import tempfile
import unittest
from tests import test_native_projection_width as support
from tests import test_native_record_variant as variants

ROOT = Path(__file__).resolve().parents[1]


class NativeProcessCapture(unittest.TestCase):
    checked = classmethod(support.NativeProjectionWidth.checked.__func__)
    compile = classmethod(support.NativeProjectionWidth.compile.__func__)
    paired = variants.NativeRecordVariant.paired
    collection_main_arguments = '0, NULL'

    @classmethod
    def setUpClass(cls):
        retained = os.environ.get('NANO_PROCESS_CAPTURE_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve()
            cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='native-process-capture-')
            cls.addClassCleanup(cls.temporary.cleanup)
            cls.work = Path(cls.temporary.name)

    def test_original_source(self):
        self.paired((ROOT/'tests/test_process.nano').read_text(), 'original')

    def test_captured_fields_survive_collections(self):
        self.paired((ROOT/'tests/fixtures/native_process_capture.nano').read_text(), 'roots', collections=True)

    def test_long_command_and_simultaneous_large_streams(self):
        command = 'i=0; while [ "$i" -lt 8192 ]; do printf 0123456789abcdef; printf FEDCBA9876543210 >&2; i=$((i+1)); done; exit 7'
        text = '''fn check(command: string, expected_out: string, expected_err: string) -> void {
    let result: array<string> = (process_run command)
    assert (== (array_length result) 3)
    assert (== (at result 0) "7")
    assert (== (at result 1) expected_out)
    assert (== (at result 2) expected_err)
}
shadow check { (check "printf out; printf err >&2; exit 7" "out" "err") }
fn main() -> int {
    let mut padding: string = " "
    while (< (str_length padding) 16384) { set padding (+ padding padding) }
    (check (+ ": " (+ padding "; printf out; printf err >&2; exit 7")) "out" "err")
    let mut out: string = "0123456789abcdef"
    let mut err: string = "FEDCBA9876543210"
    while (< (str_length out) 131072) { set out (+ out out) set err (+ err err) }
    (check COMMAND out err)
    return 0
}
shadow main { assert (== (main) 0) }
'''.replace('COMMAND', json.dumps(command))
        self.paired(text, 'large-streams')

    def test_empty_signal_and_embedded_nul_results(self):
        text = '''fn inspect(command: string, expected_code: string, expected_out: string, expected_err: string) -> void {
    let result: array<string> = (process_run command)
    assert (== (array_length result) 3)
    assert (== (at result 0) expected_code)
    assert (== (at result 1) expected_out)
    assert (== (at result 2) expected_err)
}
shadow inspect { (inspect "exit 0" "0" "" "") }
fn main() -> int {
    (inspect "" "0" "" "")
    (inspect "kill -TERM $$" "-1" "" "")
    (inspect NUL_COMMAND "-1" "" "I could not read captured text (I reject embedded NUL bytes)")
    return 0
}
shadow main { assert (== (main) 0) }
'''.replace('NUL_COMMAND', json.dumps("printf 'a\\000b'"))
        self.paired(text, 'statuses')

    def test_capture_failures_interruptions_and_descriptor_cleanup(self):
        native = self.work/'capture-failures'
        self.checked(['cc', '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
            '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-Isrc/runtime',
            ROOT/'tests/native_process_capture_failure.c', '-o', native])
        result = self.checked([native], env={**os.environ, 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1'})
        self.assertEqual(result.stdout.count('I pass capture mode '), 14)
        self.assertIn('all three standard descriptors closed', result.stdout)

    def test_embedded_capture_source_matches_and_stale_source_refuses(self):
        header = (ROOT/'src/nanoisa/process_capture_source.h').read_text().splitlines()
        embedded = ''.join(json.loads(line) for line in header[2:-1])
        self.assertEqual(embedded, (ROOT/'src/runtime/process_capture_text.h').read_text())
        work = self.work/'source-parity'
        for name in ['scripts', 'src/runtime', 'src/nanoisa']:
            (work/name).mkdir(parents=True, exist_ok=True)
        for name in ['scripts/embed_process_capture.py', 'src/runtime/process_capture_text.h',
                     'src/nanoisa/process_capture_source.h']:
            shutil.copyfile(ROOT/name, work/name)
        command = [sys.executable, work/'scripts/embed_process_capture.py', '--check']
        self.checked(command)
        source = work/'src/runtime/process_capture_text.h'
        source.write_text(source.read_text()+'\n/* I am a private stale-source control. */\n')
        result = self.checked(command, expected=None)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('regeneration', result.stderr)

    def test_exact_vm_import_executes_the_capture_contract(self):
        for name in ['vm_process_run']:
            with self.subTest(name=name):
                text, module, generated, native = [self.work/(name+suffix) for suffix in ['.nasm','.nvm','.c','']]
                text.write_text('.import "" "'+name+'" array string\n'
                    '.string command "printf out; printf err >&2; exit 7"\n'
                    '.string status "7"\n.string out "out"\n.string err "err"\n'
                    '.entry main\n.function main 0 1 0 int 1\n'
                    'PUSH_STR command\nCALL_EXTERN 0\nSTORE_LOCAL 0\n'
                    'LOAD_LOCAL 0\nARR_LEN\nPUSH_I64 3\nEQ\nASSERT\n'+
                    ''.join('LOAD_LOCAL 0\nPUSH_I64 '+str(i)+'\nARR_GET\nPUSH_STR '+label+'\nEQ\nASSERT\n'
                            for i, label in enumerate(['status','out','err']))+
                    'PUSH_I64 0\nRET\n.end\n')
                self.checked([ROOT/'bin/nanoisa', 'asm', text, '-o', module])
                self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
                self.checked([ROOT/'bin/nano_vm', module])
                self.checked([ROOT/'bin/nvm2c', module, '-o', generated])
                self.compile(generated, native)
                self.checked([native], env={**os.environ, 'NANO_VM': '/absent',
                                           'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1'})

    def test_unlowered_name_retains_vm_and_native_refusal(self):
        text, module, output = [self.work/('unlowered'+suffix) for suffix in ['.nasm','.nvm','.c']]
        text.write_text('.import "" "process_run" array string\n.string command "exit 0"\n'
            '.entry main\n.function main 0 0 0 int 1\nPUSH_STR command\nCALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
        self.checked([ROOT/'bin/nanoisa', 'asm', text, '-o', module])
        self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        vm = self.checked([ROOT/'bin/nano_vm', module], expected=None)
        self.assertNotEqual(vm.returncode, 0)
        self.assertIn("function 'process_run' not found", vm.stderr)
        output.write_bytes(b'prior source\0')
        native = self.checked([ROOT/'bin/nvm2c', module, '-o', output], expected=None)
        self.assertNotEqual(native.returncode, 0)
        self.assertIn('refuses CALL_EXTERN', native.stderr)
        self.assertEqual(output.read_bytes(), b'prior source\0')

    def test_wrong_host_contracts_refuse_and_preserve_output(self):
        for name in ['vm_process_run']:
            for label, library, signature, kind in [
                ('parameter', '', 'array int', ''),
                ('result', '', 'string string', ''),
                ('arity', '', 'array', ''),
                ('namespace', 'foreign', 'array string', ''),
                ('artifact', '/absent/process.so', 'array string', '.import_kind 0 artifact\n')]:
                with self.subTest(name=name, label=label):
                    stem = name+'-'+label
                    text, module, output = [self.work/(stem+suffix) for suffix in ['.nasm','.nvm','.c']]
                    text.write_text('.import '+json.dumps(library)+' '+json.dumps(name)+' '+signature+'\n'+kind+
                        '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
                    self.checked([ROOT/'bin/nanoisa', 'asm', text, '-o', module])
                    self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
                    output.write_bytes(b'prior source\0')
                    result = self.checked([ROOT/'bin/nvm2c', module, '-o', output], expected=None)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('refuses CALL_EXTERN', result.stderr)
                    self.assertEqual(output.read_bytes(), b'prior source\0')


if __name__ == '__main__':
    unittest.main()
