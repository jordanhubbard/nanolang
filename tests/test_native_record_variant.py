"""I retain constructor-proved record payloads without widening ordinary fields."""
import hashlib
import os
import shlex
from pathlib import Path
import tempfile
import unittest

from tests import test_native_projection_width as support

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT/'tests/fixtures/native_record_variant.nano'


class NativeRecordVariant(unittest.TestCase):
    checked = classmethod(support.NativeProjectionWidth.checked.__func__)
    compile = classmethod(support.NativeProjectionWidth.compile.__func__)

    @classmethod
    def setUpClass(cls):
        retained = os.environ.get('NANO_RECORD_VARIANT_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve()
            cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='native-record-variant-')
            cls.addClassCleanup(cls.temporary.cleanup)
            cls.work = Path(cls.temporary.name)

    def paired(self, text, name, *, collections=False):
        work = self.work/name
        work.mkdir()
        source, module, generated, native = [work/n for n in ['source.nano','program.nvm','program.c','program']]
        source.write_text(text)
        self.checked([ROOT/'bin/nano_virt', source, '--emit-nvm', '-o', module])
        self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        self.checked([ROOT/'bin/nano_vm', module])
        self.checked([ROOT/'bin/nvm2c', module, '-o', generated])
        if collections:
            marker = 'static void nmap_collect(void) {\n'
            body = generated.read_text()
            self.assertIn(marker, body)
            instrumented = work/'collections.c'
            instrumented.write_text('#define main fixture_main\n'+body.replace(marker,
                'static size_t collections;\n'+marker+'    ++collections;\n')+
                '\n#undef main\nint main(void) { int status = fixture_main();\n'
                '    if (collections < 2) { abort(); }\n    return status;\n}\n')
            self.compile(instrumented,native)
        else:
            self.compile(generated,native)
        self.checked([native],env={**os.environ,'NANO_VM':'/absent','ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1'})

    def test_original_import_and_binary_fixtures(self):
        for fixture in (
            "tests/test_all_imports.nano",
            "tests/test_std_modules_env_process_fs_binary.nano",
            "tests/selfhost/test_std_modules_env_fs_binary.nano",
        ):
            with self.subTest(fixture=fixture):
                source = ROOT / fixture
                work = self.work / source.stem
                work.mkdir()
                module = work / "program.nvm"
                generated = work / "program.c"
                native = work / "program"
                before = source.read_bytes()
                self.checked([ROOT / "bin/nano_virt", fixture, "--emit-nvm", "-o", module])
                bytecode = module.read_bytes()
                (work / "inputs.sha256").write_text(
                    f"{hashlib.sha256(before).hexdigest()}  {fixture}\n"
                    f"{hashlib.sha256(bytecode).hexdigest()}  {module.name}\n"
                )
                self.checked([ROOT / "bin/nano_vm", "--verify-only", module])
                vm = self.checked([ROOT / "bin/nano_vm", module])
                self.checked([ROOT / "bin/nvm2c", module, "-o", generated])
                self.compile(generated, native)
                result = self.checked([native], env={
                    **os.environ,
                    "NANO_VM": "/absent",
                    "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                    "UBSAN_OPTIONS": "halt_on_error=1",
                })
                self.assertEqual(result.stdout, vm.stdout)
                self.assertEqual(result.stderr, "")
                self.assertEqual(module.read_bytes(), bytecode)
                self.assertEqual(source.read_bytes(), before)

    def test_record_string_both_return_orders_and_lifetimes(self):
        text = FIXTURE.read_text()
        first = '    if ok { return Answer.Ok { value: Row { value: 42, text: (+ "ke" "pt") } } }\n    return Answer.Err { error: (+ "err" "or") }'
        second = '    if (not ok) { return Answer.Err { error: (+ "err" "or") } }\n    return Answer.Ok { value: Row { value: 42, text: (+ "ke" "pt") } }'
        self.assertIn(first,text)
        for reverse in [False,True]:
            with self.subTest(reverse=reverse):
                self.paired(text.replace(first,second)if reverse else text,str(reverse),collections=True)

    def test_record_with_each_existing_scalar_member(self):
        text = FIXTURE.read_text()
        for kind, value in [('int','17'),('bool','true'),('float','1.25')]:
            with self.subTest(kind=kind):
                changed = text.replace('Err { error: string }','Err { error: '+kind+' }')
                changed = changed.replace('(+ "err" "or")',value)
                changed = changed.replace('(== error.error "error")','(== error.error '+value+')')
                changed = changed.replace('Err(error) => (str_length error.error)',
                                          'Err(error) => (decode_scalar error.error)')
                changed += ('\nfn decode_scalar(value: '+kind+') -> int {\n'
                    'if (== value '+value+') { return 5 } return -1 }\n'
                    'shadow decode_scalar { assert (== (decode_scalar '+value+') 5) }\n')
                self.paired(changed,kind)

    def test_record_and_existing_integer_array_member(self):
        self.paired('struct Row { value: int }\nunion Mixed { Record { value: Row }, Numbers { value: array<int> }, Text { value: string } }\nfn choose(which: int) -> Mixed {\n    if (== which 0) { return Mixed.Record { value: Row { value: 42 } } }\n    if (== which 1) { return Mixed.Numbers { value: [3, 7] } }\n    return Mixed.Text { value: "hello" }\n}\nshadow choose { assert (== (inspect (choose 0)) 42) }\nfn inspect(value: Mixed) -> int {\n    return match value {\n        Record(row) => row.value.value\n        Numbers(items) => (+ (array_length items.value) (at items.value 1))\n        Text(text) => (str_length text.value)\n    }\n}\nshadow inspect { assert (== (inspect (choose 1)) 9) assert (== (inspect (choose 2)) 5) }\nfn main() -> int {\n    assert (== (inspect (choose 0)) 42)\n    assert (== (inspect (choose 1)) 9)\n    assert (== (inspect (choose 2)) 5)\n    return 0\n}\nshadow main { assert (== (main) 0) }\n', 'record-array-scalar')

    def test_callable_targets_survive_nested_record_payloads(self):
        self.paired('struct Callback { apply: fn(int)->int }\nunion CallableResult { Ok { value: Callback }, Err { error: string } }\nfn increment(value: int) -> int { return (+ value 1) }\nshadow increment { assert (== (increment 41) 42) }\nfn callback(ok: bool) -> CallableResult {\n    if ok { return CallableResult.Ok { value: Callback { apply: increment } } }\n    return CallableResult.Err { error: "error" }\n}\nshadow callback { assert (== (invoke (callback true)) 42) }\nfn invoke(value: CallableResult) -> int {\n    match value { Ok(item) => { let selected: fn(int)->int = item.value.apply return (selected 41) } Err(error) => { return (str_length error.error) } }\n}\nshadow invoke { assert (== (invoke (callback false)) 5) }\nfn main() -> int {\n    assert (== (invoke (callback true)) 42)\n    assert (== (invoke (callback false)) 5)\n    return 0\n}\nshadow main { assert (== (main) 0) }\n', 'record-callable')

    def test_record_only_variant_return_and_argument_boundaries(self):
        self.paired('struct Row { value: int }\nunion Maybe { Some { value: Row }, None {} }\nfn read(row: Row) -> int { return row.value }\nshadow read { assert (== (read Row { value: 7 }) 7) }\nfn unwrap(value: Maybe) -> Row {\n    return match value { Some(item) => item.value None(empty) => Row { value: 0 } }\n}\nshadow unwrap { assert (== (read (unwrap Maybe.Some { value: Row { value: 42 } })) 42) }\nfn consume(value: Maybe) -> int {\n    return match value { Some(item) => (read item.value) None(empty) => (read Row { value: 0 }) }\n}\nshadow consume { assert (== (consume Maybe.None {}) 0) }\nfn main() -> int {\n    assert (== (read Row { value: 7 }) 7)\n    assert (== (read (unwrap Maybe.Some { value: Row { value: 42 } })) 42)\n    assert (== (consume Maybe.Some { value: Row { value: 42 } }) 42)\n    return 0\n}\nshadow main { assert (== (main) 0) }\n', 'record-boundaries')

    def test_boxed_unknown_payload_refuses_and_preserves_output(self):
        source, module, output = [self.work/('unknown'+suffix) for suffix in ['.nasm','.nvm','.c']]
        source.write_text('.types 1 0 0\n.entry main\n'
            '.function choose 1 1 0 union 1\nLOAD_LOCAL 0\nJMP_FALSE other\n'
            'PUSH_I64 42\nAGG_PACK 0 0 0 1\nAGG_PACK 1 0 0 1\nRET\n'
            'other:\nPUSH_VOID\nAGG_PACK 1 0 1 1\nRET\n.end\n'
            '.function main 0 0 0 int 1\nPUSH_BOOL 1\nCALL choose\nPOP\nPUSH_I64 0\nRET\n.end\n')
        self.checked([ROOT/'bin/nanoisa','asm',source,'-o',module])
        self.checked([ROOT/'bin/nano_vm','--verify-only',module])
        self.checked([ROOT/'bin/nano_vm',module])
        output.write_bytes(b'prior source\0')
        result = self.checked([ROOT/'bin/nvm2c',module,'-o',output],expected=None)
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(output.read_bytes(),b'prior source\0')
        self.assertIn('proved producers',result.stderr)

    def test_exact_and_unknown_graph_boundaries(self):
        source = ROOT/'tests/native_record_variant_shape_probe.c'
        native = self.work/'shape-probe'
        self.checked([*shlex.split(os.environ.get('CC', 'cc')), '-std=c11','-O1','-g','-Wall','-Wextra','-Werror',
            '-fsanitize=address,undefined','-fno-sanitize-recover=all','-Isrc/nanoisa',
            source,ROOT/'src/nanoisa/nvm2c_shape.c','-o',native])
        self.checked([native],env={**os.environ,'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1'})


if __name__ == '__main__':
    unittest.main()
