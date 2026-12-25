"""I separate absent foreign declarations from actual foreign calls."""
import os
from pathlib import Path
import tempfile
import unittest
from tests import test_native_projection_width as support

ROOT = Path(__file__).resolve().parents[1]


class NativeUnusedImports(unittest.TestCase):
    checked = classmethod(support.NativeProjectionWidth.checked.__func__)
    compile = classmethod(support.NativeProjectionWidth.compile.__func__)

    @classmethod
    def setUpClass(cls):
        retained = os.environ.get('NANO_UNUSED_IMPORT_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve()
            cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='native-unused-import-')
            cls.addClassCleanup(cls.temporary.cleanup)
            cls.work = Path(cls.temporary.name)

    def test_original_declaration_only_sources(self):
        for name in ['test_opaque_basic', 'test_pub_extern_fn']:
            with self.subTest(name=name):
                module, generated, native = [self.work/(name+suffix) for suffix in ['.nvm', '.c', '']]
                self.checked([ROOT/'bin/nano_virt', ROOT/'tests'/(name+'.nano'), '--emit-nvm', '-o', module])
                self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
                self.checked([ROOT/'bin/nano_vm', module])
                self.checked([ROOT/'bin/nvm2c', module, '-o', generated])
                self.compile(generated, native)
                self.checked([native], env={**os.environ, 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1'})

    def test_called_unknown_imports_still_refuse_in_every_function(self):
        for unused_function in [False, True]:
            for artifact in [False, True]:
                with self.subTest(unused_function=unused_function, artifact=artifact):
                    stem = str(unused_function)+'-'+str(artifact)
                    text, module, output = [self.work/(stem+suffix) for suffix in ['.nasm', '.nvm', '.c']]
                    imports = '.import "/absent/provider.so" "absent_function" int\n.import_kind 0 artifact\n' if artifact else '.import "" "absent_function" int\n'
                    call = 'CALL_EXTERN 0\nRET\n'
                    body = '.entry main\n.function main 0 0 0 int 1\n'+('PUSH_I64 0\nRET\n' if unused_function else call)+'.end\n'
                    if unused_function:
                        body += '.function uncalled 0 0 0 int 1\n'+call+'.end\n'
                    text.write_text(imports+body)
                    self.checked([ROOT/'bin/nanoisa', 'asm', text, '-o', module])
                    self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
                    output.write_bytes(b'prior C\0')
                    result = self.checked([ROOT/'bin/nvm2c', module, '-o', output], expected=None)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('refuses CALL_EXTERN', result.stderr)
                    self.assertEqual(output.read_bytes(), b'prior C\0')

    def test_unused_artifact_declaration_needs_no_runtime_provider(self):
        text, module, output, native = [self.work/('unused-artifact'+suffix) for suffix in ['.nasm','.nvm','.c','']]
        text.write_text('.import "/absent/provider.so" "absent_function" int\n.import_kind 0 artifact\n'
                        '.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
        self.checked([ROOT/'bin/nanoisa', 'asm', text, '-o', module])
        self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        self.checked([ROOT/'bin/nano_vm', module])
        self.checked([ROOT/'bin/nvm2c', module, '-o', output])
        self.compile(output, native)
        self.checked([native])


if __name__ == '__main__':
    unittest.main()
