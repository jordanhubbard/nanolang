"""I require unsafe context for direct extern calls on both C-seed routes."""

from pathlib import Path
import tempfile
import unittest

from tests.native_process import run_captured


ROOT = Path(__file__).resolve().parents[1]
PRODUCERS = (
    ('nanoc_c', (), 'native'),
    ('nano_virt', ('--emit-nvm',), 'module.nvm'),
)
EXTERN = 'extern fn get_argc() -> int\n'
MAIN = 'fn main() -> int {\n'
PRIOR = b'prior product\0'
REFUSALS = {
    'statement': EXTERN + MAIN + '    (get_argc)\n    return 0\n}\n',
    'return': EXTERN + MAIN + '    return (get_argc)\n}\n',
    'binding': EXTERN + MAIN + '    let count: int = (get_argc)\n    return count\n}\n',
    'argument': EXTERN + MAIN + '    (println (get_argc))\n    return 0\n}\n',
    'await_return': EXTERN + MAIN + '    return await (get_argc)\n}\n',
    'await_binding': EXTERN + MAIN + '    let count: int = await (get_argc)\n    return count\n}\n',
    'await_argument': EXTERN + MAIN + '    (println await (get_argc))\n    return 0\n}\n',
    'global': EXTERN + 'let count: int = (get_argc)\n' + MAIN + '    return count\n}\n',
    'qualified': 'module "foreign.nano" as foreign\n' + MAIN + '    return (foreign.get_argc)\n}\n',
    'after_unsafe': EXTERN + MAIN + '    unsafe { (get_argc) }\n    return (get_argc)\n}\n',
}
AUTHORIZED = '''    (get_argc)
    let count: int = (get_argc)
    return (- (id await (get_argc)) count)
'''
HELPER = '''fn id(value: int) -> int { return value }
shadow id { assert (== (id 42) 42) }
'''
MAIN_SHADOW = 'shadow main { assert (== (main) 0) }\n'


class ExternUnsafeContext(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix='nano-extern-context-')
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.source = self.work / 'extern_context.nano'

    def compile(self, producer, flags, output):
        return run_captured(
            [ROOT / 'bin' / producer, self.source, *flags, '-o', output],
            cwd=ROOT, build=True, timeout=120,
        )

    def test_refuse_at_call_and_keep_prior_product(self):
        (self.work / 'foreign.nano').write_text('pub ' + EXTERN)
        for case, source in REFUSALS.items():
            self.source.write_text(source)
            callee = 'foreign.get_argc' if case == 'qualified' else 'get_argc'
            call_offset = source.rindex(f'({callee})')
            line = source.count('\n', 0, call_offset) + 1
            column = call_offset - source.rfind('\n', 0, call_offset)
            for producer, flags, name in PRODUCERS:
                with self.subTest(case=case, producer=producer):
                    output = self.work / name
                    output.write_bytes(PRIOR)
                    result = self.compile(producer, flags, output)
                    diagnostic = result.stderr.decode()
                    self.assertNotEqual(result.returncode, 0, diagnostic)
                    self.assertIn("I require an unsafe block or unsafe module for the call "
                                  f"to extern function '{callee}'.", diagnostic)
                    excerpt = f'{line}| {source.splitlines()[line - 1]}'
                    caret = ' ' * (len(f'{line}| ') + column - 1) + '^'
                    self.assertIn(f'{excerpt}\n{caret}', diagnostic)
                    self.assertEqual(output.read_bytes(), PRIOR)

    def test_authorized_calls_publish_and_run(self):
        sources = {
            'block': EXTERN + HELPER + MAIN + '    unsafe {\n' + AUTHORIZED + '    }\n}\n',
            'module': 'unsafe module extern_context\n' + EXTERN + HELPER + MAIN + AUTHORIZED + '}\n',
        }
        for case, source in sources.items():
            self.source.write_text(source + MAIN_SHADOW)
            for producer, flags, name in PRODUCERS:
                with self.subTest(case=case, producer=producer):
                    output = self.work / f'{case}-{name}'
                    result = self.compile(producer, flags, output)
                    self.assertEqual(result.returncode, 0, result.stderr.decode())
                    command = [ROOT / 'bin' / 'nano_vm', output] if flags else [output]
                    run = run_captured(command, cwd=ROOT, timeout=60)
                    self.assertEqual(run.returncode, 0, run.stderr.decode())


if __name__ == '__main__':
    unittest.main()
