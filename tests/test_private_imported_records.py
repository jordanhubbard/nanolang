"""I verify record visibility before publishing native code or NanoISA."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests.native_process import run_captured


ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = """\
pub /* exported */
struct Visible { value: int }
struct Hidden { secret: int }

pub fn reveal() -> Hidden {
    return Hidden { secret: 7 }
}
shadow reveal {
    let value: Hidden = (reveal)
    assert (== value.secret 7)
}

pub fn read_inside() -> int {
    let value: Hidden = (reveal)
    return value.secret
}
shadow read_inside { assert (== (read_inside) 7) }
"""
HEADER = 'module "payload.nano" as payload\n'
CONTROL = """\
fn main() -> int {
    let visible: payload.Visible = payload.Visible { value: 35 }
    let answer: int = (+ visible.value (payload.read_inside))
    (println answer)
    return 0
}
shadow main { assert (== (main) 0) }
"""
REFUSALS = {
    'local annotation': ('', 'let h: payload.Hidden = (payload.reveal) (println 42)'),
    'nested parameter annotation': (
        'fn take(items: array<payload.Hidden>) -> int { return (array_length items) }\n'
        'shadow take { assert (== (take []) 0) }\n',
        '(println 42)',
    ),
    'literal': ('', 'let h = payload.Hidden { secret: 1 } (println 42)'),
    'field read': ('', 'let h = (payload.reveal) (println h.secret)'),
    'field read with a local namesake': (
        'struct Hidden { secret: int }\n',
        'let h = (payload.reveal) (println h.secret)',
    ),
}


class PrivateImportedRecords(unittest.TestCase):
    def test_record_visibility_and_prior_publication(self):
        producers = [
            ('C seed', [ROOT / 'bin/nanoc_c'], []),
            ('NanoVirt', [ROOT / 'bin/nano_virt'], ['--emit-nvm']),
        ]
        if seed := os.environ.get('NANOLANG_VISIBILITY_TEST_SEED'):
            producers.append(('NanoLang', [ROOT / 'bin/nano_vm', seed, '--'], ['--emit-nvm']))
        for producer, command, flags in producers:
            for declared in [False, True]:
                with self.subTest(producer=producer, declared_owner=declared), \
                        tempfile.TemporaryDirectory(prefix='private-record-') as name:
                    work = Path(name)
                    exporter = 'module defining_owner\n' if declared else ''
                    (work / 'payload.nano').write_text(exporter + PAYLOAD)
                    importer = ('module consuming_owner\n' if declared else '') + HEADER
                    source = work / 'main.nano'
                    product = work / ('product.nvm' if flags else 'product')
                    compile_command = [*command, source, *flags, '-o', product]

                    source.write_text(importer + CONTROL)
                    build = run_captured(compile_command, cwd=ROOT, build=True, timeout=600)
                    self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
                    prior = product.read_bytes()
                    execute = [ROOT / 'bin/nano_vm', product] if flags else [product]
                    run = subprocess.run(execute, cwd=ROOT, capture_output=True, timeout=60)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(run.stdout, b'42\n')

                    for case, (declarations, body) in REFUSALS.items():
                        with self.subTest(case=case):
                            source.write_text(importer + declarations
                                              + f'fn main() -> int {{ {body} return 0 }}\n'
                                              + 'shadow main { assert (== (main) 0) }\n')
                            check = run_captured(compile_command, cwd=ROOT, build=True, timeout=600)
                            diagnostic = check.stdout + check.stderr
                            self.assertNotEqual(check.returncode, 0, diagnostic)
                            self.assertIn(b'E009', diagnostic)
                            self.assertIn(b"private record '", diagnostic)
                            self.assertIn(b'Hidden', diagnostic)
                            self.assertEqual(product.read_bytes(), prior)


if __name__ == '__main__':
    unittest.main()
