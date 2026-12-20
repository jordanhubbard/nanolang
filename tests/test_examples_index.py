"""I keep docs/EXAMPLES_INDEX.md, the example docs and examples/ aligned (#1688).

The first test runs scripts/check_examples_index.py on the real tree. The
synthetic cases prove the checker notices each kind of drift instead of
passing vacuously. The last two run the v5.2.0 REPL session and NanoISA tour
when their binaries are built, and skip otherwise.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import check_examples_index as checker  # noqa: E402

INDEX = '''# My Examples Index

I have 2 `.nano` files under `examples/`: 1 at the directory root and 1 below category directories.

| Directory | `.nano` files | Track |
| --- | ---: | --- |
| `examples/` | 1 | root |
| `examples/language/` | 1 | learn |

1. `examples/language/nl_hello.nano`
'''


class ExamplesIndex(unittest.TestCase):
    def test_repository_is_aligned(self):
        run = subprocess.run([sys.executable, str(ROOT / 'scripts/check_examples_index.py')],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('examples index: aligned', run.stdout)

    def synthetic(self):
        directory = tempfile.TemporaryDirectory(prefix='examples-index-')
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / 'examples/language').mkdir(parents=True)
        (root / 'docs').mkdir()
        (root / 'examples/run.nano').write_text('fn main() -> int { return 0 }\n')
        (root / 'examples/language/nl_hello.nano').write_text('fn main() -> int { return 0 }\n')
        (root / 'examples/Makefile').write_text('SRC := language/nl_hello.nano\n')
        (root / 'examples/README.md').write_text('See `docs/EXAMPLES_INDEX.md`.\n')
        (root / 'docs/LEARNING_PATH.md').write_text('1. `examples/language/nl_hello.nano`\n')
        (root / 'docs/EXAMPLES_INDEX.md').write_text(INDEX)
        return root

    def problems(self, root):
        saved = checker.FEATURE_EXAMPLES
        checker.FEATURE_EXAMPLES = {}
        try:
            return [p for p in checker.check(root) if 'userguide/' not in p]
        finally:
            checker.FEATURE_EXAMPLES = saved

    def test_synthetic_tree_is_aligned(self):
        self.assertEqual(self.problems(self.synthetic()), [])

    def test_new_file_without_index_row_is_drift(self):
        root = self.synthetic()
        (root / 'examples/services').mkdir()
        (root / 'examples/services/client.nano').write_text(
            'service "nsi:nanolang/net" catalog 1 from "net.nsi.json"\n')
        found = self.problems(root)
        self.assertTrue(any('states 2 .nano files, disk has 3' in p for p in found), found)
        self.assertTrue(any('lacks `examples/services/`' in p for p in found), found)
        self.assertTrue(any('no `# Grants:` header' in p for p in found), found)

    def test_retired_file_still_cited_is_drift(self):
        root = self.synthetic()
        (root / 'examples/language/nl_hello.nano').unlink()
        found = self.problems(root)
        self.assertTrue(any('LEARNING_PATH.md: cites missing examples/language/nl_hello.nano' in p
                            for p in found), found)
        self.assertTrue(any('examples/Makefile: names missing language/nl_hello.nano' in p
                            for p in found), found)
        self.assertTrue(any('lists `examples/language/`, which has no .nano files' in p
                            for p in found), found)

    def test_feature_example_must_be_indexed(self):
        root = self.synthetic()
        (root / 'examples/language/nl_ownership_borrows.nano').write_text('fn main() -> int { return 0 }\n')
        saved = checker.FEATURE_EXAMPLES
        checker.FEATURE_EXAMPLES = {'ownership': ['examples/language/nl_ownership_borrows.nano']}
        try:
            found = checker.check(root)
        finally:
            checker.FEATURE_EXAMPLES = saved
        self.assertTrue(any('feature ownership: examples/language/nl_ownership_borrows.nano is not listed'
                            in p for p in found), found)

    def make_examples_target(self, target, binaries):
        missing = [b for b in binaries if not (ROOT / 'bin' / b).exists()]
        if missing:
            self.skipTest(f'{", ".join(missing)} not built')
        if not shutil.which('cc'):
            self.skipTest('no C compiler')
        env = dict(os.environ)
        env.pop('MAKEFLAGS', None)
        env.pop('MAKELEVEL', None)
        return subprocess.run(['make', '-s', '-C', str(ROOT / 'examples'), target],
                              capture_output=True, text=True, timeout=900, env=env)

    def test_repl_session_matches_expected(self):
        run = self.make_examples_target('repl-session', ['nanolang-repl'])
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('REPL session results match', run.stdout)

    def test_nanoisa_tour_backends_agree(self):
        run = self.make_examples_target('nanoisa-tour', ['nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa'])
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('native, nano_vm and nvm2c agree', run.stdout)
        self.assertEqual(run.stdout.count('result 42'), 3, run.stdout)


if __name__ == '__main__':
    unittest.main()
