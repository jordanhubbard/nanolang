"""I check that my Make compiler plan retains the original GCC regression profiles."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts import fast_gate


class FastGateTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('make'), 'I need Make.')
    def test_make_preview_disables_recursive_and_forced_recipes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'Makefile.gnu').write_text(
                'all:\n\t+$(MAKE) child\n\t+touch forced\nchild:\n\t+touch recursive\n')
            with patch.object(fast_gate, 'ROOT', root):
                plan = fast_gate.make_preview('cc', ['all'])
            self.assertIn('make child', plan)
            self.assertIn('touch forced', plan)
            self.assertFalse((root / 'forced').exists())
            self.assertFalse((root / 'recursive').exists())

    def test_recipe_parser_keeps_multiple_inputs_and_macro_operands(self):
        compiler = 'cc'
        preview = ('if true; then\n'
                   'cc -Werror -D DATA=file.c -include src/ast.h \\\n'
                   '    -o obj/check tests/test_parser.c src/parser.c -pthread -l crypto; \\\n'
                   'fi\n'
                   'CC="cc" python3 harness.py test.c\n')
        commands = list(fast_gate.recipe_commands(compiler, preview))
        self.assertEqual(len(commands), 1)
        flags, sources = fast_gate.compile_profile(commands[0])
        self.assertEqual(flags, ['-Werror', '-D', 'DATA=file.c', '-include', 'src/ast.h', '-pthread'])
        self.assertEqual(sources, ['tests/test_parser.c', 'src/parser.c'])

    @unittest.skipUnless(shutil.which('make') and shutil.which('cc'), 'I need Make and a C compiler.')
    def test_current_make_plan_covers_the_two_reported_regressions(self):
        compiler = shutil.which('cc')
        with tempfile.TemporaryDirectory() as directory:
            commands, covered = fast_gate.compile_commands(compiler, 'gcc', Path(directory), '-O2')
        disasm = 'tests/nanoisa/test_disasm_roundtrip.c'
        self.assertIn(disasm, covered)
        self.assertIn('tests/nanoisa/test_union_field_vm.c', covered)
        for source, define in ((disasm, '-fsanitize=address,undefined'),
                               ('src/nanovm/vm.c', '-DNANO_UNION_FIELD_PRIVATE_PREPARATION')):
            self.assertTrue(any(fast_gate.source_of(command) == source
                                and {define, '-O3', '-D_FORTIFY_SOURCE=2',
                                     '-Werror', '-S'} <= set(command)
                                for command in commands), source)
        vm_profiles = {tuple(command) for command in commands
                       if fast_gate.source_of(command) == 'src/nanovm/vm.c'}
        self.assertTrue(any('-O2' in command and '-DNANO_UNION_FIELD_PRIVATE_PREPARATION' not in command
                            for command in vm_profiles))
