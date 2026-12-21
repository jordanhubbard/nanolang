"""I check that my Make compiler plan retains the original GCC regression profiles."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import unittest
from contextlib import ExitStack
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

    @unittest.skipUnless(shutil.which('cc'), 'I need a C compiler.')
    def test_include_search_dedup_preserves_macro_profiles(self):
        compiler = shutil.which('cc')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'check.c').write_text('int check(void) { return 0; }\n')
            profiles = [
                fast_gate.diagnostic_command(compiler, flags, 'check.c', '-O3')
                for flags in (['-I.'], ['-I.', '-Iextra'], ['-I.', '-DSPECIAL'])
            ]
            with patch.object(fast_gate, 'ROOT', root), ThreadPoolExecutor(2) as pool:
                selected = fast_gate.unique_inputs(pool, profiles)
        self.assertIn(profiles[2], selected)
        self.assertEqual(len(selected), 2)

    def test_gcc_dedup_checks_expanded_and_tested_macros(self):
        compiler = fast_gate.detect_compilers().get('gcc')
        if compiler is None:
            self.skipTest('I need GCC with -dU support.')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'check.c').write_text(
                '#ifdef CHECK\nstatic int extra;\n#endif\nint check = VALUE;\n')
            profiles = [
                fast_gate.diagnostic_command(compiler, flags, 'check.c', '-O3')
                for flags in (
                    ['-DVALUE=1'], ['-DVALUE=1', '-DUNUSED'], ['-DVALUE=2'], ['-DVALUE=1', '-DCHECK'],
                )
            ]
            with patch.object(fast_gate, 'ROOT', root), ThreadPoolExecutor(2) as pool:
                selected = fast_gate.unique_inputs(pool, profiles, track_macro_uses=True)
        self.assertIn(profiles[2], selected)
        self.assertIn(profiles[3], selected)
        self.assertEqual(len(selected), 3)

    @unittest.skipUnless(shutil.which('make'), 'I need Make.')
    def test_ordinary_preview_retains_defines_hidden_by_sanitizer_cflags(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            (root / 'tests').mkdir()
            (root / 'tests/provider.c').touch()
            (root / 'Makefile.gnu').write_text(
                'CFLAGS = -Werror\n'
                'main: CFLAGS += -DNATIVE_ONLY\n'
                'main:\n\t$(CC) $(CFLAGS) -c tests/provider.c -o provider.o\n')
            for name, value in (('ROOT', root), ('TARGETS', ['main']), ('TEST_TARGETS', ['main'])):
                stack.enter_context(patch.object(fast_gate, name, value))
            stack.enter_context(patch.object(fast_gate, 'stage_public_headers'))
            for name in ('binding_profiles', 'private_file_profiles', 'private_record_profiles'):
                stack.enter_context(patch.object(fast_gate, name, return_value=()))
            stack.enter_context(patch.object(fast_gate.union_field_compile_profiles, 'profiles', return_value=()))
            commands, _ = fast_gate.compile_commands('cc', 'gcc', root, '-O2')
        self.assertTrue(any({'-DNATIVE_ONLY', '-O3', '-fsanitize=address,undefined'} <= set(command)
                            for command in commands))

    @unittest.skipUnless(shutil.which('make') and shutil.which('cc'), 'I need Make and a C compiler.')
    def test_current_make_plan_covers_reported_regressions_and_private_profiles(self):
        compiler = shutil.which('cc')
        with tempfile.TemporaryDirectory() as directory:
            commands, covered = fast_gate.compile_commands(compiler, 'gcc', Path(directory), '-O2')
        disasm = 'tests/nanoisa/test_disasm_roundtrip.c'
        self.assertIn(disasm, covered)
        self.assertIn('tests/nanoisa/test_union_field_vm.c', covered)
        strict = {'-fsanitize=address,undefined', '-O3', '-D_FORTIFY_SOURCE=2', '-Werror', '-S'}
        sanitized = {}
        for command in commands:
            if strict <= set(command):
                sanitized.setdefault(fast_gate.source_of(command), []).append(set(command))
        for source, defines in (
            (disasm, set()),
            ('src/nanovm/vm.c', {'-DNANO_UNION_FIELD_PRIVATE_PREPARATION'}),
            ('src/parser.c', set()),
            ('src/env.c', {'-DNANO_TEST_BINDING_ALLOCATIONS'}),
            ('tests/nanoisa/test_file_indirect_targets.c', {'-DFLOW_INSTRUMENT'}),
            ('tests/nanoisa/test_file_indirect_runtime.c', {'-DHOSTED_INSTRUMENT'}),
            ('tests/nanoisa/test_file_indirect_public.c', {'-DNVM_FILE_PUBLIC_ENGINE', '-DFILE_INDIRECT_CAPTURE'}),
            ('tests/nanoisa/test_record_array_vm.c', {'-DNANO_RECORD_ARRAY_PRIVATE_RUNTIME', '-DVM_RA_WHITEBOX'}),
            ('tests/nanoisa/test_record_map_preparation.c', {'-DNANO_RECORD_MAP_PRIVATE_PREPARATION', '-DVM_RM_WHITEBOX'}),
            ('tests/nanoisa/test_record_map_delete.c', {'-DNANO_RECORD_MAP_PRIVATE_RUNTIME'}),
            *((f'tests/test_nsi_{kind}_binding.c', {'-DBINDING_INSTRUMENT'})
              for kind in ('file', 'socket', 'websocket')),
        ):
            self.assertTrue(any(defines <= profile for profile in sanitized.get(source, [])), source)
        vm_profiles = {tuple(command) for command in commands
                       if fast_gate.source_of(command) == 'src/nanovm/vm.c'}
        self.assertTrue(any('-O2' in command and '-DNANO_UNION_FIELD_PRIVATE_PREPARATION' not in command
                            for command in vm_profiles))
