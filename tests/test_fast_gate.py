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

    def test_gcc_dedup_preserves_forced_header_effects(self):
        compiler = fast_gate.detect_compilers().get('gcc')
        if compiler is None:
            self.skipTest('I need GCC with -dU support.')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'check.c').write_text('int check = VALUE;\n')
            (root / 'value.h').write_text('#undef VALUE\n#define VALUE 2\n')
            ordinary = fast_gate.diagnostic_command(compiler, ['-DVALUE=1'], 'check.c', '-O3')
            forced = fast_gate.diagnostic_command(compiler, ['-DVALUE=1', '-include', 'value.h'],
                                                  'check.c', '-O3')
            self.assertEqual(
                fast_gate.preprocessor_independent_flags(ordinary, track_macro_uses=True),
                fast_gate.preprocessor_independent_flags(forced, track_macro_uses=True),
            )
            with patch.object(fast_gate, 'ROOT', root), ThreadPoolExecutor(2) as pool:
                self.assertEqual(fast_gate.unique_inputs(pool, [ordinary, forced], track_macro_uses=True),
                                 [ordinary, forced])

    def test_gcc_dedup_preserves_effective_standard_and_warning_overrides(self):
        def key(flags):
            command = fast_gate.diagnostic_command('gcc', flags, 'check.c', '-O3')
            return fast_gate.preprocessor_independent_flags(command, track_macro_uses=True)

        strict = key(['-Wall', '-Wextra', '-Werror', '-std=c11'])
        self.assertEqual(strict, key(['-std=c99', '-Werror', '-std=c11',
                                      '-Wall', '-Wextra', '-Werror']))
        self.assertNotEqual(strict, key(['-Wall', '-Wextra', '-Werror', '-std=c99']))
        self.assertNotEqual(key(['-Werror', '-Wno-error']), key(['-Wno-error', '-Werror']))
        self.assertNotEqual(key(['-std=c11', '-ansi']), key(['-ansi', '-std=c11']))
        self.assertNotEqual(key(['-fsanitize=undefined']),
                            key(['-fsanitize=undefined', '-fno-sanitize-recover=all']))

    @unittest.skipUnless(shutil.which('make'), 'I need Make.')
    def test_ordinary_preview_retains_defines_hidden_by_sanitizer_cflags(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            (root / 'tests').mkdir()
            (root / 'tests/provider.c').touch()
            (root / 'Makefile.gnu').write_text(
                'CFLAGS = -Werror\n'
                'main: CFLAGS += -DNATIVE_ONLY\n'
                'main:\n\t$(CC) $(CFLAGS) -c tests/provider.c -o provider.o\n'
                '\t$(CC) $(CFLAGS) -DLOW_OPT -O1 -c tests/provider.c -o low.o\n')
            for name, value in (('ROOT', root), ('TARGETS', ['main']), ('TEST_TARGETS', ['main'])):
                stack.enter_context(patch.object(fast_gate, name, value))
            stack.enter_context(patch.object(fast_gate, 'stage_public_headers'))
            for name in ('binding_profiles', 'private_file_profiles', 'private_record_profiles'):
                stack.enter_context(patch.object(fast_gate, name, return_value=()))
            stack.enter_context(patch.object(fast_gate.union_field_compile_profiles, 'profiles', return_value=()))
            stack.enter_context(patch.object(fast_gate.fast_gate_harnesses, 'profiles', return_value=()))
            commands, _ = fast_gate.compile_commands('cc', 'gcc', root, '-O2')
        self.assertTrue(any({'-DNATIVE_ONLY', '-O3', '-fsanitize=address,undefined'} <= set(command)
                            for command in commands))
        self.assertTrue(any({'-DLOW_OPT', '-O1', '-fsanitize=address,undefined'} <= set(command)
                            for command in commands))

    @unittest.skipUnless(shutil.which('make') and shutil.which('cc'), 'I need Make and a C compiler.')
    def test_current_make_plan_covers_reported_regressions_and_private_profiles(self):
        compiler = shutil.which('cc')
        with tempfile.TemporaryDirectory() as directory:
            commands, covered = fast_gate.compile_commands(compiler, 'gcc', Path(directory), '-Og')
        disasm = 'tests/nanoisa/test_disasm_roundtrip.c'
        self.assertIn(disasm, covered)
        self.assertIn('tests/nanoisa/test_union_field_vm.c', covered)
        self.assertIn('tests/test_native_effect_runtime.c', covered)
        self.assertIn('tests/test_string_list_failure.c', covered)
        strict = {'-fsanitize=address,undefined', '-D_FORTIFY_SOURCE=2', '-Werror', '-S'}
        sanitized = {}
        for command in commands:
            if strict <= set(command):
                sanitized.setdefault(fast_gate.source_of(command), []).append(set(command))
        product = {fast_gate.source_of(command) for command in commands if '-Og' in command}
        missing_o3 = {source for source in product
                      if not any('-O3' in profile for profile in sanitized.get(source, []))}
        self.assertFalse(missing_o3, sorted(missing_o3))
        for source, defines in (
            (disasm, {'-O3'}),
            ('src/nanovm/vm.c', {'-DNANO_UNION_FIELD_PRIVATE_PREPARATION', '-O3'}),
            ('src/parser.c', set()),
            ('src/env.c', {'-DNANO_TEST_BINDING_ALLOCATIONS'}),
            ('tests/nanoisa/test_file_indirect_targets.c', {'-DFLOW_INSTRUMENT'}),
            ('tests/nanoisa/test_file_indirect_runtime.c', {'-DHOSTED_INSTRUMENT'}),
            ('tests/nanoisa/test_file_indirect_public.c', {'-DNVM_FILE_PUBLIC_ENGINE', '-DFILE_INDIRECT_CAPTURE'}),
            ('tests/nanoisa/test_file_indirect_public.c', {'-DNVM_FILE_PUBLIC_ENGINE', '-O2'}),
            ('src/nanoisa/file_flow.c', {'-DNVM_FILE_PUBLIC_ENGINE', '-O1'}),
            ('tests/nanoisa/test_record_array_vm.c', {'-DNANO_RECORD_ARRAY_PRIVATE_RUNTIME', '-DVM_RA_WHITEBOX', '-O1'}),
            ('tests/nanoisa/test_record_map_preparation.c', {'-DNANO_RECORD_MAP_PRIVATE_PREPARATION', '-DVM_RM_WHITEBOX'}),
            ('tests/nanoisa/test_record_map_delete.c', {'-DNANO_RECORD_MAP_PRIVATE_RUNTIME', '-O1'}),
            ('tests/forth/test_forth_include_gap.c', set()),
            ('tests/forth/test_forth_core_load.c', set()),
            ('tests/nanoisa/test_file_hosted.c', {'-DHOSTED_INSTRUMENT', '-O1'}),
            ('src/nanoisa/file_flow.c', {'-Dmalloc=file_test_malloc'}),
            ('tests/test_file_service_parser.c', set()),
            ('src/nominal_types.c', {'-DNANO_FILE_SERVICE_PARSER_OBSERVE_FREE=1'}),
            ('tests/nanoisa/test_socket_dispatch.c', {'-DNVM_SOCKET_INDIRECT_VM_PRIVATE'}),
            ('tests/nanoisa/test_socket_runtime.c', {'-DSOCKET_RUNTIME_INSTRUMENT', '-O1'}),
            ('tests/nanoisa/test_services_flow.c', {'-DSERVICE_ALLOC_TEST', '-O1'}),
            ('src/nsi_socket.c', {'-Dsocket=dispatch_socket', '-Dclose=dispatch_close'}),
            ('tests/nanoisa/test_websocket_dispatch.c', {'-DNVM_WEBSOCKET_INDIRECT_NATIVE_PRIVATE'}),
            ('tests/nanoisa/test_record_array_nested.c', {
                '-DNANO_RECORD_ARRAY_PRIVATE_RUNTIME', '-DRA_NESTED_WHITEBOX',
                '-DNESTED_TEST_DEPTH=3', '-DNESTED_TEST_LEAF=TAG_STRING', '-O1',
            }),
            ('src/nanoisa/disassembler.c', {'-DNANO_NO_COMPUTED_GOTO', '-DRA_ALLOC_WRAP'}),
            *((f'tests/test_nsi_{kind}_binding.c', {'-DBINDING_INSTRUMENT'})
              for kind in ('file', 'socket', 'websocket')),
        ):
            self.assertTrue(any(defines <= profile for profile in sanitized.get(source, [])), source)
        vm_profiles = {tuple(command) for command in commands
                       if fast_gate.source_of(command) == 'src/nanovm/vm.c'}
        self.assertTrue(any('-Og' in command and '-DNANO_UNION_FIELD_PRIVATE_PREPARATION' not in command
                            for command in vm_profiles))

    @unittest.skipUnless(shutil.which('make'), 'I need Make.')
    def test_preview_unwraps_timed_compiler_recipe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'check.c').touch()
            (root / 'Makefile.gnu').write_text(
                "TIMEOUT_CMD ?= perl -e 'alarm 600; exec @ARGV'\n"
                "check:\n\t@$(TIMEOUT_CMD) $(CC) -DTIMED check.c -o check\n")
            with patch.object(fast_gate, 'ROOT', root):
                commands = list(fast_gate.recipe_commands('cc', fast_gate.make_preview('cc', ['check'])))
                self.assertEqual([fast_gate.compile_profile(command) for command in commands],
                                 [(['-DTIMED'], ['check.c'])])
            self.assertFalse((root / 'check').exists())
