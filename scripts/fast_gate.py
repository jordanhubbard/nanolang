#!/usr/bin/env python3
"""I run strict pre-push compiles with every available compiler.

I preview Make's product and native test recipes and share compile inputs with
selected private harnesses. I stop at assembly and check optimized ASan/UBSan
profiles at Fortify level two. When GCC and Clang are both available, I use
GCC for the common optimized profiles and Clang for my product sweep and
Clang-specific recipes."""
import argparse
import concurrent.futures
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from functools import partial
from itertools import chain
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ['nano_virt', 'nano_vm', 'nvm2c', 'nanoisa_dump', 'nvm2c-runtime']
PAIRED_DROP = {'-o', '-MF', '-MT', '-MQ', '-L', '-l', '-framework', '-Xlinker',
               '-undefined', '-install_name'}
PAIRED_KEEP = {'-I', '-isystem', '-iquote', '-include', '-imacros', '-isysroot',
               '--sysroot', '-x', '-D', '-U', '-Xpreprocessor'}
DROP = {'-c', '-S', '-fsyntax-only', '-MD', '-MMD', '-MP', '-shared', '-dynamiclib', '-rdynamic',
        '-static', '-pie', '-no-pie'}
SANITIZER_CFLAGS = ('-Wall -Wextra -Werror -std=c99 -O3 -g -Isrc -D_GNU_SOURCE '
                    '-fsanitize=address,undefined -fno-omit-frame-pointer')
FORTIFY = ['-U_FORTIFY_SOURCE', '-D_FORTIFY_SOURCE=2']
OPTIMIZATION = re.compile(r'-O(?:[0-3sgz]|fast)?')
TEST_TARGETS = ['test-units', 'test-quick', 'test-impl-tail', 'test-examples-regressions',
                'nsi-file-binding', 'test-file-service-parser',
                'test-one-ir-compiler', 'test-bootstrap-components', 'test-native-callables',
                'test-native-array-pop',
                'test-file-indirect-queries',
                'test-file-indirect-runtime', 'test-file-indirect-dispatch',
                'test-file-indirect-public']

sys.path.insert(0, str(ROOT))
from scripts import fast_gate_harnesses
from tests import (
    binding_compile_profile, record_heap_compile_profiles, record_query_compile_profiles,
    test_file_cyclic_runtime, test_file_indirect_dispatch, test_file_indirect_flow,
    test_file_indirect_hosted, test_file_indirect_public, test_file_indirect_runtime,
    test_file_indirect_targets, test_record_array_vm, test_record_map_borrowed,
    test_record_map_boundary, test_record_map_delete, test_record_map_execution,
    test_record_map_heap, test_record_map_image, test_record_map_import, test_record_map_native,
    test_record_map_observation, test_record_map_ordinary_heap, test_record_map_origins,
    test_record_map_preparation, test_record_map_public_prepare, test_record_map_publication,
    test_record_map_runtime, test_record_map_string, test_record_map_string_heap,
    test_union_field_execution, test_union_field_image, test_union_field_native_target,
    test_union_field_proof, union_field_compile_profiles,
)
from tests.file_binding_corpus import corpus


def make_env():
    return {key: value for key, value in os.environ.items()
            if key not in {'MAKEFLAGS', 'MFLAGS', 'MAKEOVERRIDES'}}


def make_preview(compiler, targets, assignments=()):
    """I prevent Make from executing recursive or forced recipes during a preview."""
    source = (ROOT / 'Makefile.gnu').read_text()
    source = source.replace('$(MAKE)', '$(NANO_FAST_PREVIEW_MAKE)')
    source = source.replace('${MAKE}', '$(NANO_FAST_PREVIEW_MAKE)')
    source = re.sub(r'(?m)^\t([@+\-]*)',
                    lambda match: '\t' + match[1].replace('+', ''), source)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.mk') as makefile:
        makefile.write(source)
        makefile.flush()
        result = subprocess.run(
            ['make', '-n', '-B', '-f', makefile.name, 'NANO_FAST_PREVIEW_MAKE=make',
             'TIMEOUT_CMD=',
             f'CC={compiler}', *assignments, *targets],
            cwd=ROOT, text=True, capture_output=True, timeout=300, env=make_env())
    if result.returncode:
        raise ValueError('I could not read my Make compile plan:\n' + result.stderr)
    return result.stdout


def recipe_commands(compiler, text):
    """I read direct compiler invocations in simple and compound Make recipes."""
    for line in text.replace('\\\n', ' ').splitlines():
        if compiler not in line or '.c' not in line:
            continue
        lexer = shlex.shlex(line, posix=True, punctuation_chars=';&|')
        lexer.whitespace_split = True
        lexer.commenters = ''
        words = list(lexer)
        start = 0
        for end, word in enumerate([*words, ';']):
            if word and set(word) <= set(';&|'):
                recipe = words[start:end]
                if recipe and recipe[0] in {'then', 'do', 'else'}:
                    recipe = recipe[1:]
                if recipe and recipe[0] == compiler:
                    yield recipe[1:]
                start = end + 1


def compile_profile(words):
    """I keep per-translation-unit flags and remove dependency, output and linker operands."""
    flags, sources = [], []
    args = iter(words)
    for word in args:
        if word in PAIRED_DROP | PAIRED_KEEP:
            operand = next(args, None)
            if operand is None:
                raise ValueError('I require an operand after ' + word)
            if word in PAIRED_KEEP:
                flags.extend((word, operand))
        elif word in DROP or word.startswith(('-L', '-l', '-Wl,')):
            continue
        elif word.startswith('-'):
            flags.append(word)
        elif word.endswith('.c') and (ROOT / word).is_file():
            sources.append(word)
        elif not word.endswith(('.o', '.a', '.so', '.dylib', '.lib', '.dll.a')):
            raise ValueError('I cannot classify compiler operand ' + word)
    return flags, sources


def diagnostic_command(compiler, flags, source, optimize, fortify=False):
    # I need optimization diagnostics and sanitizer instrumentation. I omit debug info
    # because these assembly outputs are discarded.
    flags = [word for word in flags if not (OPTIMIZATION.fullmatch(word) or re.fullmatch(r'-g[0-3]?', word))]
    if fortify:
        flags.extend(FORTIFY)
    # I stop before assembly so the host assembler cannot mask compiler diagnostics.
    return [compiler, *flags, optimize, '-S', source, '-o', os.devnull]


def recipe_optimization(flags, default):
    return next((flag for flag in reversed(flags) if OPTIMIZATION.fullmatch(flag)), default)


def preview_tests(compiler, assignments):
    pending = TEST_TARGETS
    seen = set(pending)
    previews = []
    while pending:
        preview = make_preview(compiler, pending, assignments)
        previews.append(preview)
        recursive = set(re.findall(r'^make --no-print-directory (test-[\w-]+)$', preview, re.M))
        pending = sorted(recursive - seen)
        seen.update(pending)
    return '\n'.join(previews)


def binding_profiles(temp):
    for kind in binding_compile_profile.KINDS:
        work = temp / ('binding-' + kind)
        work.mkdir()
        corpus(ROOT, work, kind)
        flags = binding_compile_profile.compile_flags(ROOT, work, shlex.split(SANITIZER_CFLAGS))
        for mode in ('linked', 'instrumented'):
            hooks = binding_compile_profile.provider_hooks(ROOT, mode)
            for source in binding_compile_profile.provider_sources(kind):
                yield source, [*flags, *hooks]
            yield f'tests/test_nsi_{kind}_binding.c', [
                *flags, *binding_compile_profile.fixture_hooks(mode)]
        for source in ('tests/test_nsi.c', 'tests/test_nsi_gen.c', 'src/nsi_gen.c',
                       f'tests/test_nsi_{kind}_plan.c', *binding_compile_profile.neighbor_sources(kind)):
            yield source, flags


def private_file_profiles(base):
    dispatch = test_file_indirect_dispatch
    public = test_file_indirect_public
    hosted = test_file_indirect_hosted
    carrier = test_file_cyclic_runtime
    for harness in (test_file_indirect_targets, test_file_indirect_flow):
        flags = harness.compile_flags(base)
        for instrument in (False, True):
            sources, mode = harness.compile_inputs(instrument)
            for source in sources:
                yield source, [*flags, *mode]
    for instrument in (False, True):
        mode = ['-DHOSTED_INSTRUMENT'] if instrument else []
        for harness, fixture in ((hosted, hosted.FIXTURE),
                                 (carrier, test_file_indirect_runtime.FileIndirectRuntime.fixture)):
            flags = harness.compile_flags(base, False)
            for _, source, hooks in harness.provider_profiles(instrument):
                yield source, [*flags, *hooks]
            yield fixture, [*flags, *mode]

    for providers, fixtures, is_public in (
        (dispatch.PROVIDERS, [dispatch.DISPATCH_FIXTURE], False),
        (public.PROVIDERS, [dispatch.DISPATCH_FIXTURE, public.PUBLIC_FIXTURE], True),
    ):
        # The harness appends -O1 when it builds its providers and capture fixture.
        flags = [*dispatch.compile_flags(base, False, public=is_public), '-O1']
        for instrument in (False, True):
            for _, source, hooks in dispatch.provider_profiles(providers, instrument):
                yield source, [*flags, *hooks]
            mode = ['-DHOSTED_INSTRUMENT'] if instrument else []
            for source in [*fixtures, dispatch.NATIVE_BUFFER]:
                yield source, [*flags, *mode, '-DFILE_INDIRECT_CAPTURE']
            for level in ('-O0', '-O2'):
                yield fixtures[-1], [*flags, *mode, level]


def private_record_profiles(base, temp):
    runtime = test_record_map_runtime
    fixtures = [
        runtime.RecordMapRuntime, test_record_map_delete.RecordMapDelete,
        test_record_map_string.RecordMapString, test_record_map_observation.RecordMapObservation,
        test_record_map_import.RecordMapImport, test_record_map_public_prepare.RecordMapPublicPrepare,
        test_record_map_borrowed.RecordMapBorrowed,
    ]
    for threaded in (False, True):
        flags = runtime.compile_flags(base, threaded)
        for source in test_record_array_vm.PROVIDERS:
            if source != 'src/nanovm/vm.c':
                yield source, [*flags, *runtime.ALLOCATION_FLAGS]
        yield runtime.ALLOCATOR, flags
        for fixture in fixtures:
            yield fixture.harness_source, flags

    for harness in (test_record_array_vm, test_record_map_preparation):
        for threaded in ((False, True) if harness is test_record_array_vm else (False,)):
            dispatch_flags = ['-DNANO_NO_COMPUTED_GOTO'] if harness is test_record_array_vm and not threaded else []
            flags = [*harness.compile_flags(base), *dispatch_flags]
            for observed in (False, True):
                hooks = runtime.ALLOCATION_FLAGS if observed else ()
                for source in harness.PROVIDERS:
                    if not observed or source != 'src/nanovm/vm.c':
                        yield source, [*flags, *hooks]
                fixture_flags = [*flags, *([harness.WHITEBOX] if observed else [])]
                yield harness.FIXTURE, fixture_flags
                yield runtime.ALLOCATOR, fixture_flags

    query = record_query_compile_profiles
    flags = query.compile_flags(base)
    queries = (
        test_record_map_boundary, test_record_map_execution, test_record_map_image,
        test_record_map_origins, test_record_map_publication, test_union_field_execution,
        test_union_field_image, test_union_field_native_target, test_union_field_proof,
    )
    for observed in (False, True):
        hooks = query.ALLOCATION_FLAGS if observed else ()
        for source in query.provider_sources(observed):
            yield source, [*flags, *hooks]
        for harness in queries:
            mode = [harness.WHITEBOX] if observed else []
            yield harness.FIXTURE, [*flags, *mode]
            yield query.ALLOCATOR, [*flags, *mode]

    native = test_record_map_native
    flags = native.compile_flags(base)
    for allocator in (False, True):
        hooks = query.ALLOCATION_FLAGS if allocator else ()
        for source in native.provider_sources(allocator):
            yield source, [*flags, *hooks]
        fixture, mode = native.fixture_profile(allocator)
        yield fixture, [*flags, *mode]
        yield query.ALLOCATOR, [*flags, *mode]

    heap = record_heap_compile_profiles
    work = temp / 'record-map-heap'
    work.mkdir()
    for harness in (test_record_map_heap, test_record_map_ordinary_heap, test_record_map_string_heap):
        flags = heap.compile_flags(base, harness.RUNTIME)
        for source in heap.PROVIDERS:
            yield heap.provider_input(ROOT, work, source), [*flags, *query.ALLOCATION_FLAGS]
        yield harness.FIXTURE, flags
        yield query.ALLOCATOR, flags


def define_options(flags):
    """I keep the order of recipe definitions and undefinitions."""
    args = iter(flags)
    return tuple(arg + next(args) if arg in ('-D', '-U') else arg
                 for arg in args if arg.startswith(('-D', '-U')))


def detect_compilers():
    found = {}
    for name in ('clang', 'cc'):
        path = shutil.which(name)
        if path and 'clang' in subprocess.run([path, '--version'], capture_output=True, text=True).stdout.lower():
            found['clang'] = path
            break
    gcc = next((path for n in range(29, 8, -1) if (path := shutil.which(f'gcc-{n}'))),
               shutil.which('gcc'))
    if gcc and 'gcc' in subprocess.run([gcc, '--version'], capture_output=True, text=True).stdout.lower() and \
            'clang' not in subprocess.run([gcc, '--version'], capture_output=True, text=True).stdout.lower():
        found['gcc'] = gcc
    return found


def compile_commands(compiler, family, temp, optimize, clang_only=False):
    commands = []
    for words in recipe_commands(compiler, make_preview(compiler, TARGETS)):
        if '-c' not in words:
            continue
        flags, sources = compile_profile(words)
        commands.extend(diagnostic_command(compiler, flags, source, optimize)
                        for source in sources)
    if not commands:
        raise ValueError('I found no product compile commands in my dry run.')
    if clang_only and sys.platform != 'darwin':
        return list(dict.fromkeys(map(tuple, commands))), set()

    prefix = temp / 'websocket'
    obj_dir = temp / 'objects'
    assignments = [f'WEBSOCKET_PUBLIC_TEST_PREFIX={prefix}', f'OBJ_DIR={obj_dir}']
    text = preview_tests(compiler, [*assignments, f'CFLAGS={SANITIZER_CFLAGS}'])
    stage_public_headers(prefix)
    covered = set()
    managed = 'src/nanoisa/nvm2llvm.c'
    sanitizer_profiles = set()
    for words in recipe_commands(compiler, resolve_pkg_config(text)):
        flags, sources = compile_profile(words)
        if ('-fblocks' in flags and family != 'clang') or (clang_only and '-fblocks' not in flags):
            continue
        for source in sources:
            includes = [f'-I{obj_dir / "nanoisa"}'] if source == managed else []
            level = recipe_optimization(flags, '-O3')
            commands.append(diagnostic_command(compiler, [*flags, *includes], source, level, fortify=True))
            sanitizer_profiles.add((source, define_options(flags)))
        covered.update(source for source in sources if source.startswith('tests/'))
    if not covered:
        raise ValueError('I found no native C fixtures in my Make test preview.')
    if clang_only:
        return list(dict.fromkeys(map(tuple, commands))), covered

    # A command-line CFLAGS assignment takes precedence over target-specific Make flags.
    for words in recipe_commands(compiler, resolve_pkg_config(preview_tests(compiler, assignments))):
        flags, sources = compile_profile(words)
        if '-fblocks' in flags and family != 'clang':
            continue
        for source in sources:
            if (source, define_options(flags)) not in sanitizer_profiles:
                flags_with_sanitizers = [*flags, '-fsanitize=address,undefined', '-fno-omit-frame-pointer']
                commands.append(diagnostic_command(compiler, flags_with_sanitizers, source, '-O3', fortify=True))
                if source.startswith('tests/'):
                    covered.add(source)

    base = shlex.split(SANITIZER_CFLAGS)
    private_union = ((source, [*base, *flags]) for source, flags in union_field_compile_profiles.profiles())
    record_map_objects = re.search(
        r'RECORD_ARRAY_VM_OBJECTS="([^"]*)"[^\n]*tests\.test_record_map_public\s*$', text, re.M)
    hosted = fast_gate_harnesses.profiles(
        temp, ROOT, pkg_cflags, stage_public_headers,
        shlex.split(record_map_objects[1]) if record_map_objects else [])
    for source, flags in chain(private_union, private_file_profiles(base), binding_profiles(temp),
                               private_record_profiles(base, temp), hosted):
        # I enable optimization diagnostics for standalone recipes with no -O option.
        level = recipe_optimization(flags, '-O1')
        commands.append(diagnostic_command(compiler, flags, source, level, fortify=level != '-O0'))
        # I also check the private union VM at O3 for GCC's format diagnostics.
        if source == union_field_compile_profiles.VM_SOURCE and '-DNANO_UNION_FIELD_PRIVATE_PREPARATION' in flags:
            commands.append(diagnostic_command(compiler, flags, source, '-O3', fortify=True))
        if source.startswith('tests/'):
            covered.add(source)
    return list(dict.fromkeys(map(tuple, commands))), covered


def preprocessor_independent_flags(command, track_macro_uses):
    args = iter(command[1:-4])
    compiler_flags = []
    paired = {'-I', '-isystem', '-iquote', '-include', '-imacros'}
    attached = ('-I',)
    if track_macro_uses:
        paired.update(('-D', '-U'))
        attached += ('-D', '-U')
    for flag in args:
        if flag in paired:
            next(args)
        elif not flag.startswith(attached):
            compiler_flags.append(flag)
    if track_macro_uses:
        # GCC applies the last -std option. These three positive warning
        # groups commute when the recipe has no other warning options.
        if '-ansi' not in compiler_flags:
            standards = [flag for flag in compiler_flags if flag.startswith('-std=')]
            if standards:
                compiler_flags = [flag for flag in compiler_flags if flag not in standards]
                compiler_flags.append(standards[-1])
        warnings = {flag for flag in compiler_flags if flag.startswith('-W')}
        if warnings <= {'-Wall', '-Wextra', '-Werror'}:
            compiler_flags = [flag for flag in compiler_flags if flag not in warnings] + sorted(warnings)
    return command[0], source_of(command), tuple(compiler_flags)


def preprocessed_input(command, track_macro_uses):
    # GCC -dU emits definitions that expand and definitions or undefinitions whose
    # presence is tested. The digest preserves those differences as well as the tokens.
    macro_dump = ['-dU'] if track_macro_uses else []
    result = subprocess.run([command[0], *command[1:-4], '-E', *macro_dump, source_of(command)],
                            cwd=ROOT, capture_output=True)
    if result.returncode or result.stderr:
        # The original command reports preprocessing diagnostics with its own options.
        return tuple(command)
    return preprocessor_independent_flags(command, track_macro_uses), hashlib.sha256(result.stdout).digest()


def unique_inputs(pool, commands, track_macro_uses=False):
    """I share assembly compiles after checking equivalent preprocessor inputs."""
    repeated = {}
    for command in commands:
        key = preprocessor_independent_flags(command, track_macro_uses)
        repeated.setdefault(key, []).append(command)
    variants = [command for group in repeated.values() if len(group) > 1 for command in group]
    fingerprint = partial(preprocessed_input, track_macro_uses=track_macro_uses)
    unique = dict(zip(pool.map(fingerprint, variants), variants))
    return [group[0] for group in repeated.values() if len(group) == 1] + list(unique.values())


def stage_public_headers(prefix, service='websocket'):
    preview = (ROOT / 'Makefile.gnu').read_text()
    manifest = re.search(rf'^{service.upper()}_PUBLIC_HEADERS = (.+)$',
                         preview.replace('\\\n', ' '), re.M)
    if not manifest:
        raise ValueError(f'I cannot find my public {service} header manifest.')
    headers = manifest[1].split()
    for header in headers:
        target = prefix / 'include/nanolang' / service / header
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'src' / header, target)


def pkg_cflags(package):
    if not shutil.which('pkg-config') or subprocess.run(
            ['pkg-config', '--exists', package], cwd=ROOT).returncode:
        print(f'I skip a native recipe because pkg-config cannot find {package}', flush=True)
        return None
    return shlex.split(subprocess.check_output(['pkg-config', '--cflags', package], cwd=ROOT, text=True))


def resolve_pkg_config(text):
    recipe = re.compile(r'\$\(pkg-config --cflags ([\w.-]+|\$pc)\)')
    lines = []
    for line in text.replace('\\\n', ' ').splitlines():
        match = recipe.search(line)
        if match:
            requested = match[1]
            candidates = ('libutf8proc', 'utf8proc') if requested == '$pc' else (requested,)
            provider = next((name for name in candidates if shutil.which('pkg-config')
                             and subprocess.run(['pkg-config', '--exists', name],
                                                cwd=ROOT).returncode == 0), None)
            if provider is None:
                print('I skip a native recipe because pkg-config cannot find ' + ' or '.join(candidates),
                      flush=True)
                continue
            flags = subprocess.check_output(['pkg-config', '--cflags', provider], cwd=ROOT, text=True)
            line = line.replace(match[0], flags.strip()).replace(f'$(pkg-config --libs {requested})', '')
        lines.append(line)
    return '\n'.join(lines)


def run(command):
    coverage = any(word == '--coverage' or word.startswith(('-fprofile-', '-ftest-coverage'))
                   for word in command)
    storage = tempfile.TemporaryDirectory(prefix='nanolang-fast-coverage-') if coverage else nullcontext()
    with storage as directory:
        actual = (*command[:-1], str(Path(directory) / 'check.s')) if directory else command
        result = subprocess.run(actual, cwd=ROOT, capture_output=True, text=True)
    return command, result.returncode, result.stderr or result.stdout


def source_of(command):
    return command[-3]


def prepare_compiler_inputs(directory, commands):
    if 'src/nanoisa/nvm2llvm.c' not in map(source_of, commands):
        return
    obj_dir = directory / 'objects'
    environment = make_env()
    if 'NMS_RUNTIME_OPT' not in environment and not shutil.which('opt'):
        clang = shlex.split(environment.get('NMS_RUNTIME_CLANG', 'clang'))
        version = subprocess.check_output([*clang, '--version'], text=True, timeout=10)
        major = re.search(r'clang version (\d+)', version)
        if major and (opt := shutil.which('opt-' + major[1])):
            environment['NMS_RUNTIME_OPT'] = opt
    result = subprocess.run(
        ['make', '--no-print-directory', f'OBJ_DIR={obj_dir}', 'managed-runtime-package'],
        cwd=ROOT, env=environment, text=True, capture_output=True, timeout=180)
    if result.returncode:
        raise ValueError('I could not generate my managed runtime header:\n' + result.stdout + result.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # I can see the host CPU count even when a container grants only four cores.
    parser.add_argument('--jobs', type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument('--compilers', default='',
                        help='I run all applicable profiles for the selected gcc,clang subset.')
    parser.add_argument('--optimize', default='-O2', help='I add this level so uninitialized analysis runs.')
    parser.add_argument('--source', action='append', metavar='PATH',
                        help='I compile only this planned translation unit. I accept repeated paths.')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('I require at least one compiler worker.')
    available = detect_compilers()
    wanted = [name for name in (args.compilers.split(',') if args.compilers else available) if name]
    missing = [name for name in wanted if name not in available]
    if not wanted:
        parser.error('I require at least one available compiler.')
    if missing:
        print('I cannot find: ' + ', '.join(missing), file=sys.stderr)
        return 2
    failed = 0
    for name in wanted:
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix='nanolang-fast-') as storage:
            directory = Path(storage)
            try:
                # GCC supplies the optimized hosted diagnostics when both compilers are
                # available. I keep Clang's product sweep and its Darwin Blocks recipes.
                clang_only = name == 'clang' and 'gcc' in wanted and not (args.compilers or args.source)
                commands, covered = compile_commands(
                    available[name], name, directory, args.optimize, clang_only=clang_only)
                if args.source:
                    missing_sources = set(args.source) - {source_of(command) for command in commands}
                    if missing_sources:
                        parser.error('I found no compiler recipes for ' + ', '.join(sorted(missing_sources)))
                    commands = [command for command in commands if source_of(command) in args.source]
                    covered.intersection_update(args.source)
                prepare_compiler_inputs(directory, commands)
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                print(str(error), file=sys.stderr)
                return 2
            print(f'{name}: I planned {len(commands)} profiles covering {len(covered)} test C files.',
                  flush=True)
            bad = 0
            with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
                unique = unique_inputs(pool, commands, track_macro_uses=name == 'gcc')
                print(f'{name}: I compile {len(unique)} distinct inputs after preprocessing.', flush=True)
                # I start larger units first so they do not leave the other workers idle at the end.
                sizes = {source: (ROOT / source).stat().st_size for source in set(map(source_of, unique))}
                unique.sort(key=lambda command: sizes[source_of(command)], reverse=True)
                compiles = [pool.submit(run, command) for command in unique]
                for compile_result in concurrent.futures.as_completed(compiles):
                    command, status, output = compile_result.result()
                    if not status:
                        continue
                    bad += 1
                    if bad <= 20:
                        lines = output.splitlines()
                        errors = [line for line in lines if 'error' in line][:3] or lines[-3:]
                        print(f'  FAIL {source_of(command)} ({shlex.join(command)})')
                        for line in errors:
                            print('    ' + line[:200], flush=True)
        failed += bad
        print(f'{name} ({available[name]}): {len(unique)} compiles, {bad} failed, '
              f'{time.monotonic() - started:.1f}s', flush=True)
    print('fast gate: ' + ('FAILED' if failed else 'ok'))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
