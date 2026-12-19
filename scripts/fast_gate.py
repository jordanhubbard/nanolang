#!/usr/bin/env python3
"""I run my fast pre-push gate: strict compiles of my product tools and native test recipes with every available compiler.

I read direct C recipes from Make previews and share the private union harness flags. I stop at
assembly and use O3 with Fortify level two for test diagnostics."""
import argparse
import concurrent.futures
from contextlib import nullcontext
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ['nano_virt', 'nano_vm', 'nvm2c', 'nanoisa_dump', 'nvm2c-runtime']
PAIRED_DROP = {'-o', '-MF', '-MT', '-MQ', '-L', '-l', '-framework', '-Xlinker',
               '-undefined', '-install_name'}
PAIRED_KEEP = {'-I', '-isystem', '-iquote', '-include', '-imacros', '-isysroot',
               '--sysroot', '-x', '-D', '-U', '-Xpreprocessor'}
DROP = {'-c', '-S', '-MD', '-MMD', '-MP', '-shared', '-dynamiclib', '-rdynamic',
        '-static', '-pie', '-no-pie'}
SANITIZER_CFLAGS = ('-Wall -Wextra -Werror -std=c99 -O3 -g -Isrc -D_GNU_SOURCE '
                    '-fsanitize=address,undefined -fno-omit-frame-pointer')
FORTIFY = ['-U_FORTIFY_SOURCE', '-D_FORTIFY_SOURCE=2']
TEST_TARGETS = ['test-units', 'test-quick', 'test-file-indirect-queries',
                'test-file-indirect-runtime', 'test-file-indirect-dispatch',
                'test-file-indirect-public']

sys.path.insert(0, str(ROOT))
from tests import union_field_compile_profiles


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
    flags = [word for word in flags if not re.fullmatch(r'-O(?:[0-3sgz]|fast)?', word)]
    if fortify:
        flags.extend(FORTIFY)
    # I stop before assembly so the host assembler cannot mask compiler diagnostics.
    return [compiler, *flags, optimize, '-S', source, '-o', os.devnull]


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


def compile_commands(compiler, family, temp, optimize):
    commands = []
    for words in recipe_commands(compiler, make_preview(compiler, TARGETS)):
        if '-c' not in words:
            continue
        flags, sources = compile_profile(words)
        commands.extend(diagnostic_command(compiler, flags, source, optimize)
                        for source in sources)
    if not commands:
        raise ValueError('I found no product compile commands in my dry run.')

    prefix = temp / 'websocket'
    assignments = [f'WEBSOCKET_PUBLIC_TEST_PREFIX={prefix}', f'CFLAGS={SANITIZER_CFLAGS}']
    text = make_preview(compiler, TEST_TARGETS, assignments)
    recursive = sorted(set(re.findall(r'^make --no-print-directory (test-[\w-]+)$', text, re.M))
                       - set(TEST_TARGETS))
    if recursive:
        text += '\n' + make_preview(compiler, recursive, assignments)
    stage_public_headers(prefix)
    covered = set()
    for words in recipe_commands(compiler, resolve_pkg_config(text)):
        if not any(word.startswith('tests/') and word.endswith('.c') for word in words):
            continue
        flags, sources = compile_profile(words)
        if '-fblocks' in flags and family != 'clang':
            continue
        for source in sources:
            commands.append(diagnostic_command(compiler, flags, source, '-O3', fortify=True))
        covered.update(source for source in sources if source.startswith('tests/'))
    if not covered:
        raise ValueError('I found no native C fixtures in my Make test preview.')

    for source, flags in union_field_compile_profiles.profiles():
        commands.append(diagnostic_command(compiler, [*shlex.split(SANITIZER_CFLAGS), *flags],
                                           source, '-O3', fortify=True))
        if source.startswith('tests/'):
            covered.add(source)
    return list(dict.fromkeys(map(tuple, commands))), covered


def stage_public_headers(prefix):
    preview = (ROOT / 'Makefile.gnu').read_text()
    manifest = re.search(r'^WEBSOCKET_PUBLIC_HEADERS = (.+)$',
                         preview.replace('\\\n', ' '), re.M)
    if not manifest:
        raise ValueError('I cannot find my public WebSocket header manifest.')
    headers = manifest[1].split()
    for header in headers:
        target = prefix / 'include/nanolang/websocket' / header
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'src' / header, target)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # I can see the host CPU count even when a container grants only four cores.
    parser.add_argument('--jobs', type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument('--compilers', default='', help='I limit the run to a comma-separated subset of gcc,clang.')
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
        with tempfile.TemporaryDirectory(prefix='nanolang-fast-') as directory:
            try:
                commands, covered = compile_commands(available[name], name, Path(directory), args.optimize)
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                print(str(error), file=sys.stderr)
                return 2
            if args.source:
                missing_sources = set(args.source) - {source_of(command) for command in commands}
                if missing_sources:
                    parser.error('I found no compiler recipes for ' + ', '.join(sorted(missing_sources)))
                commands = [command for command in commands if source_of(command) in args.source]
                covered.intersection_update(args.source)
            print(f'{name}: I selected {len(commands)} compiles covering {len(covered)} test C files.',
                  flush=True)
            with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
                results = list(pool.map(run, commands))
        bad = [item for item in results if item[1] != 0]
        failed += len(bad)
        print(f'{name} ({available[name]}): {len(results)} compiles, {len(bad)} failed, '
              f'{time.monotonic() - started:.1f}s')
        for command, _, output in bad[:20]:
            lines = output.splitlines()
            errors = [line for line in lines if 'error' in line][:3] or lines[-3:]
            print(f'  FAIL {source_of(command)} ({shlex.join(command)})')
            for line in errors:
                print('    ' + line[:200])
    print('fast gate: ' + ('FAILED' if failed else 'ok'))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
