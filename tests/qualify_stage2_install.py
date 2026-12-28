#!/usr/bin/env python3
"""I qualify the installed Stage 2 compiler with the checkout cache unavailable."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
HELLO_HOSTS = {'libfile_source_inputs', 'libstd', 'libnanoisa'}


def run(command, log, *, cwd, env=None):
    with log.open('w') as output:
        subprocess.run(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT,
                       check=True, timeout=1800)


def loaded_hosts(trace, names):
    for line in trace.splitlines():
        if sys.platform == 'darwin':
            paths = re.findall(r'^dyld\[\d+\]:.*?(/.*)$', line)
        elif re.search(r'\bopen(?:at2?)?\(', line) and not re.search(r'\s= -1\b', line):
            paths = re.findall(r'"(/[^"]+)"', line)
        else:
            continue
        for path in map(Path, paths):
            if path.name in names:
                yield path.resolve()


def qualify(make, cc, evidence):
    receipt = json.loads((ROOT / 'bin/nanoc_bootstrap.json').read_text())
    expected = {Path(path).name: checksum for path, checksum in receipt['hosts'].items()}
    cache = ROOT / 'obj/module_cache'
    with tempfile.TemporaryDirectory(prefix='nanolang-installed-stage2-') as work:
        work = Path(work).resolve()
        prefix = work / 'prefix'
        neutral = work / 'neutral'
        neutral.mkdir()
        source = neutral / 'nl_hello.nano'
        shutil.copyfile(ROOT / 'examples/language/nl_hello.nano', source)
        run([make, '-f', 'Makefile.gnu', '-j2', f'CC={cc}', f'PREFIX={prefix}', 'install'],
            evidence / 'install.log', cwd=ROOT)

        relocated = work / 'relocated prefix'
        prefix.rename(relocated)
        host_dir = relocated / 'lib/nanolang/compiler-hosts'
        libraries = {path.name: path for path in host_dir.glob('*/*')}
        actual = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in libraries.items()}
        if actual != expected:
            raise RuntimeError('I require the installed host libraries to match my bootstrap receipt.')
        (evidence / 'host-checksums.json').write_text(json.dumps(actual, indent=2, sort_keys=True) + '\n')

        env = {'PATH': os.defpath, 'LC_ALL': 'C', 'CC': cc}
        compiler = relocated / 'bin/nanoc'
        trace = evidence / 'libraries.log'
        if sys.platform == 'darwin':
            trace_command = [compiler]
            trace_env = {**env, 'DYLD_PRINT_LIBRARIES': '1'}
            compile_log = trace
        elif sys.platform.startswith('linux'):
            trace_command = ['strace', '-f', '-e', 'trace=%file', '-o', trace, compiler]
            trace_env = env
            compile_log = evidence / 'compile-traced.log'
        else:
            raise RuntimeError('I qualify this install route on Linux and Darwin.')

        # I hide the real cache for both invocations and restore it even on a failed assertion.
        hidden = Path(tempfile.mkdtemp(prefix='.install-control-', dir=cache.parent))
        hidden_cache = hidden / cache.name
        cache.rename(hidden_cache)
        try:
            run([compiler, source, '-o', './hello'], evidence / 'compile.log', cwd=neutral, env=env)
            run(['./hello'], evidence / 'hello.log', cwd=neutral, env=env)
            run([*trace_command, source, '-o', './hello-traced'], compile_log, cwd=neutral,
                env={**trace_env, 'NANOLANG_ROOT': str(relocated)})
            run(['./hello-traced'], evidence / 'hello-traced.log', cwd=neutral, env=env)
        finally:
            hidden_cache.rename(cache)
            hidden.rmdir()

        for log in ('hello.log', 'hello-traced.log'):
            if (evidence / log).read_text() != 'Hello from NanoLang!\n':
                raise RuntimeError(f'I expected my original hello output in {log}.')
        trace_text = trace.read_text()
        loaded = set(loaded_hosts(trace_text, expected))
        if str(cache) in trace_text or not loaded.issubset(libraries.values()):
            raise RuntimeError('I observed a host-library lookup outside my installation.')
        if not HELLO_HOSTS.issubset(path.stem for path in loaded):
            raise RuntimeError('I require prefix library loads for my complete hello path.')
        for path in sorted(loaded):
            print(f'I loaded {path}.')
        print('I compiled and ran my unchanged hello example twice with my checkout cache unavailable.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--make', default='make')
    parser.add_argument('--cc', default=os.environ.get('CC', 'cc'))
    parser.add_argument('--evidence', required=True, type=Path)
    args = parser.parse_args()
    args.evidence = args.evidence.resolve()
    args.evidence.mkdir(parents=True, exist_ok=True)
    qualify(args.make, args.cc, args.evidence)
