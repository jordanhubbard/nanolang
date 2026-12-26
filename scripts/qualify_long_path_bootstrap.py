#!/usr/bin/env python3
"""I qualify Stage 1 from a fresh checkout of HEAD at a path of at least 300 characters."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MIN_PATH_LENGTH = 300


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--make', default='make', help='GNU Make executable')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('I require at least one build job.')

    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    temporary = Path(tempfile.mkdtemp(prefix='nano-long-path-')).resolve()
    worktree = temporary / 'source'
    while len(str(worktree)) < MIN_PATH_LENGTH:
        worktree /= 'stage1-bootstrap-' + 'x' * 45

    # I use fresh outputs and cache even when the parent Make exports overrides.
    env = os.environ.copy()
    for name in ('MAKEFLAGS', 'MFLAGS', 'MAKEOVERRIDES', 'GNUMAKEFLAGS'):
        env.pop(name, None)
    build = [args.make, '-f', 'GNUmakefile', f'-j{args.jobs}', 'OBJ_DIR=obj', 'BIN_DIR=bin',
             'LIB_DIR=lib', f'NANO_BUILD_CACHE={worktree / "obj/module_cache"}',
             'NANO_SHADOW_TIMEOUT_SECONDS=120', '.bootstrap1.built']
    try:
        subprocess.run(['git', 'worktree', 'add', '--detach', worktree, revision], cwd=ROOT, check=True)
        actual = worktree.resolve(strict=True)
        length = len(str(actual))
        if length < MIN_PATH_LENGTH:
            raise RuntimeError(f'I require a {MIN_PATH_LENGTH}-character checkout. I found {length}.')
        print(f'I build {revision} at a {length}-character path ({len(os.fsencode(actual))} bytes).', flush=True)
        print(f'I use {actual}.', flush=True)
        subprocess.run(build, cwd=actual, env=env, check=True)
        receipt = json.loads((actual / 'bin/nanoc_bootstrap.json').read_text())
        if (receipt.get('phase') != 'stage1' or receipt.get('root') != str(actual)
                or not (actual / '.bootstrap1.built').is_file()):
            raise RuntimeError('I require a Stage 1 receipt and Make checkpoint from this checkout.')
        subprocess.run(['git', 'worktree', 'remove', '--force', worktree], cwd=ROOT, check=True)
        shutil.rmtree(temporary)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f'{error}\nI retain any failure evidence under {temporary}.\n')
    print(f'I passed a fresh Stage 1 bootstrap at a {length}-character checkout path.')


if __name__ == '__main__':
    main()
