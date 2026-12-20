#!/usr/bin/env python3
"""I keep docs/EXAMPLES_INDEX.md aligned with the examples/ tree.

I check, without building anything:

1. The stated total and root counts match the `.nano` files on disk.
2. The Directory Counts table lists every directory that holds `.nano` files,
   with the exact per-directory count, and nothing that no longer exists.
3. Every `examples/...` path cited by the index, examples/README.md,
   docs/LEARNING_PATH.md and the userguide example pages exists.
4. Every literal `*.nano` path named in examples/Makefile exists.
5. Each 5.2.0 headline feature has an example that exists and is indexed.
6. Every example that declares an NSI service also declares its `# Grants:`.

I exit 0 when aligned and 1 with one line per problem otherwise.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The 5.2.0 headline features and the examples that teach them (task 01a287cb).
FEATURE_EXAMPLES: dict[str, list[str]] = {
    'ownership/affine': ['examples/language/nl_affine_resource_demo.nano',
                         'examples/language/nl_ownership_borrows.nano'],
    'records/unions': ['examples/language/nl_records_unions.nano'],
    'NanoISA/NanoVirt': ['examples/nanoisa/nanovirt_stack_machine.nano',
                         'examples/nanoisa/nanolang_shapes.nasm'],
    'File/Result service': ['examples/services/file_service_roundtrip.nano'],
    'Socket service': ['examples/services/socket_service_client.nano'],
    'REPL': ['examples/repl/repl_inventory.nano',
             'examples/repl/repl_inventory.session',
             'examples/language/full_repl.nano'],
    'native/FFI': ['examples/ffi/ffi_native_module.nano',
                   'examples/ffi/native_checksum/module.json',
                   'examples/advanced/ffi_tutorial.nano'],
}

# Pages that cite example paths and must not point at retired files.
CITING_DOCS = [
    'docs/EXAMPLES_INDEX.md',
    'examples/README.md',
    'docs/LEARNING_PATH.md',
    'userguide/07_examples.md',
    'userguide/appendices/a_examples_gallery.md',
]

PATH_RE = re.compile(r'(?<![\w/.-])(examples/[A-Za-z0-9_./-]+)')
# GitHub links such as .../blob/main/examples/advanced/x.nano cite a path too.
URL_RE = re.compile(r'/(?:blob|tree)/main/(examples/[A-Za-z0-9_./-]+)')
COUNT_RES = [
    ('userguide/appendices/a_examples_gallery.md', re.compile(r'Browse all (\d+) `\.nano` files')),
    ('userguide/07_examples.md', re.compile(r'I keep (\d+) `\.nano` example files')),
]
TOTAL_RE = re.compile(r'I have (\d+) `\.nano` files under `examples/`: (\d+) at the directory root')
ROW_RE = re.compile(r'^\|\s*`(examples/[^`]*)`\s*\|\s*(\d+)\s*\|')


def nano_files(root: Path) -> list[Path]:
    examples = root / 'examples'
    return sorted(p for p in examples.rglob('*.nano')
                  if not any(part.startswith('.') for part in p.relative_to(examples).parts))


def directory_counts(root: Path, files: list[Path]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in files:
        key = path.parent.relative_to(root).as_posix() + '/'
        counts[key] = counts.get(key, 0) + 1
    return counts


def cited_paths(text: str) -> set[str]:
    found = set()
    for match in list(PATH_RE.finditer(text)) + list(URL_RE.finditer(text)):
        path = match.group(1).rstrip('.,);:')
        if any(ch in path for ch in '*%<>{}') or path.endswith('_'):
            continue
        found.add(path)
    return found


def check(root: Path) -> list[str]:
    problems: list[str] = []
    files = nano_files(root)
    index_path = root / 'docs/EXAMPLES_INDEX.md'
    index = index_path.read_text(encoding='utf-8')

    total = TOTAL_RE.search(index)
    root_count = sum(1 for p in files if p.parent == root / 'examples')
    if not total:
        problems.append('EXAMPLES_INDEX.md: missing the "I have N `.nano` files" total sentence')
    else:
        if int(total.group(1)) != len(files):
            problems.append(f'EXAMPLES_INDEX.md: states {total.group(1)} .nano files, disk has {len(files)}')
        if int(total.group(2)) != root_count:
            problems.append(f'EXAMPLES_INDEX.md: states {total.group(2)} root files, disk has {root_count}')

    for doc, pattern in COUNT_RES:
        path = root / doc
        if path.exists():
            stated = pattern.search(path.read_text(encoding='utf-8'))
            if stated and int(stated.group(1)) != len(files):
                problems.append(f'{doc}: states {stated.group(1)} .nano files, disk has {len(files)}')

    table: dict[str, int] = {}
    for line in index.splitlines():
        row = ROW_RE.match(line)
        if row:
            table[row.group(1)] = int(row.group(2))
    actual = directory_counts(root, files)
    for directory, count in sorted(actual.items()):
        if directory not in table:
            problems.append(f'EXAMPLES_INDEX.md: Directory Counts lacks `{directory}` ({count} files)')
        elif table[directory] != count:
            problems.append(f'EXAMPLES_INDEX.md: `{directory}` listed as {table[directory]}, disk has {count}')
    for directory in sorted(set(table) - set(actual)):
        problems.append(f'EXAMPLES_INDEX.md: Directory Counts lists `{directory}`, which has no .nano files')
    if table and sum(table.values()) != len(files):
        problems.append(f'EXAMPLES_INDEX.md: Directory Counts sum to {sum(table.values())}, disk has {len(files)}')

    for doc in CITING_DOCS:
        path = root / doc
        if not path.exists():
            problems.append(f'{doc}: missing')
            continue
        for cited in sorted(cited_paths(path.read_text(encoding='utf-8'))):
            if not (root / cited).exists():
                problems.append(f'{doc}: cites missing {cited}')

    makefile = (root / 'examples/Makefile').read_text(encoding='utf-8')
    for token in sorted(set(re.findall(r'(?<![\w$(/%*.-])([A-Za-z0-9_][A-Za-z0-9_/.-]*\.nano)\b', makefile))):
        if '%' in token or '*' in token:
            continue
        # Recipes use examples/-relative paths; comments may cite a repo-root
        # path or a bare file name, which must still name a real example.
        candidates = [root / 'examples' / token, root / token]
        if '/' not in token:
            candidates.extend((root / 'examples').rglob(token))
        if not any(Path(c).exists() for c in candidates):
            problems.append(f'examples/Makefile: names missing {token}')

    for feature, paths in FEATURE_EXAMPLES.items():
        for rel in paths:
            if not (root / rel).exists():
                problems.append(f'feature {feature}: {rel} is missing')
            elif rel not in index:
                problems.append(f'feature {feature}: {rel} is not listed in EXAMPLES_INDEX.md')

    for path in files:
        text = path.read_text(encoding='utf-8', errors='replace')
        if re.search(r'^service\s+"nsi:', text, re.M) and not re.search(r'^# Grants:\s*\S', text, re.M):
            problems.append(f'{path.relative_to(root)}: declares an NSI service but no `# Grants:` header')
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args(argv)
    problems = check(args.root.resolve())
    for problem in problems:
        print(problem)
    if problems:
        print(f'examples index: {len(problems)} problem(s)')
        return 1
    files = nano_files(args.root.resolve())
    print(f'examples index: aligned ({len(files)} .nano files, '
          f'{len(directory_counts(args.root.resolve(), files))} directories)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
