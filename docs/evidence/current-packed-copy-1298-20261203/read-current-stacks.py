"""I retain my accepted sample's collapsed leaves and actual copy call site as data."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'receipt', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    assert receipt['accepted_observation'] and receipt['artifact'] == 15691123835
    raw = args.archive.read_bytes()
    sha = lambda value: hashlib.sha256(value).hexdigest()
    assert len(raw) == receipt['zip_bytes'] and sha(raw) == receipt['zip_sha256']
    with zipfile.ZipFile(args.archive) as archive:
        assert archive.testzip() is None
        sample = archive.read('dispatch-start.sample.txt')
        image = archive.read('images/nanoc_c')
        assert sha(image) == json.loads(archive.read('images-before.json'))['nanoc_c']
        source = json.loads(archive.read('sources-before.json'))['src/env.c']
    lines = sample.decode().splitlines()
    begin = lines.index('Sort by top of stack, same collapsed (when >= 5):') + 1
    end = lines.index('Binary Images:', begin)
    top = []
    for line in lines[begin:end]:
        if not line.strip():
            continue
        match = re.fullmatch(r'\s+(.+?)  \(in ([^)]+)\)\s+(\d+)\s*', line)
        assert match, line
        top.append(dict(symbol=match[1], image=match[2], collapsed_samples=int(match[3])))
    stack = []
    callers = collections.Counter()
    for line in lines:
        if line.startswith('Total number in stack'):
            break
        match = re.fullmatch(r'[ +!|:]*?(\d+) (.+?)  \(in ([^)]+)\)(.*)', line)
        if not match:
            continue
        depth = match.start(1)
        while stack and stack[-1][0] >= depth:
            stack.pop()
        if match[2] == '_platform_memmove':
            assert stack
            callers[stack[-1][1]] += int(match[1])
        stack.append((depth, match[2] + match[4].split(' [')[0].rstrip()))
    assert sum(callers.values()) == next(row['collapsed_samples'] for row in top
        if row['symbol'] == '_platform_memmove') == 96
    assert callers['create_struct_owned_impl + 796'] == 89
    tool = Path(shutil.which('llvm-objdump')).resolve()
    with tempfile.TemporaryDirectory(prefix='copy-disassembly-', dir=args.archive.parent) as temporary:
        target = Path(temporary) / 'nanoc_c'
        target.write_bytes(image)
        commands = [
            [str(tool), '--disassemble', '--disassemble-symbols=_create_struct_owned_impl', str(target)],
            [str(tool), '--macho', '--indirect-symbols', str(target)],
        ]
        disassembly, indirect = [subprocess.check_output(command, text=True) for command in commands]
    assert '100029840:' in disassembly and '0x1002ba184' in disassembly
    assert re.search(r'^0x00000001002ba184\s+\d+ _memcpy$', indirect, re.M)
    selected = []
    for line in disassembly.splitlines():
        match = re.match(r'([0-9a-f]+):', line)
        if match and 0x100029804 <= int(match[1], 16) <= 0x100029850:
            selected.append(line)
    assert len(selected) == 20
    report = dict(artifact=receipt['artifact'], product=receipt['product'],
        sample_sha256=sha(sample), image_sha256=sha(image), env_source=source,
        collapsed_top=top, memmove_immediate_callers=dict(callers),
        disassembly_tool=dict(path=str(tool), sha256=sha(tool.read_bytes())),
        selected_instructions=selected,
        memcpy_stub=next(line for line in indirect.splitlines() if line.startswith('0x00000001002ba184')),
        interpretation='I observe 89 memory-copy leaf samples returning to create_struct_owned_impl+796. '
            'The actual retained image places that return immediately after the memcpy in my inlined '
            'canonical private packed-copy branch. This establishes that the path executes; '
            'it does not measure its byte-span distribution, whole-phase cost or paired speedup.',
        native_product_execution=False, accepted_speedup=False, accepted_release=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(leaves=len(top), memmove_samples=sum(callers.values()),
        canonical_private_copy_samples=89, accepted_speedup=False)))


if __name__ == '__main__':
    main()
