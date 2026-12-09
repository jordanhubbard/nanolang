#!/usr/bin/env python3
"""I inspect retained component evidence without importing tests or running products."""
import argparse
import ast
import hashlib
import io
import json
import os
import re
import tarfile
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIN = '0d469056e5d0a968db3906b597589e90997d71b16ddb53b4d08a6622baf23f21'
PRODUCT = '4e0d06879c4d22534fbc672868a42b3fca9b266e'
COUNTS = [5, 7, 3, 9, 6, 8, 4, 5, 5, 7]
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-current-source', action='store_true')
    args = parser.parse_args()
    raw = (HERE / 'manifest.json').read_bytes()
    assert sha(raw) == PIN, 'I refuse an altered manifest'
    m = json.loads(raw)
    assert m['format'] == 'nanolang-component-blocks-v1'
    assert m['qualification'] is False and m['whole_release'] is False
    assert m['product'] == PRODUCT
    assert (m['registered_targets'], m['original_methods_passed'], m['original_skips']) == (10, 59, 0)
    parts = []
    for i, row in enumerate(m['parts']):
        assert row['name'] == f'blocks-{i:03d}.tar.gz.part'
        raw = (HERE / row['name']).read_bytes()
        assert len(raw) == row['size'] and sha(raw) == row['sha256']
        parts.append(raw)
    archive = b''.join(parts)
    assert len(archive) == m['archive_size'] and sha(archive) == m['archive_sha256']
    blocks = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
        for member in tar:
            assert member.isfile() and re.fullmatch('[0-9a-f]{64}', member.name)
            assert member.name not in blocks and 0 < member.size <= m['block_size'] == 65536
            raw = tar.extractfile(member).read()
            assert sha(raw) == member.name
            blocks[member.name] = raw
    used = set()

    def read(name):
        row = m['files'][name]
        raw = b''.join(blocks[key] for key in row['blocks'])
        used.update(row['blocks'])
        assert len(raw) == row['size'] and sha(raw) == row['sha256'], name
        return raw

    for name, row in m['files'].items():
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        assert row['kind'] in ('file', 'symlink')
        read(name)  # I inspect link text, never follow retained symlinks.
    assert used == set(blocks)
    load = lambda name: json.loads(read('cohort/' + name))
    q = load('result.json')
    assert q == load('state.json')
    assert q['product'] == PRODUCT and q['terminal'] and q['phase'] == 'passed'
    assert q['exit_code'] == 0 and q['component_cohort_passed'] and q['guards_match']
    assert q['qualification'] is False and q['whole_release'] is False
    assert q['before'] == q['after'] and len(q['before']) == 4306
    assert q['reported_method_counts'] == COUNTS and q['skip_reports'] == []
    assert q['complete_method_selection']
    assert sha(read('cohort/controller.py')) == q['controller_sha256']
    guards = json.loads(read('guarded-source.json'))
    assert len(guards) == 4305
    for name, row in guards.items():
        assert {k: row[k] for k in ('kind', 'sha256')} == q['before'][name]
        assert row['retained'] == 'guarded-source/' + name
        assert sha(read(row['retained'])) == row['sha256']
        if args.check_current_source:
            path = ROOT / name
            raw = os.readlink(path).encode() if row['kind'] == 'symlink' else path.read_bytes()
            assert sha(raw) == row['sha256'], name
    methods = []
    modules = sorted({name.rsplit('.', 2)[0] for name in q['expected_methods']})
    for module in modules:
        tree = ast.parse(read('guarded-source/' + module.replace('.', '/') + '.py'))
        for cls in tree.body:
            if isinstance(cls, ast.ClassDef):
                methods.extend(module + '.' + cls.name + '.' + fn.name for fn in cls.body
                               if isinstance(fn, ast.FunctionDef) and fn.name.startswith('test_'))
    assert sorted(methods) == q['expected_methods'] == q['observed_methods'] and len(methods) == 59
    stderr = re.sub(r'\x1b\[[0-9;]*m', '', read('cohort/cohort.stderr').decode())
    assert sorted(re.findall(r'^test_\w+ \(([^)]+)\) \.\.\. ok$', stderr, re.M)) == sorted(methods)
    assert list(map(int, re.findall(r'^Ran (\d+) tests? in ', stderr, re.M))) == COUNTS
    assert len(re.findall(r'^OK$', stderr, re.M)) == 10 and 'skipped' not in stderr.lower()
    assert len(q['commands']) == 2 and all(c['returncode'] == 0 for c in q['commands'])
    targets = ['test-native-' + name for name in ['projection-width', 'record-variant', 'unused-imports',
               'process-capture', 'stringbuilder', 'readline', 'timing', 'process-artifacts', 'peg', 'pybridge']]
    assert q['commands'][1]['argv'] == ['make', '-j1', *targets]
    lease = load('worker-reservation-current.json')
    admission = load('lease-watchdog-admission.json')
    assert lease['lease']['current'] is True
    assert q['fence'] == lease['fence'] == admission['fence'] == 65
    assert q['lease_record_id'] == lease['record_id'] == admission['record_id']
    assert str(q['pid']) in admission['roots'] and admission['margin_seconds'] == 30
    assert datetime.fromisoformat(q['ended_utc']) < datetime.fromisoformat(lease['expires'].replace('Z', '+00:00')) - timedelta(seconds=30)
    assert load('lease-watchdog-completed.json')['owned_controllers_terminal'] is True
    assert 'cohort/lease-watchdog-interruption.json' not in m['files']
    images = 0
    for name, row in m['files'].items():
        if row['kind'] == 'file' and (name.startswith('cohort/cases/') or name.startswith('guarded-source/bin/')):
            raw = read(name)
            if raw.startswith(b'\x7fELF'):
                assert raw[4:6] == b'\x02\x01' and int.from_bytes(raw[18:20], 'little') == 183, name
                images += 1
    assert images > 100
    comparison = load('whole237-tool-comparison.json')
    assert len(comparison) == 4
    for name, row in comparison.items():
        assert row['same_actual_image'] is True
        assert row['whole237_sha256'] == row['component_sha256'] == guards[name]['sha256']
    print(f'I verify all {len(m["files"])} retained files, 4305 guarded sources/tools, {images} ARM64 ELF images and all 59 original methods across ten targets. Full stage/platform/release acceptance remains open.')


if __name__ == '__main__':
    main()
