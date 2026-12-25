#!/usr/bin/env python3
"""I verify retained bytes and scoped observations without running product code."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--check-current-source', action='store_true')
args = parser.parse_args()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sha = lambda value: hashlib.sha256(value).hexdigest()
manifest = json.loads((HERE/'manifest.json').read_text())
assert manifest['format'] == 'nanolang-component-blocks-v1'
assert manifest['qualification'] is False
assert manifest['whole_corpus_observed'] == {'passed': 219, 'failed': 18}
parts = []
for row in manifest['parts']:
    raw = (HERE/row['name']).read_bytes()
    assert len(raw) == row['size'] and sha(raw) == row['sha256']
    parts.append(raw)
raw = b''.join(parts)
assert len(raw) == manifest['archive_size'] and sha(raw) == manifest['archive_sha256']
blocks = {}
with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
    for item in archive:
        assert item.isfile() and re.fullmatch('[a-f0-9]{64}', item.name)
        assert item.name not in blocks
        block = archive.extractfile(item).read()
        assert 0 < len(block) <= manifest['block_size'] and sha(block) == item.name
        blocks[item.name] = block
assert set(blocks) == {block for row in manifest['files'].values() for block in row['blocks']}
for name, row in manifest['files'].items():
    assert not Path(name).is_absolute() and '..' not in Path(name).parts
    digest = hashlib.sha256()
    size = 0
    for block in row['blocks']:
        digest.update(blocks[block]); size += len(blocks[block])
    assert size == row['size'] and digest.hexdigest() == row['sha256'], name

def content(name):
    return b''.join(blocks[key] for key in manifest['files'][name]['blocks'])

def report(name):
    return json.loads(content(name))

before = report('guard-before-focused.json')
assert before == report('guard-after-focused.json')
for name, digest in before.items():
    assert sha(content('qualified-source/'+name)) == digest
    if args.check_current_source and not name.startswith('bin/'):
        assert sha((ROOT/name).read_bytes()) == digest
for name, count in [('final-focused.stderr', 3), ('qualified.stderr', 12)]:
    assert re.search(r'Ran '+str(count)+r' tests in [0-9.]+s\n\nOK\n$', content(name).decode())
assert '405 original host and new decode checks passing, 0 failing.' in content('original-host-controls-final.stdout').decode()
assert report('original-host-controls-final.json')['exit_code'] == 0
assert report('original-host-controls.json')['exit_code'] == 1
assert 'decode every foreign' in content('original-host-controls.c').decode()
for row in report('baseline.json'):
    assert row['exit_code'] == (1 if row['phase'] == 'old' else 0)
for row in report('production-route-results.json'):
    assert row['compile_exit_code'] == row['runtime_exit_code'] == 0
assert len(report('production-route-results.json')) == 2
products = [name for name in manifest['files'] if name.startswith('production-route/') and name.endswith('/result.json')]
assert len(products) == 2
for name in products:
    row = report(name)
    assert row['terminal'] and row['published'] and row['exit_code'] == 0
    assert row['before'] == row['after'] and row['budget_seconds'] == 120
    assert row['native_image'] == {'format': 'ELF64', 'architecture': 'arm64'}
sanitized = report('sanitized-result.json')
assert len(sanitized['rows']) == 4
assert all(row['exit_code'] == row['expected'] for row in sanitized['rows'])
assert sanitized['instrumented_units'] == ['nvm2c.c', 'nvm2c_shape.c', 'nvm2c_callables.c']
print('I verify', len(manifest['files']), 'retained files, declaration-only publication, original host boundaries and sanitizer observations.')
print('I retain 219/237 as the only complete corpus result; full corpus and release gates remain required.')
