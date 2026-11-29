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

before = report('boundary-qualified-before.json')
assert before == report('boundary-qualified-after.json')
for name, digest in before.items():
    assert sha(content('qualified-source/'+name)) == digest
    if args.check_current_source and not name.startswith('bin/'):
        assert sha((ROOT/name).read_bytes()) == digest
for name in ['tests/test_all_imports.nano', 'tests/test_std_modules_env_process_fs_binary.nano']:
    if args.check_current_source:
        assert content('qualified-source/'+name) == (ROOT/name).read_bytes()
for name, count in [('boundary-controls2.stderr', 7), ('boundary-adjacent-corrected.stderr', 32),
                    ('boundary-callables.stderr', 19), ('boundary-shapes.stderr', 10),
                    ('boundary-callable-unions.stderr', 8)]:
    text = content(name).decode()
    assert re.search(r'Ran '+str(count)+r' tests in [0-9.]+s\n\nOK(?: \(skipped=1\))?\n$', text), name
    assert 'FAIL' not in text and 'ERROR' not in text
assert 'heap-use-after-free' in content('root-mutation/run.stderr').decode()
mutation = report('root-mutation/result.json')
assert mutation['compile_exit_code'] == 0 and mutation['runtime_exit_code'] != 0
assert mutation['expected_heap_use_after_free'] is True
assert 'conflicting kinds' in content('baseline.stderr').decode()
assert 'incompatible stack kinds' in content('candidate-boundary.stderr').decode()
baseline = {row['name']: row['exit_code'] for row in report('boundary-baseline.json')}
assert baseline == {'producer': 0, 'candidate': 1, 'old': 0}
rows = report('original-route-boundary-results.json')
assert {row['name'] for row in rows} == {'test_all_imports', 'test_std_modules_env_process_fs_binary'}
assert all(row['compile_exit_code'] == row['runtime_exit_code'] == 0 for row in rows)
sanitized = report('sanitized-boundary/result.json')
assert sanitized['instrumented_units'] == ['nvm2c.c', 'nvm2c_shape.c', 'nvm2c_callables.c']
assert sanitized['other_objects'] == 'ordinary' and sanitized['detect_leaks'] is True
assert len(sanitized['commands']) == 10 and all(row['exit_code'] == 0 for row in sanitized['commands'])
print('I verify', len(manifest['files']), 'retained files, unchanged source/tool guards, focused and original component receipts.')
print('I retain 219/237 as the only complete corpus result; I establish no self-hosted, paired-platform or release acceptance.')
