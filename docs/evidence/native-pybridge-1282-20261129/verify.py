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
manifest_raw = (HERE/'manifest.json').read_bytes()
assert sha(manifest_raw) == 'a379aef74568441a4bdef710dac4fecd579cd96d398c99a688b75eb3b409a1b4'
manifest = json.loads(manifest_raw)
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

before = report('qualified-before.json')
assert before == report('qualified-after.json')
for name,digest in before.items():
    assert sha(content('qualified-source/'+name)) == digest
    if args.check_current_source and not name.startswith('bin/'):
        assert sha((ROOT/name).read_bytes()) == digest
assert re.search(r'Ran 18 tests in [0-9.]+s\n\nOK\n$',content('verified.stderr').decode())
assert b'405 original host and new decode checks passing, 0 failing.' in content('original-host-controls.stdout')
for prefix,published in [('baseline/',False),('production-route/',True)]:
    receipts = [n for n in manifest['files'] if n.startswith(prefix) and n.endswith('/result.json')]
    assert len(receipts) == 3
    for name in receipts:
        row=report(name)
        assert row['terminal'] and row['published'] == published and row['budget_seconds'] == 120
        assert row['exit_code'] == (0 if published else 1)
        if published:
            assert row['before'] == row['after']
            assert row['native_image'] == {'format':'ELF64','architecture':'arm64'}
        else:
            assert b'requires an exact library binding' in content(name.replace('result.json','publisher.stderr'))
            assert [h for n,h in row['before'].items() if n.endswith('/bin/nvm2c')] == [sha(content('nvm2c-predecessor'))]
for name in ['test_pybridge_smoke','test_pybridge_full','test_pybridge_matplotlib_smoke']:
    row=report('production-runtime-'+name+'.json')
    assert row['exit_code'] == 0 and row['timeout_seconds'] == 60
assert len(report('production-results.json')) == 3
assert report('phase-guard-explanation.json')['unchanged_product_tools_originals']
for row in report('argument-mutations.json'):
    assert row['detected'] and row['exit_code'] < 0
    assert report(row['name']+'-mutation-build.json')['exit_code'] == 0
    assert report(row['name']+'-mutation-run.json')['exit_code'] == row['exit_code']
assert report('provider-leak-run.json')['exit_code'] != 0
assert b'LeakSanitizer: detected memory leaks' in content('provider-leak-run.stderr')
for row in report('actual-hosts.json'):
    raw=content(row['retained']);assert sha(raw)==row['sha256'] and len(raw)==row['bytes']
    assert raw[:6] == b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20],'little') == 183
assert b' mpl_render_png__nano_string_release_v1' in content('matplotlib-exports.stdout')
assert b' nl_pybridge_' not in content('matplotlib-exports.stdout')
plots=report('actual-png-results.json');assert len(plots)==2
for row in plots:
    raw=content(row['name']);assert raw.startswith(b'\x89PNG\r\n\x1a\n')
    assert sha(raw)==row['sha256'] and len(raw)==row['bytes'] and row['all_chunk_crcs_valid']
for name in ['embedded','shadow-policy']:
    assert report(name+'.json')['exit_code']==0
source=content('qualified-source/src/nanoisa/nvm2c.c').decode();assert source.count('"nhost_pybridge",')==14
assert 'static inline' in content('qualified-source/modules/pybridge_matplotlib/pybridge_matplotlib.c').decode()
assert 'dylib_path' not in content('qualified-source/modules/pybridge/pybridge.nano').decode()
print('I verify all retained bytes,18 focused/adjacent methods,405 host/decode controls,three original120/60 publications,actual PNGs and scoped ownership/refusal controls. Complete corpus and release acceptance remain open.')
