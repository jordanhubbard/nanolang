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

before = report('qualified-before.json')
assert before == report('qualified-after.json')
for name, digest in before.items():
    assert sha(content('qualified-source/'+name)) == digest
    if args.check_current_source and not name.startswith('bin/'):
        assert sha((ROOT/name).read_bytes()) == digest
for name, count in [('qualified.stderr',6), ('adjacent.stderr',9)]:
    assert re.search(r'Ran '+str(count)+r' tests in [0-9.]+s\n\nOK\n$', content(name).decode()), name
assert '405 original host and new decode checks passing, 0 failing.' in content('original-host-controls.stdout').decode()
assert report('original-host-controls.json')['exit_code'] == 0
for row in report('baseline.json'):
    assert row['exit_code'] == (1 if row['phase'] == 'old' else 0)
assert report('same-c-exported.json')['exit_code'] == 0 and report('same-c-exported.json')['same_generated_c']
assert b'undefined symbol: gc_release' in content('actual-provider-loader.txt')
production = report('production-result.json')
assert len(production)==3 and {row['name'] for row in production} == {'test_import_aliasing','test_std_collections','test_std_lib_collections'}
assert all(row['compile_exit_code']==row['runtime_exit_code']==0 for row in production)
products = [name for name in manifest['files'] if name.startswith('production-route/') and name.endswith('/result.json')]
assert len(products)==3
for name in products:
    row=report(name)
    assert row['terminal'] and row['published'] and row['exit_code']==0
    assert row['before']==row['after'] and row['budget_seconds']==120
    assert row['native_image']=={'format':'ELF64','architecture':'arm64'}
mutation=report('release-mutation/result.json')
assert mutation['build_exit_code']==0 and mutation['runtime_exit_code']!=0 and mutation['expected_leak']
assert b'LeakSanitizer: detected memory leaks' in content('release-mutation/run.stderr')
for name,row in report('actual-hosts.json').items():
    assert sha(content(row['retained']))==row['sha256']
    assert len(content(row['retained']))==row['bytes']
    image=content(row['retained'])
    assert image[:6]==b'\x7fELF\x02\x01' and int.from_bytes(image[18:20],'little')==183
sanitized=report('sanitized-result.json')
assert len(sanitized['rows'])==5 and all(row['exit_code']==row['expected'] for row in sanitized['rows'])
assert sanitized['instrumented_units']==['nvm2c.c','nvm2c_shape.c','nvm2c_callables.c']
source=content('qualified-source/src/nanoisa/nvm2c.c').decode()
assert source.count('"nhost_stringbuilder",')==9
assert source.count('!strcmp(host->c_name, "nhost_stringbuilder")')==2
provider=content('qualified-source/modules/std/collections/collections.h').decode()
assert 'void nl_sb_to_string__nano_string_release_v1(const char *result);' in provider
metadata=report('qualified-source/modules/std/collections/module.json')
assert metadata['owned_string_returns']==['nl_sb_to_string']
adjacent=report('adjacent-retained/inputs-tools-before-after.json')
assert adjacent['inputs']['src/nanoisa/nvm2c.c']==before['src/nanoisa/nvm2c.c']
for name in ['modules/std/collections/collections.c','modules/std/collections/collections.h']:
    assert adjacent['inputs'][name]==before[name]
print('I verify',len(manifest['files']),'retained files, nine exact StringBuilder contracts, six focused/nine adjacent methods and three original production publications.')
print('I retain the provider and release/hash/refusal controls; full corpus and release acceptance remain open.')
