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
assert sha(manifest_raw) == '4a506a3d56465ff0b48fefe1b3028cc9bd02d2613406c735f232a08a60a8ac23'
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
for name, digest in before.items():
    assert sha(content('qualified-source/'+name)) == digest
    if args.check_current_source and not name.startswith('bin/'):
        assert sha((ROOT/name).read_bytes()) == digest
for name, count in [('qualified.stderr',8), ('adjacent.stderr',15)]:
    assert re.search(r'Ran '+str(count)+r' tests in [0-9.]+s\n\nOK\n$', content(name).decode()), name
assert '405 original host and new decode checks passing, 0 failing.' in content('original-host-controls.stdout').decode()
assert report('original-host-build.json')['exit_code'] == report('original-host-controls.json')['exit_code'] == 0
assert report('snapshot-mutation-build.json')['exit_code'] == 0
assert report('snapshot-mutation-run.json')['exit_code'] == 1
assert b'(== first "first")' in content('snapshot-mutation-run.stderr')
core = report('core-retirement-result.json')
assert core == [{'label':'core-provider','exit_code':0,'expected_leak':False},
                {'label':'core-leak-mutation','exit_code':1,'expected_leak':True}]
assert b'LeakSanitizer: detected memory leaks' in content('core-leak-mutation.stderr')
assert report('production-result.json') == {'name':'test_repl_history','compile_exit_code':0,'runtime_exit_code':0}
products = [n for n in manifest['files'] if n.startswith('production-route/') and n.endswith('/result.json')]
assert len(products) == 1
for name in products:
    row = report(name)
    assert row['terminal'] and row['published'] and row['exit_code'] == 0
    assert row['before'] == row['after'] and row['budget_seconds'] == 120
    assert row['native_image'] == {'format':'ELF64','architecture':'arm64'}
assert report('production-runtime.json')['timeout_seconds'] == 60
assert report('earlier-refusal.json')['exit_code'] == 1
assert b'rl_readline_wrapper' in content('earlier-refusal.stderr')
assert content('earlier-refusal.c') == b'prior C\0'
san = report('sanitized-result.json')
assert len(san['rows']) == 6 and all(r['exit_code'] == r['expected'] for r in san['rows'])
assert san['instrumented_units'] == ['nvm2c.c','nvm2c_shape.c','nvm2c_callables.c'] and san['other_objects'] == 'ordinary'
for name, row in report('reused-solver-guards.json').items():
    assert row['source_sha256'] == sha(content('qualified-source/'+name))
    assert row['retained_object_sha256'] == sha(content('retained-sanitized/'+Path(name).stem+'.o'))
assert report('embedded.json')['exit_code'] == 0
assert b'0 reserved names' in content('embedded.stdout')
assert b'PermissionError' in content('final-controls.stderr')
assert b'Cannot open' in content('resumed-controls.stderr')
assert b'NameError' in content('resumed-sanitized.stderr')
assert not content('corrected-sanitized.stderr')
source = content('qualified-source/src/nanoisa/nvm2c.c').decode()
assert source.count('"nhost_readline",') == 15
assert source.count('!strcmp(host->c_name, "nhost_readline")') == 1
nano = content('qualified-source/modules/readline/readline.nano').decode()
assert nano.count('return (snapshot_readline_text (rl_') == 3
assert 'owned_string_returns' not in report('qualified-source/modules/readline/module.json')
assert b'void rl_stifle_history_wrapper(int64_t max_entries);' in content('qualified-source/modules/readline/readline_helpers.h')
assert b'int64_t rl_append_history_wrapper(int64_t nelements, const char* filename);' in content('qualified-source/modules/readline/readline_helpers.h')
for name, row in report('actual-hosts.json').items():
    raw = content(row['retained'])
    assert len(raw) == row['bytes'] and sha(raw) == row['sha256']
    assert raw[:6] == b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20],'little') == 183
print('I verify',len(manifest['files']),'retained files, fifteen exact readline contracts, eight focused/fifteen adjacent methods and original history production publication.')
print('I retain borrowed snapshots and cleanup/refusal/hash/mutation controls. Complete corpus and release acceptance remain open.')
