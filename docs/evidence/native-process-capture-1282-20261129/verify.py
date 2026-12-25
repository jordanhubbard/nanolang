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
for name, count in [('qualified-lowered.stderr', 9), ('qualified-lowered-adjacent.stderr', 20), ('original-capture.stderr', 1)]:
    assert re.search(r'Ran '+str(count)+r' tests? in [0-9.]+s\n\nOK\n$', content(name).decode()), name
assert '405 original host and new decode checks passing, 0 failing.' in content('original-host-controls.stdout').decode()
assert report('original-host-controls.json')['exit_code'] == 0
assert 'process_run' in content('old.stderr').decode()
assert [r['exit_code'] for r in report('baseline.json')] == [0, 0, 0, 1]
assert report('production-lowered-result.json') == {'compile_exit_code': 0, 'runtime_exit_code': 0}
products = [name for name in manifest['files'] if name.startswith('production-lowered-route/') and name.endswith('/result.json')]
assert len(products) == 1
product = report(products[0])
assert product['terminal'] and product['published'] and product['exit_code'] == 0
assert product['before'] == product['after'] and product['budget_seconds'] == 120
assert product['native_image'] == {'format': 'ELF64', 'architecture': 'arm64'}
mutation = report('copy-mutation/result.json')
assert mutation['build_exit_code'] == 0 and mutation['run_exit_code'] != 0 and mutation['expected_heap_use_after_free']
assert b'heap-use-after-free' in content('copy-mutation/run.stderr')
rows = report('sanitized-result.json')['rows']
assert len(rows) == 4 and all(row['exit_code'] == row['expected'] for row in rows)
core = content('qualified-source/src/runtime/process_capture_text.h').decode()
embedded = content('qualified-source/src/nanoisa/process_capture_source.h').decode().splitlines()
assert ''.join(json.loads(line) for line in embedded[2:-1]) == core
old = content('process_capture.original.h').decode()
wrapper = content('qualified-source/src/runtime/process_capture.h').decode()
def function(text, signature):
    start = text.index(signature)
    opened = text.index('{', start)
    depth = 1
    end = opened + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]
for signature in ['static int nl_process_capture_file(', 'static char *nl_process_read_capture(']:
    assert function(old, signature) == function(core, signature)
assert function(old, 'static DynArray *nl_process_capture_result(') == function(wrapper, 'static DynArray *nl_process_capture_result(')
expected = function(old, 'static inline DynArray* nl_process_run_capture(')
expected = expected.replace('static inline DynArray* nl_process_run_capture', 'static inline NanoProcessCapture nl_process_capture_text')
expected = expected.replace('    DynArray *result = dyn_array_new_with_capacity(ELEM_STRING, 3);\n    if (!result) return NULL;\n', '')
expected = expected.replace('nl_process_capture_error(result, ', 'nl_process_capture_error(')
expected = expected.replace('return nl_process_capture_result(result, WIFEXITED(status) ? WEXITSTATUS(status) : -1,\n                      stdout_text, stderr_text);',
                            'return (NanoProcessCapture){WIFEXITED(status) ? WEXITSTATUS(status) : -1,\n                                stdout_text, stderr_text};')
assert expected == function(core, 'static inline NanoProcessCapture nl_process_capture_text(')
code = content('qualified-source/src/nanoisa/nvm2c.c').decode()
assert '{"vm_process_run", "nhost_process_run", 1, TAG_STRING, TAG_ARRAY}' in code
assert '{"process_run", "nhost_process_run"' not in code
history = report('history-observation.json')
assert [row['exit_code'] for row in history] == [0, 0, 0, 1]
assert b'libreadline-dev' in content('qualified-source/.github/workflows/junit-seed-aot.yml')
assert b'rl_readline_wrapper' in content('history-translate.stderr')
print('I verify', len(manifest['files']), 'retained files, shared capture source, nine focused tests, original/adjacent controls and production publication.')
print('I retain the raw-name and readline adapter refusals; the only complete corpus result remains 219/237.')
