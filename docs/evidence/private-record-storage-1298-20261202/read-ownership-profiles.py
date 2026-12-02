"""I reuse my frozen per-archive ownership reader; I run no native product."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import zipfile

p = argparse.ArgumentParser()
p.add_argument('metadata', type=Path)
p.add_argument('archives', type=Path)
p.add_argument('--repository', type=Path, required=True)
p.add_argument('--head', required=True)
p.add_argument('--run-id', type=int, required=True)
a = p.parse_args()
origin = '0cecb19ee5447ae68ac275471155112c65279875'
path = 'docs/evidence/journal-hosted-f6d-20261130/verify-final.py'
source = subprocess.check_output(['git', 'show', origin + ':' + path], cwd=a.repository).decode()
# The current unchanged workflow retains three additional images. I preserve
# every other per-archive assertion; the old controller's dated window belongs
# to its historical run and is not executed by this new offline controller.
assert source.count('assert len(images)==9') == 1
adapted = source.replace('assert len(images)==9', 'assert len(images)==12')
functions = [node for node in ast.parse(adapted).body
             if isinstance(node, ast.FunctionDef) and node.name in {'blob', 'canonical', 'verify'}]
assert [node.name for node in functions] == ['blob', 'canonical', 'verify']
metadata = json.loads(a.metadata.read_text())
artifacts = metadata['artifacts']
expected = {'parser-ownership-' + name for name in [
    'ubuntu-24.04-gcc-normal', 'ubuntu-24.04-gcc-san',
    'ubuntu-24.04-clang-normal', 'ubuntu-24.04-clang-san', 'xcode-27-cc-normal']}
assert metadata['total_count'] == len(artifacts) == 5 and {m['name'] for m in artifacts} == expected
git = subprocess.Popen(['git', 'cat-file', '--batch'], cwd=a.repository, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
namespace = dict(HEAD=a.head, p=git, cache={}, hashlib=hashlib, zipfile=zipfile, io=io, json=json)
exec(compile(ast.Module(body=functions, type_ignores=[]), '<frozen-ownership-helpers>', 'exec'), namespace)
images_expected = {'bin/nanoc_c', 'bin/nanoc-ffi', *{'obj/test_' + name for name in [
    'parser_spread_ownership', 'eval_record_binding_ownership', 'env_shared_values',
    'eval_cross_environment', 'eval_result_lifetime', 'eval_value_journal',
    'eval_hashmap_ownership', 'journal_resource_storage', 'eval_fresh_record_returns',
    'eval_record_call_origins']}}
results = []
try:
    for meta in artifacts:
        assert meta['workflow_run']['id'] == a.run_id and meta['workflow_run']['head_sha'] == a.head
        archive = a.archives / (str(meta['id']) + '.zip')
        result = namespace['verify'](meta, archive)
        assert set(result['images']) == images_expected
        with zipfile.ZipFile(archive) as z:
            prefix = '.test_output/parser-ownership/'
            sources = json.loads(z.read(prefix + 'source-before.json'))
            assert {'src/env.c', 'src/eval/value_journal.inc', 'src/eval/record_storage.inc', 'tests/test_eval.c'} <= sources.keys()
            for name in result['images']:
                raw = z.read(name)
                if 'xcode-27' in meta['name']:
                    assert raw[:4] == b'\xcf\xfa\xed\xfe' and struct.unpack_from('<I', raw, 4)[0] == 0x0100000c
                else:
                    assert raw[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<H', raw, 18)[0] == 62
            storage = z.read(prefix + 'resource-storage.log').decode()
            for text in ['I reuse retired metadata, preserve spill history and survive both shared clear orders;',
                         'I refuse chunk, spill and shared-metadata allocation failures.',
                         'I preserve live keys and retired generations across relocation and rehash.']:
                assert text in storage
            fresh = z.read(prefix + 'fresh-record-returns.log').decode()
            rows = [json.loads(line) for line in fresh.splitlines() if line.startswith('{"carrier":')]
            assert [r['carrier'] for r in rows] == [0, 1]
            origins = [json.loads(line) for line in fresh.splitlines() if line.startswith('{"origin_case":')]
            assert [(r['origin_case'], r['carrier']) for r in origins] == [(name, c) for c in [0, 1] for name in [
                'shallow-local', 'forward-through-binding', 'conditional-return', 'forward-chain-pressure']]
            assert [r['metadata'] for r in origins] == [4, 4, 4, 259] * 2
            for c in [0, 1]:
                assert f'I preserve unregistered C roots, unproven copies and borrowed identity in mode {c}.' in fresh
            for log in [storage, fresh]:
                assert 'ERROR: AddressSanitizer:' not in log and 'runtime error:' not in log
        results.append(result)
    print(json.dumps(dict(head=a.head, run=a.run_id, profiles=results,
                          total_bytes=sum(r['bytes'] for r in results),
                          reused_reader=origin + ':' + path,
                          reused_reader_sha256=hashlib.sha256(source.encode()).hexdigest(),
                          adaptation='I change only the helper image-count assertion from9 to12 and add current image/architecture/control checks.',
                          limits='I verify the declared source/image/log cohort, not a complete tool/SDK closure or release acceptance.',
                          native_execution=False, release_accepted=False), indent=2))
finally:
    git.stdin.close()
    assert git.wait(timeout=10) == 0
