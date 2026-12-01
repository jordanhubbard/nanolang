#!/usr/bin/env python3
"""I inspect retained observations without executing a native product."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

PIN = '5eb2e3feb1647e1aae4b34d1e9acd3b57a57adfa9b3f6a803ec3847d8bcfaead'
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def verify(capsule, repo, current=False):
    raw = (capsule/'manifest.json').read_bytes()
    assert sha(raw) == PIN, 'I refuse a changed manifest.'
    m = json.loads(raw)
    chunks = []
    for part in m['archive']['parts']:
        raw = (capsule/part['path']).read_bytes()
        assert len(raw) == part['bytes'] and sha(raw) == part['sha256'], 'I refuse a changed archive part.'
        chunks.append(raw)
    packed = b''.join(chunks)
    assert len(packed) == m['archive']['bytes'] and sha(packed) == m['archive']['sha256']
    chunks.clear()
    data, found = {}, set()
    with tarfile.open(fileobj=io.BytesIO(packed), mode='r|gz') as tar:
        for member in tar:
            assert member.isfile() and member.name in m['files'] and member.name not in found
            found.add(member.name)
            expected = m['files'][member.name]
            assert member.size == expected['bytes']
            stream = tar.extractfile(member)
            if member.name.startswith('images/'):
                digest, size, head, tail = hashlib.sha256(), 0, b'', b''
                asan = ubsan = False
                while chunk := stream.read(1024*1024):
                    digest.update(chunk); size += len(chunk)
                    if not head: head = chunk[:64]
                    joined = tail+chunk
                    asan |= b'__asan_init' in joined
                    ubsan |= b'__ubsan_handle_' in joined
                    tail = joined[-64:]
                assert size == expected['bytes'] and digest.hexdigest() == expected['sha256']
                assert head[:6] == b'\x7fELF\x02\x01' and int.from_bytes(head[18:20], 'little') == 183
                assert asan == ubsan == m['images'][member.name]['sanitized']
            else:
                raw = stream.read(); assert sha(raw) == expected['sha256']
                data[member.name] = raw
    assert found == set(m['files']) and len(m['images']) == 7
    read = lambda name: json.loads(data['observations/'+name])
    text = lambda name: data['observations/'+name].decode()
    basic = ['repl-return','repl-argument','program-argument']
    reentry = ['reentrant-repl-same','reentrant-repl-cross','reentrant-program-same','reentrant-program-cross']
    for side in ['prior','candidate']:
        assert read('baseline/'+side+'-source-before.json') == read('baseline/'+side+'-source-after.json')
        for case in basic:
            stem='baseline/'+side+'-'+case
            assert read(stem+'/result.json')['exit'] == (0 if side == 'prior' else 1)
            if side == 'prior': assert not text(stem+'/stderr')
            else: assert 'ERROR: AddressSanitizer: heap-use-after-free' in text(stem+'/stderr')
        source = read('baseline/'+side+'-source-before.json')
        assert source['tests/test_eval_shadow_array_entries.c'] == sha(data['controllers/entries-first-fixture.c'])
    for stage in ['fixed-entries','reentrant-entries','active-outer-final','active-outer-clean','san-continuation']:
        assert read(stage+'/source-before.json') == read(stage+'/source-after.json')
    assert read('original-regressions/source-before.json') == read('original-regressions/terminal-source-after.json')
    assert read('san-continuation/prior-source-before.json') == read('san-continuation/prior-source-after.json')
    for stage, source, diagnostic in [
        ('active-outer-entries','entries-active-outer-v1.c','pending->value.type == VAL_ARRAY'),
        ('active-outer-admitted','entries-active-outer-v2.c','kept.type == VAL_ARRAY')]:
        assert read(stage+'/source-before.json')['tests/test_eval_shadow_array_entries.c'] == sha(data['controllers/'+source])
        assert read(stage+'/normal-reentrant-repl-same/result.json')['exit'] == -6
        assert diagnostic in text(stage+'/normal-reentrant-repl-same/stderr')
    older = ['container','pending','completed','foreign-child','cross-environment','post-scope-return','post-scope-argument']
    for profile in ['normal','san']:
        assert read('active-outer-clean/'+profile+'-refusals/result.json')['exit'] == 0
        assert '-UNDEBUG' in text('active-outer-clean/'+profile+'-refusals/stdout')
        for case in basic+reentry:
            stem='active-outer-clean/'+profile+'-'+case
            assert read(stem+'/result.json')['exit'] == 0 and not text(stem+'/stderr')
            expected = 'I preserve my '+case if case in basic else 'I restore my active outer shadow owner and export context after '+case
            assert expected in text(stem+'/stdout')
        stdout = text('original-regressions/'+profile+'-focused/stdout')
        rows = [json.loads(x) for x in stdout.splitlines() if x.startswith('{"case":')]
        assert len(rows) == 21 and all(r['actual_reclaims'] == r['expected_reclaims'] for r in rows)
        assert 'I retire all 512 displayed STRING results' in stdout
        for case in older:
            stem = ('original-regressions/normal-review-' if profile == 'normal' else 'san-continuation/san-review-')+case
            assert read(stem+'/result.json')['exit'] == 0 and not text(stem+'/stderr')
    assert read('original-regressions/normal-focused/result.json')['exit'] == 0
    assert read('original-regressions/normal-evaluator/result.json')['exit'] == 0
    assert read('original-regressions/san-focused/result.json')['exit'] == 2
    assert '3023 byte(s) leaked in 85 allocation(s)' in text('original-regressions/san-focused/stderr')
    assert read('san-continuation/prior-effects/result.json')['exit'] == 2
    assert '3023 byte(s) leaked in 85 allocation(s)' in text('san-continuation/prior-effects/stderr')
    assert read('san-continuation/san-evaluator/result.json')['exit'] == 2
    assert '5745 byte(s) leaked in 149 allocation(s)' in text('san-continuation/san-evaluator/stderr')
    for name in ['claude-review.json','claude-followup.json','claude-final.json']:
        r=json.loads(data['controllers/'+name]);assert not r['is_error'] and r['session_id'] == 'a12dd8f2-96f4-49c1-a4e6-88147802c0fc'
    # I bind each product version to its Git tree, with one final eval.c overlay.
    for stage, filename, base, overlay in [
        ('baseline','prior-source-before.json',m['prior'],False),
        ('baseline','candidate-source-before.json',m['base'],False),
        ('active-outer-clean','source-before.json',m['base'],True)]:
        sources=read(stage+'/'+filename)
        names=[n for n in sources if n.startswith('src/') and not (overlay and n == 'src/eval.c')]
        blobs=io.BytesIO(subprocess.check_output(['git','cat-file','--batch'],cwd=repo,
            input=''.join(base+':'+n+'\n' for n in names).encode()))
        for name in names:
            _,kind,size=blobs.readline().decode().split();assert kind == 'blob'
            raw=blobs.read(int(size));assert blobs.read(1) == b'\n' and sha(raw) == sources[name],name
        assert not blobs.read()
    latest=read('active-outer-clean/source-before.json')
    for name,raw in data.items():
        if name.startswith('source/'):
            path=name.removeprefix('source/');assert sha(raw) == latest[path]
            if current:assert sha((repo/path).read_bytes()) == latest[path],path
    for stage in ['fixed-entries','reentrant-entries','original-regressions','san-continuation']:
        assert read(stage+'/source-before.json')['src/eval.c'] == latest['src/eval.c']
    for path in ['tests/test_eval.c','tests/test_eval_effect_metadata_ownership.c']:
        assert read('san-continuation/prior-source-before.json')[path] == read('original-regressions/source-before.json')[path]
    assert not m['whole_issue_accepted'] and not m['whole_release_accepted']
    return {'retained_capture_verified':True,'images':7,'prior_positive_controls':3,
            'prototype_use_after_free_controls':3,'fixed_entry_controls_per_profile':7,
            'ownership_records_per_profile':21,'full_evaluator_SAN_passed':False,
            'original_effects_SAN_passed':False,'whole_issue_accepted':False,'whole_release_accepted':False}



if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--capsule',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--check-current',action='store_true')
    a=p.parse_args()
    print(json.dumps(verify(a.capsule,a.repo,a.check_current),indent=2))
