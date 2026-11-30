#!/usr/bin/env python3
"""I inspect retained observations without executing a native product."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path
import subprocess
import tarfile

PIN = '0302ca8c4ea7ebe80cb90e33a0e5fb3babdc93fad7ed2224bed96ccbff85be87'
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
    assert found == set(m['files']) and len(m['images']) == 6
    read = lambda name: json.loads(data['observations/'+name])
    text = lambda name: data['observations/'+name].decode()
    partial = ['scalar','string','record','nested-record','first-element']
    expected={'scalar':1,'string':1,'record':1,'nested-record':1,'first-element':0,
              'map-normal':5,'map-escape':4,'filter-normal':5,'filter-escape':3,'reduce-normal':4,'reduce-escape':3}
    def warnings_only(stderr):
        return all(re.fullmatch(r"Warning at line 1, column [0-9]+: Unused variable '(xs|ignored)'",line)
                   for line in stderr.splitlines() if line)
    for side in ['prior','candidate']:
        assert read('baseline/'+side+'-source-before.json') == read('baseline/'+side+'-source-after.json')
        for case in partial:
            stem='baseline/'+side+'-'+case
            failed=side == 'candidate' and case == 'nested-record'
            assert read(stem+'/result.json')['exit'] == (1 if failed else 0)
            if failed:
                assert 'ERROR: LeakSanitizer: detected memory leaks' in text(stem+'/stderr')
                assert '82 byte(s) leaked in 3 allocation(s)' in text(stem+'/stderr')
                # LeakSanitizer exits before flushing this failed process's stdout.
                assert not text(stem+'/stdout')
                continue
            else:assert warnings_only(text(stem+'/stderr'))
            row=json.loads(text(stem+'/stdout'))
            count=0 if side == 'prior' else expected[case]
            assert row == {'case':'partial-'+case,'expected_reclaims':count,'actual_reclaims':count}
    for stage in ['fixed-partial','original-regressions']:
        assert read(stage+'/source-before.json') == read(stage+'/source-after.json')
    older=['container','pending','completed','foreign-child','cross-environment','post-scope-return','post-scope-argument']
    entries=['repl-return','repl-argument','program-argument','reentrant-repl-same','reentrant-repl-cross','reentrant-program-same','reentrant-program-cross']
    for profile in ['normal','san']:
        assert read('fixed-partial/'+profile+'-refusals/result.json')['exit'] == 0
        assert '-UNDEBUG' in text('fixed-partial/'+profile+'-refusals/stdout')
        for case,count in expected.items():
            stem='fixed-partial/'+profile+'-'+case
            assert read(stem+'/result.json')['exit'] == 0 and warnings_only(text(stem+'/stderr'))
            row=json.loads(text(stem+'/stdout'))
            assert row == {'case':('partial-' if case in partial else 'callback-')+case,
                           'expected_reclaims':count,'actual_reclaims':count}
        stem='original-regressions/'+profile+'-focused'
        assert read(stem+'/result.json')['exit'] == 0
        rows=[json.loads(x) for x in text(stem+'/stdout').splitlines() if x.startswith('{"case":')]
        assert len(rows) == 21 and all(r['actual_reclaims'] == r['expected_reclaims'] for r in rows)
        assert 'I retire all 512 displayed STRING results' in text(stem+'/stdout')
        for kind,cases in [('review',older),('entry',entries)]:
            for case in cases:
                stem='original-regressions/'+profile+'-'+kind+'-'+case
                assert read(stem+'/result.json')['exit'] == 0 and not text(stem+'/stderr')
    assert read('original-regressions/normal-effects/result.json')['exit'] == 0
    assert read('original-regressions/normal-evaluator/result.json')['exit'] == 0
    assert read('original-regressions/san-effects/result.json')['exit'] == 2
    assert '3023 byte(s) leaked in 85 allocation(s)' in text('original-regressions/san-effects/stderr')
    assert read('original-regressions/san-evaluator/result.json')['exit'] == 2
    assert '5745 byte(s) leaked in 149 allocation(s)' in text('original-regressions/san-evaluator/stderr')
    for name in ['claude-review.json','claude-followup.json']:
        r=json.loads(data['controllers/'+name]);assert not r['is_error'] and r['session_id'] == '3bd0b106-e81e-49b8-8e52-4f630e67cb33'
    for stage,filename,base,overlay in [
        ('baseline','prior-source-before.json',m['prior'],False),
        ('baseline','candidate-source-before.json',m['base'],False),
        ('fixed-partial','source-before.json',m['base'],True)]:
        sources=read(stage+'/'+filename)
        names=[n for n in sources if n.startswith('src/') and not (overlay and n == 'src/eval.c')]
        blobs=io.BytesIO(subprocess.check_output(['git','cat-file','--batch'],cwd=repo,
            input=''.join(base+':'+n+'\n' for n in names).encode()))
        for name in names:
            _,kind,size=blobs.readline().decode().split();assert kind == 'blob'
            raw=blobs.read(int(size));assert blobs.read(1) == b'\n' and sha(raw) == sources[name],name
        assert not blobs.read()
    latest=read('fixed-partial/source-before.json')
    for name,raw in data.items():
        if name.startswith('source/'):
            path=name.removeprefix('source/');assert sha(raw) == latest[path]
            if current:assert sha((repo/path).read_bytes()) == latest[path],path
    fixture='tests/test_eval_shadow_array_partial.c'
    for side in ['prior','candidate']:
        assert read('baseline/'+side+'-source-before.json')[fixture] == latest[fixture]
    assert read('original-regressions/source-before.json')['src/eval.c'] == latest['src/eval.c']
    assert sha(data['controllers/eval-before.c']) == read('baseline/candidate-source-before.json')['src/eval.c']
    assert not m['whole_issue_accepted'] and not m['whole_release_accepted']
    return {'retained_capture_verified':True,'images':6,'prior_partial_successes':5,
            'prototype_nested_record_leak_bytes':82,'fixed_controls_per_profile':11,
            'ownership_records_per_profile':21,'full_evaluator_SAN_passed':False,
            'original_effects_SAN_passed':False,'whole_issue_accepted':False,'whole_release_accepted':False}



if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--capsule',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--check-current',action='store_true')
    a=p.parse_args()
    print(json.dumps(verify(a.capsule,a.repo,a.check_current),indent=2))
