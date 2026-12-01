#!/usr/bin/env python3
"""I replay retained lifetime observations without executing a native product."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

PIN = 'c6ba6ba797374670541caef8af6d34a882d8caff1765bbd7c9b49a0290627961'
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def verify(capsule, repo):
    raw = (capsule/'manifest.json').read_bytes()
    assert sha(raw) == PIN, 'I refuse a changed manifest.'
    m = json.loads(raw)
    parts = []
    for p in m['archive']['parts']:
        raw = (capsule/p['path']).read_bytes()
        assert len(raw) == p['bytes'] and sha(raw) == p['sha256'], 'I refuse a changed archive part.'
        parts.append(raw)
    packed = b''.join(parts)
    assert len(packed) == m['archive']['bytes'] and sha(packed) == m['archive']['sha256']
    parts.clear()
    data, names = {}, set()
    with tarfile.open(fileobj=io.BytesIO(packed), mode='r|gz') as tar:
        for member in tar:
            assert member.isfile() and member.name in m['files'] and member.name not in names
            names.add(member.name)
            expected = m['files'][member.name]
            assert member.size == expected['bytes']
            source = tar.extractfile(member)
            if member.name.startswith('images/'):
                h, count, head, tail = hashlib.sha256(), 0, b'', b''
                asan = ubsan = False
                while chunk := source.read(1024*1024):
                    h.update(chunk); count += len(chunk)
                    if not head: head = chunk[:64]
                    joined = tail+chunk
                    asan |= b'__asan_init' in joined
                    ubsan |= b'__ubsan_handle_' in joined
                    tail = joined[-64:]
                assert count == expected['bytes'] and h.hexdigest() == expected['sha256']
                role = member.name.removeprefix('images/')
                assert head[:6] == b'\x7fELF\x02\x01' and int.from_bytes(head[18:20], 'little') == 183
                assert asan == m['images'][role]['sanitized']
                assert ubsan == asan
                assert m['images'][role]['sha256'] == expected['sha256']
            else:
                raw = source.read()
                assert sha(raw) == expected['sha256']
                data[member.name] = raw
    assert names == set(m['files']) and len(m['images']) == 7
    qraw = (capsule/m['qualification']['path']).read_bytes()
    assert len(qraw) == m['qualification']['bytes'] and sha(qraw) == m['qualification']['sha256']
    qualification = json.loads(qraw)
    read = lambda name: json.loads(data['observations/'+name])
    text = lambda name: data['observations/'+name].decode()
    for stage in ['admitted-intrinsic-fixture','inverse-foreign-child','cross-environment-owner',
                  'post-scope-transfer-admitted']:
        for side in ['prior','candidate']:
            assert read(stage+'/'+side+'-source-before.json') == read(stage+'/'+side+'-source-after.json')
    for case in ['container','pending','completed']:
        assert read('admitted-intrinsic-fixture/prior-'+case+'/result.json')['exit'] == 0
        assert not text('admitted-intrinsic-fixture/prior-'+case+'/stderr')
        assert read('admitted-intrinsic-fixture/candidate-'+case+'/result.json')['exit'] == 1
        assert 'ERROR: AddressSanitizer: heap-use-after-free' in text('admitted-intrinsic-fixture/candidate-'+case+'/stderr')
    assert read('inverse-foreign-child/prior-foreign-child/result.json')['exit'] == 1
    assert 'I preserve foreign array children' in text('inverse-foreign-child/prior-foreign-child/stdout')
    assert '64 byte(s) leaked in 2 allocation(s)' in text('inverse-foreign-child/prior-foreign-child/stderr')
    assert 'heap-use-after-free' in text('inverse-foreign-child/candidate-foreign-child/stderr')
    for stage, cases in [('cross-environment-owner',['cross-environment']),
                         ('post-scope-transfer-admitted',['post-scope-return','post-scope-argument'])]:
        for case in cases:
            assert read(stage+'/prior-'+case+'/result.json')['exit'] == 0
            assert not text(stage+'/prior-'+case+'/stderr')
            assert read(stage+'/candidate-'+case+'/result.json')['exit'] == 1
            assert 'ERROR: AddressSanitizer: heap-use-after-free' in text(stage+'/candidate-'+case+'/stderr')
    cases = ['container','pending','completed','foreign-child','cross-environment',
             'post-scope-return','post-scope-argument']
    for stage, commands in [('fixed-public-context',9),('public-context-normal',10)]:
        state = read(stage+'/state.json')
        assert len(state['commands']) == commands and all(c['exit'] == 0 for c in state['commands'])
        for c in state['commands']:
            assert c['ASAN_OPTIONS'] == 'detect_leaks=1' and 0 < c['seconds'] < c['deadline_seconds']
            assert c['deadline_seconds'] in [60,600]
        for case in cases:
            assert read(stage+'/candidate-'+case+'/result.json')['exit'] == 0
            assert not text(stage+'/candidate-'+case+'/stderr')
        rows = [json.loads(x) for x in text(stage+'/original-focused/stdout').splitlines()
                if x.startswith('{"case":')]
        assert len(rows) == 21 and all(r['actual_reclaims']==r['expected_reclaims'] for r in rows)
        assert 'I retire all 512 displayed STRING results' in text(stage+'/original-focused/stdout')
        assert '-UNDEBUG' in text(stage+'/candidate-build/stdout')
        before = read(stage+'/candidate-source-before.json')
        assert before == read(stage+'/candidate-source-after.json')
        for path, record in qualification['current_source_blobs'].items():
            assert before[path] == record['sha256']
            assert sha(data['fixed-source/'+path]) == record['sha256']
    assert read('public-context-normal/candidate-source-before.json') == read('fixed-public-context/candidate-source-before.json')
    assert read('public-context-normal/providers.json')['cc_sha256'] == read('fixed-public-context/providers.json')['cc_sha256']
    for stage, sanitized in [('fixed-public-context', True), ('public-context-normal', False)]:
        lines = [line for line in text(stage+'/candidate-build/stdout').splitlines()
                 if line.startswith('/usr/bin/cc ')]
        assert len(lines) > 50
        for line in lines:
            assert ('-fsanitize=address,undefined' in line) == sanitized
            if sanitized:
                assert '-fno-sanitize-recover=all' in line and '-fno-omit-frame-pointer' in line
        assert len([line for line in lines if '-o ' in line and 'tests/test_eval_shadow_array_review.c' in line]) == 1
    assert read('public-context-normal/original-evaluator/result.json')['exit'] == 0
    assert read('public-context-original-eval/candidate-build/result.json')['exit'] == 2
    assert '5745 byte(s) leaked in 149 allocation(s)' in text('public-context-original-eval/candidate-build/stderr')
    assert not read('post-scope-transfer/state.json')['commands'], 'My expired local admission executed nothing.'
    for side in ['prior','candidate']:
        assert 'I cannot find a function named `spawn`' in text(side+'-pending/stderr')
        assert 'selected_shadows' in text('corrected-intrinsic-fixture/'+side+'-pending/stderr')
    # I bind actual compiler/runtime source bytes to the immutable prior and
    # prototype, then to the final overlay. I claim no hermetic system closure.
    for stage, side, base, overlay in [
        ('admitted-intrinsic-fixture','prior',m['prior_product'],None),
        ('admitted-intrinsic-fixture','candidate',m['parent_product'],None),
        ('fixed-public-context','candidate',m['parent_product'],'fixed-source/')]:
        before = read(stage+'/'+side+'-source-before.json')
        checked = {n:h for n,h in before.items() if n.startswith('src/') or n=='tests/support/ephemeral_array_cases.inc'}
        git_paths = []
        for n,h in checked.items():
            if overlay and overlay+n in data:
                assert sha(data[overlay+n]) == h
            else: git_paths.append(n)
        stream = io.BytesIO(subprocess.check_output(['git','cat-file','--batch'],
                cwd=repo,input=''.join(base+':'+n+'\n' for n in git_paths).encode()))
        for n in git_paths:
            _,kind,size = stream.readline().decode().split()
            assert kind == 'blob'
            blob = stream.read(int(size)); assert stream.read(1) == b'\n'
            assert sha(blob) == checked[n], n
        assert not stream.read()
    for n,r in qualification['current_source_blobs'].items():
        blob = subprocess.check_output(['git','cat-file','blob',r['git_blob']],cwd=repo)
        assert sha(blob)==r['sha256'], n
    assert not m['whole_release_accepted'] and not m['whole_issue_accepted']
    return {'verified_retained_capture':True,'prior_positive_controls':6,
            'prototype_use_after_free_controls':7,'fixed_controls_per_profile':7,
            'profiles':['ordinary Linux ARM64','leak-enabled ASan/UBSan Linux ARM64'],
            'core_ownership_records_per_profile':21,'whole_evaluator_SAN_passed':False,
            'whole_issue_accepted':False,'whole_release_accepted':False}


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--capsule',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    print(json.dumps(verify(args.capsule,args.repo),indent=2))
