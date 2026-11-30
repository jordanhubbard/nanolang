#!/usr/bin/env python3
"""I inspect retained observations without executing a native product."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

PIN = '65ab97d0f716ce56422aef43b8bffb14ad5a4ce5ec75b77ed8a2db6adcd004c3'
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
    for stage in ['deep-baseline', 'deep-fixed']:
        assert read(stage+'/candidate-source-before.json') == read(stage+'/candidate-source-after.json')
    for stage in ['metadata-refusals', 'original-eval', 'review-followup-flush']:
        assert read(stage+'/source-before.json') == read(stage+'/source-after.json')
    assert read('deep-baseline/candidate-depth-2000/result.json')['exit'] == 0
    shallow = json.loads(text('deep-baseline/candidate-depth-2000/stdout'))
    assert shallow['reclaimed'] == 2001 and shallow['stack_soft_bytes'] == 8388608
    assert read('deep-baseline/candidate-depth-250000/result.json')['exit'] == 1
    assert 'ERROR: AddressSanitizer: stack-overflow' in text('deep-baseline/candidate-depth-250000/stderr')
    for profile in ['normal', 'san']:
        assert read('review-followup-flush/'+profile+'-refusals/result.json')['exit'] == 0
        output = text('review-followup-flush/'+profile+'-refusals/stdout')
        assert '-UNDEBUG' in output
        rows = [json.loads(x) for x in output.splitlines() if x.startswith('{"case":"metadata-refusal"')]
        assert [r['stage'] for r in rows] == list(range(11)) and all(r['exit'] == 1 for r in rows)
        assert output.count('I could not track array reclamation.') == 11
        assert output.count('I inject one metadata allocation refusal.') == 11
        assert output.count('{"allocation":') == 11
        assert 'I recover in my parent after all eleven isolated metadata refusals.' in output
        assert not text('review-followup-flush/'+profile+'-refusals/stderr')
        for mode in ['binding', 'registry']:
            for depth in [2000, 20000, 250000]:
                stem='review-followup-flush/'+profile+'-'+mode+'-'+str(depth)
                assert read(stem+'/result.json')['exit'] == 0 and not text(stem+'/stderr')
                row = json.loads(text(stem+'/stdout'))
                assert row['mode'] == mode and row['depth'] == depth and row['reclaimed'] == depth+1
                assert row['stack_soft_bytes'] == 8388608
        stem='review-followup-flush/'+profile+'-graph'
        assert read(stem+'/result.json')['exit'] == 0 and not text(stem+'/stderr')
        rows = [json.loads(x) for x in text(stem+'/stdout').splitlines()]
        assert [(r['binding'],r['shape'],r['reclaimed']) for r in rows] == [
            (binding,shape,count) for binding in [0,1] for shape,count in enumerate([1,4,2])]
    assert read('deep-fixed/original-focused/result.json')['exit'] == 0
    rows = [json.loads(x) for x in text('deep-fixed/original-focused/stdout').splitlines() if x.startswith('{"case":')]
    assert len(rows) == 21 and all(r['actual_reclaims'] == r['expected_reclaims'] for r in rows)
    assert 'I retire all 512 displayed STRING results' in text('deep-fixed/original-focused/stdout')
    for case in ['container','pending','completed','foreign-child','cross-environment','post-scope-return','post-scope-argument']:
        assert read('deep-fixed/review-'+case+'/result.json')['exit'] == 0
        assert not text('deep-fixed/review-'+case+'/stderr')
    assert read('original-eval/normal-eval/result.json')['exit'] == 0
    assert read('original-eval/san-eval/result.json')['exit'] == 2
    assert '5745 byte(s) leaked in 149 allocation(s)' in text('original-eval/san-eval/stderr')
    for filename in ['claude-depth-review.json', 'claude-depth-followup.json', 'claude-depth-flush.json']:
        review = json.loads(data['controllers/'+filename])
        assert not review['is_error'] and review['session_id'] == '238618be-bd86-4347-9264-a9610d35b437'
    # I bind baseline product sources to Git and the revised env.c to its exact
    # overlay. Host system dependencies are fingerprinted, not made hermetic.
    for stage, filename, changed in [('deep-baseline','candidate-source-before.json',False),
                                      ('review-followup-flush','source-before.json',True)]:
        sources = read(stage+'/'+filename)
        names = [n for n in sources if n.startswith('src/') and not (changed and n == 'src/env.c')]
        blobs = io.BytesIO(subprocess.check_output(['git','cat-file','--batch'], cwd=repo,
            input=''.join(m['base']+':'+n+'\n' for n in names).encode()))
        for name in names:
            _,kind,size = blobs.readline().decode().split(); assert kind == 'blob'
            raw = blobs.read(int(size)); assert blobs.read(1) == b'\n' and sha(raw) == sources[name], name
        assert not blobs.read()
    baseline = read('deep-baseline/candidate-source-before.json')
    assert sha(data['observations/deep-baseline/env-before.c']) == baseline['src/env.c']
    revised = read('review-followup-flush/source-before.json')
    for name,raw in data.items():
        if name.startswith('source/'):
            path = name.removeprefix('source/')
            assert sha(raw) == revised[path]
            if current: assert sha((repo/path).read_bytes()) == revised[path], path
    for stage in ['deep-fixed','metadata-refusals','original-eval']:
        filename = 'candidate-source-before.json' if stage == 'deep-fixed' else 'source-before.json'
        assert read(stage+'/'+filename)['src/env.c'] == revised['src/env.c']
    assert not m['whole_issue_accepted'] and not m['whole_release_accepted']
    return {'retained_capture_verified':True,'images':6,'depth_controls_per_profile':6,
            'graph_controls_per_profile':6,'metadata_refusals_per_profile':11,
            'full_evaluator_SAN_passed':False,'whole_issue_accepted':False,'whole_release_accepted':False}


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--capsule',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--check-current',action='store_true')
    a=p.parse_args()
    print(json.dumps(verify(a.capsule,a.repo,a.check_current),indent=2))
