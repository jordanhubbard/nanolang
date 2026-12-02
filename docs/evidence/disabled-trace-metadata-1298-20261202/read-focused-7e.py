"""I read retained bytes and Git objects; I execute no retained product."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

HEAD = '7eb2fbafa4354ac5466ba01811ec0974f711bb55'
BASE = '30996ea94e04c442c24dacbaf59fd5d668a5c790'
RUN = 46827901233
API_PINS = {'run-api.json': 'e1f7732ca34ced3ddddf96b03e28a98847f36878cc6e792d87d5d74654ec6b94', 'jobs-api.json': '818461624aa79b002c120f6f40fc702b8d80f6689232bf3845d09d7467b10753', 'artifacts-api.json': '9c5a95622f7e077c611399e0f3e7876bd01cc904b8f4090f6bc3e96be373f626'}
PREFIX = '.test_output/fresh-record-arguments/'
EXPECTED = dict(whole=1, nested=1, callable=1, string=1,
               **{'two-fresh': 2, 'forwarded': 1, 'recursive': 4,
                  'named-return': 0, 'conditional-return': 0, 'named-binding': 0,
                  'computed-consumer': 0, 'computed-constructor': 0,
                  'borrowed-formal-api': 0, 'public-c-call': 0, 'identity-return': 0,
                  'repeated-identity-return': 0, 'named-field-return': 0,
                  'wrapping-return': 1, 'array-return': 1})
OVERLAYS = {'src/eval/eval_io.c', 'Makefile.gnu',
            'tests/test_eval_fresh_record_arguments.c', 'tests/test_eval_io_features.py', 'tests/test_eval_assignment_tracing.c'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_hashes(repo, revision, names):
    names = sorted(set(names))
    assert all(n and '\n' not in n and '\0' not in n and not n.startswith('/')
               and '..' not in n.split('/') for n in names)
    request = ''.join(revision + ':' + n + '\n' for n in names).encode()
    raw = subprocess.check_output(['git', '-C', str(repo), 'cat-file', '--batch'],
                                  input=request, env=dict(os.environ, GIT_NO_REPLACE_OBJECTS='1'))
    index = 0
    result = {}
    for name in names:
        end = raw.index(b'\n', index)
        obj, kind, size = raw[index:end].split()
        assert kind == b'blob', (name, kind)
        length = int(size)
        data = raw[end + 1:end + 1 + length]
        assert len(data) == length and raw[end + 1 + length:end + 2 + length] == b'\n'
        assert hashlib.sha1(b'blob ' + str(length).encode() + b'\0' + data).hexdigest() == obj.decode()
        result[name] = sha(data)
        index = end + 2 + length
    assert index == len(raw)
    return result


def read(repo, directory):
    def load(name):
        raw = (directory / name).read_bytes()
        assert sha(raw) == API_PINS[name], ('I refuse changed API bytes.', name)
        return json.loads(raw)
    run, jobs, api = load('run-api.json'), load('jobs-api.json'), load('artifacts-api.json')
    assert run['id'] == RUN and run['head_sha'] == HEAD
    assert run['status'] == 'completed' and run['conclusion'] == 'success'
    assert run['repository']['full_name'] == 'jordanhubbard/nanolang'
    assert jobs['total_count'] == len(jobs['jobs']) == 2
    assert {j['name'] for j in jobs['jobs']} == {'Fresh record arguments (gcc)', 'Fresh record arguments (clang)'}
    for job in jobs['jobs']:
        assert job['run_id'] == RUN and job['head_sha'] == HEAD and job['conclusion'] == 'success'
        for step in ['Execute my paired original and candidate controls in both profiles',
                     'Compare my observed copy counts without changing original assertions',
                     'Verify my final source and original fixture custody']:
            assert next(s for s in job['steps'] if s['name'] == step)['conclusion'] == 'success'
    assert api['total_count'] == len(api['artifacts']) == 2
    subprocess.run(['git', '-C', str(repo), 'merge-base', '--is-ancestor', BASE, HEAD], check=True, env=dict(os.environ, GIT_NO_REPLACE_OBJECTS='1'))
    changed = subprocess.check_output(['git', '-C', str(repo), 'diff', '--name-only', BASE, HEAD], env=dict(os.environ, GIT_NO_REPLACE_OBJECTS='1')).decode().splitlines()
    workflows = {'.github/workflows/parser-ownership.yml', '.github/workflows/fresh-record-arguments.yml', '.github/workflows/source-array-bounds.yml', '.github/workflows/shadow-call-arguments.yml'}
    assert all(n in OVERLAYS | {'src/eval.c'} | workflows or n.startswith('docs/') for n in changed), changed
    assert {('clang' if '-clang-' in a['name'] else 'gcc') for a in api['artifacts']} == {'gcc', 'clang'}
    tree = subprocess.check_output(['git', '-C', str(repo), 'ls-tree', '-r', HEAD],
                                   env=dict(os.environ, GIT_NO_REPLACE_OBJECTS='1'))
    summaries = []
    for item in api['artifacts']:
        compiler = 'clang' if '-clang-' in item['name'] else 'gcc'
        assert item['name'] == 'fresh-record-arguments-' + compiler + '-' + HEAD
        assert item['workflow_run']['id'] == RUN and item['workflow_run']['head_sha'] == HEAD
        path = directory / (str(item['id']) + '.zip')
        archive = path.read_bytes()
        assert len(archive) == item['size_in_bytes'] and 'sha256:' + sha(archive) == item['digest']
        with zipfile.ZipFile(path) as z:
            assert len(z.namelist()) == len(set(z.namelist())) == 34 and z.testzip() is None
            doc = lambda n: json.loads(z.read(PREFIX + n))
            assert z.read(PREFIX + 'revision.txt').decode().strip() == HEAD
            assert z.read(PREFIX + 'source-tree.txt') == tree
            pair, before, after = doc('paired-source-difference.json'), doc('source-inputs-before.json'), doc('source-inputs-after.json')
            assert before == after and pair['release_accepted'] is False
            assert pair['original_baseline'] == doc('baseline-before.json')
            old, compiled, candidate = (pair[k] for k in ['original_baseline', 'compiled_baseline', 'candidate'])
            assert {n for n in old.keys() | candidate.keys() if old.get(n) != candidate.get(n)} == OVERLAYS | {'src/eval.c'}
            assert {n for n in compiled.keys() | candidate.keys() if compiled.get(n) != candidate.get(n)} == {'src/eval.c'}
            assert pair['remaining_changes'] == ['src/eval.c']
            commands = doc('commands.json')
            assert len(commands) == 8
            roots = {role: next(c['cwd'] for c in commands if c['role'] == role) for role in ['baseline', 'candidate']}
            guards = {}
            for role in roots:
                guards[role] = {}
                for name, value in before[role].items():
                    assert name.startswith(roots[role] + '/')
                    relative = name[len(roots[role]) + 1:]
                    guards[role][relative] = value
            assert roots['baseline'] != roots['candidate']
            assert all(c['cwd'] == roots[c['role']] for c in commands)
            assert guards['baseline'].keys() >= compiled.keys() and guards['candidate'].keys() >= candidate.keys()
            assert all('src/eval.c' in g for g in guards.values())
            candidate_git = git_hashes(repo, HEAD, candidate.keys() | guards['candidate'].keys() | OVERLAYS)
            base_names = old.keys() | guards['baseline'].keys()
            base_git = git_hashes(repo, BASE, set(base_names) - OVERLAYS)
            # The original baseline has pre-overlay Make/IO bytes, and no new fixtures.
            original_overlays = git_hashes(repo, BASE, OVERLAYS & old.keys())
            assert old == {n: original_overlays[n] if n in OVERLAYS else base_git[n] for n in old}
            assert candidate == {n: candidate_git[n] for n in candidate}
            assert compiled == {n: candidate_git[n] if n in OVERLAYS else base_git[n] for n in compiled}
            for role, values in guards.items():
                expected = candidate_git if role == 'candidate' else {**base_git, **{n: candidate_git[n] for n in OVERLAYS}}
                assert values == {n: expected[n] for n in values}
            for name in ['src/eval.c', 'src/eval/eval_io.c', 'tests/test_eval_fresh_record_arguments.c', 'tests/test_eval_io_features.py']:
                assert sha(z.read(name)) == candidate_git[name]
            records, images = {}, []
            for profile in ['normal', 'san']:
                for role in ['baseline', 'candidate']:
                    label = role + '-' + profile
                    build, entry = [c for c in commands if c['role'] == role and c['profile'] == profile]
                    assert build['phase'] == 'build' and build['timeout_seconds'] == 600 and build['exit_code'] == 0
                    assert entry['phase'] == 'entry' and entry['timeout_seconds'] == 60 and entry['exit_code'] == 0
                    assert not build['release_accepted'] and not entry['release_accepted']
                    assert 'CC=' + compiler in build['argv']
                    assert 'NANO_FRESH_ARGUMENT_EXPECT=' + ('0' if role == 'baseline' else '1') in build['argv']
                    assert entry['argv'] == [build['argv'][-1]]
                    if profile == 'san':
                        flags = next(a for a in build['argv'] if a.startswith('CFLAGS='))
                        for flag in ['-Werror', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']:
                            assert flag in flags
                    member = PREFIX + label + '/obj/test_eval_fresh_record_arguments'
                    assert entry['argv'] == [roots['candidate'] + '/' + member]
                    image = z.read(member)
                    assert image[:6] == b'\x7fELF\x02\x01' and int.from_bytes(image[18:20], 'little') == 62
                    if profile == 'san':assert b'__asan_init' in image and b'__ubsan_handle_' in image
                    images.append(dict(role=role, profile=profile, sha256=sha(image), bytes=len(image)))
                    rows = [json.loads(line) for line in z.read(PREFIX + label + '.stdout').decode().splitlines() if line.startswith('{"argument_case":')]
                    assert len(rows) == len({(r['argument_case'], r['carrier']) for r in rows}) == 38
                    indexed = {(r['argument_case'], r['carrier']): r for r in rows}
                    assert indexed.keys() == {(name, mode) for name in EXPECTED for mode in [0, 1]}
                    for (name, mode), row in indexed.items():assert row['adoptions'] == (EXPECTED[name] if role == 'candidate' and mode == 0 else 0)
                    records[(profile, role)] = indexed
            for profile in ['normal', 'san']:
                assert next(i for i in images if i['profile'] == profile and i['role'] == 'baseline')['sha256'] != next(i for i in images if i['profile'] == profile and i['role'] == 'candidate')['sha256']
            comparisons = []
            for profile in ['normal', 'san']:
                for key, original in records[(profile, 'baseline')].items():
                    result = records[(profile, 'candidate')][key]
                    if result['adoptions']:
                        assert original['metadata'] - result['metadata'] == result['adoptions']
                        assert original['journal_reclaimed'] - result['journal_reclaimed'] == 2 * result['adoptions']
                    else:assert result['metadata'] == original['metadata'] and result['journal_reclaimed'] == original['journal_reclaimed']
                    comparisons.append(dict(profile=profile, key=list(key), baseline=original, candidate=result))
            assert comparisons == doc('comparison.json')
            for label in ['initial', 'baseline-normal', 'candidate-normal', 'baseline-san', 'candidate-san']:
                admission = doc('admission-' + label + '.json')
                assert admission['disks']
                assert all(d['free'] >= 20 * 1024**3 and d['free'] / d['total'] > .10 for d in admission['disks'])
                assert admission['memory']['MemAvailable'] / admission['memory']['MemTotal'] > .10
            feature = json.loads(z.read('.test_output/eval-io-features/result.json'))
            feature_names = {'src/eval/eval_io.c', 'tests/support/file_write_faults.h', 'tests/test_eval_io_features.py', 'tests/native_process.py'}
            assert feature['inputs'] == {roots['candidate'] + '/' + n: candidate_git[n] for n in feature_names}
            assert all(r['argv'][0] == compiler and Path(r['argv'][-1]).name == 'features.c' for r in feature['commands'])
            assert all(('-include' in r['argv']) == (r['selected'] is not None) for r in feature['commands'])
            assert feature['inputs'] == feature['after'] and not feature['native_runtime_executed']
            assert [r['selected'] for r in feature['commands']] == [None, 200809, 202405]
            assert all(r['returncode'] == 0 and r['timeout_seconds'] == 60 and '-Werror' in r['argv'] and '-fsyntax-only' in r['argv'] for r in feature['commands'])
            summaries.append(dict(compiler=compiler, artifact=item['id'], archive_sha256=sha(archive), bytes=len(archive), members=34,
                                  source_guards={k: len(v) for k, v in before.items()}, rows=152, comparisons=comparisons, images=images))
    return dict(head=HEAD, run=RUN, profiles=summaries, release_accepted=False,
                limits='I record ELF image hashes/markers and verify source/Git bindings, logs/counts, commands and custody records. Image-to-output execution rests on the pinned CI/controller; generated macro wrappers are not retained. I execute no artifact, reconstruct no full host SDK, and infer no wall-clock speedup or complete release acceptance.')


if __name__ == '__main__':
    print(json.dumps(read(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()), indent=2))
