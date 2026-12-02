#!/usr/bin/env python3
"""I read retained CPU data and images; I execute no NanoLang artifact."""
import argparse
import ast
import collections
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import textwrap
import zipfile

PRODUCT = '53f627d33f4493b1c90f3d904b2418f9fd2a8257'
OBSERVER = '466fcd3478f285bd4653541de5c06c614010fd5e'
Q = '.test_output/shadow-completion-diagnostic/'
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def check_clock_attributes(attrs):
    lines = attrs.splitlines()
    assert len(lines) == 2 and lines[0].startswith('cpu-clock:u:') and lines[1].startswith('dummy:u:')
    clock = lines[0]
    for field in ['sample_freq }', 'inherit', 'exclude_kernel', 'freq', 'use_clockid', 'clockid']:
        value = 199 if field == 'sample_freq }' else 1
        assert re.search(r'(?<![\w])' + re.escape(field) + r': ' + str(value) + r'(?:,|$)', clock), (field, clock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    args = parser.parse_args()
    public = Path(__file__).parent / 'external-perf-profile'
    run = json.loads((public / 'run.json').read_text())
    item = json.loads((public / 'artifact.json').read_text())
    assert run['id'] == 46816469011 and run['head_sha'] == OBSERVER and run['status'] == 'completed' and run['conclusion'] == 'failure'
    assert run['repository']['full_name'] == 'jordanhubbard/nanolang'
    assert item['id'] == 15572259121 and item['workflow_run']['id'] == run['id']
    assert item['workflow_run']['head_sha'] == OBSERVER
    assert item['name'] == 'external-shadow-perf-' + OBSERVER
    assert item['size_in_bytes'] == 50365531 and item['digest'] == 'sha256:3678ab841c731fb52a41521cef8d42240e393dc22979e637843aaf1f4b2b5d6c'
    jobs = json.loads((public / 'jobs.json').read_text())
    assert jobs['total_count'] == len(jobs['jobs']) == 1
    job = jobs['jobs'][0]
    assert job['id'] == 143239221502 and job['run_id'] == run['id'] and job['head_sha'] == OBSERVER
    assert job['status'] == 'completed' and job['conclusion'] == 'failure'
    assert [step['name'] for step in job['steps'] if step['conclusion'] == 'failure'] == ['Observe one original emitter setup at the approved diagnostic limit']
    assert 'not owned by current user or root' in (public / 'postprocessing-failure.txt').read_text()
    subprocess.run(['git', '-C', str(args.repo), 'merge-base', '--is-ancestor', '209086012068f031748bccbff105cb61d863b61e', OBSERVER], check=True)
    raw = args.archive.read_bytes()
    assert len(raw) == 50365531
    assert sha(raw) == '3678ab841c731fb52a41521cef8d42240e393dc22979e637843aaf1f4b2b5d6c'
    git = lambda rev, name: subprocess.check_output(['git', '-C', str(args.repo), 'cat-file', 'blob', rev + ':' + name])
    library = ast.parse(git('209086012068f031748bccbff105cb61d863b61e', 'docs/evidence/fresh-call-arguments-1298-20261202/read-focused.py'))
    scope = dict(hashlib=hashlib, subprocess=subprocess, os=os)
    definitions = [n for n in library.body if isinstance(n, ast.FunctionDef) and n.name in ['sha', 'git_hashes']]
    assert len(definitions) == 2
    exec(compile(ast.Module(body=definitions, type_ignores=[]), '<pinned Git helpers>', 'exec'), scope)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist())) == 59
        assert archive.testzip() is None
        doc = lambda name: json.loads(archive.read(Q + name))
        invocation, result = doc('invocation.json'), doc('result.json')
        assert invocation['product_revision'] == PRODUCT and invocation['observer_revision'] == OBSERVER
        assert invocation['run_count'] == 1 and not invocation['qualification']
        assert invocation['shadow_seconds'] == 60 and invocation['command_seconds'] == 300
        assert invocation['original_release_shadow_seconds'] == 10
        root = invocation['cwd']
        assert invocation['command'][:3] == [root + '/bin/nanoc_c', root + '/tests/selfhost_shadow_emitter.nano', '-o']
        assert str(Path(invocation['command'][3]).parent) == invocation['environment']['TMPDIR']
        assert result['exit_code'] == 0 and result['primary_error'] is result['collector_error'] is None
        assert not result['command_timeout'] and not result['target_group_live_after_exit']
        assert result['command_elapsed_seconds'] < 300 and not result['original_release_gate_passed']
        before = doc('identities-before.json')
        assert before == doc('identities-after.json') and len(before) == 6266
        rooted = {n[len(root) + 1:]: value for n, value in before.items() if n.startswith(root + '/')}
        images = {n for n in archive.namelist() if n.startswith(('bin/', 'lib/'))}
        assert len(images) == 11
        for name in images:
            assert sha(archive.read(name)) == rooted[name]
        seed = archive.read('bin/nanoc_c')
        assert sha(seed) == '6e47a8f646c27954a3109c54d03c683643b4545d7221ba0c399734734b051a25'
        sources = {n: value for n, value in rooted.items() if n not in images | {Q + 'run.py'}}
        assert len(sources) == 6247
        assert scope['git_hashes'](args.repo, PRODUCT, sources.keys()) == sources
        workflow = git(OBSERVER, '.github/workflows/external-shadow-perf.yml').decode()
        script = textwrap.dedent(workflow.split("cat > .test_output/shadow-completion-diagnostic/run.py <<'PY'\n", 1)[1].split('\n          PY\n', 1)[0]) + '\n'
        assert sha(script.encode()) == sha(archive.read(Q + 'run.py')) == rooted[Q + 'run.py']
        required = {'cpu.perf.data.gz', 'symbolized-child-samples.txt.gz', 'source-child-samples.txt.gz', 'result.json', 'phase-readback.json', 'command.stderr', 'perf-enable-ack.json', 'attach-handshake.json'}
        assert required <= {path.name for path in public.iterdir()}
        for path in public.iterdir():
            if path.name in ['run.json', 'artifact.json', 'jobs.json', 'postprocessing-failure.txt', 'local-sample-summary.json', 'full-readback.json'] or path.name.startswith(('symbolized-', 'source-')):
                continue
            original = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
            name = path.name.removesuffix('.gz')
            assert original == archive.read(Q + name), name
        assert doc('perf-enable-ack.json')['received_hex'] == '61636b0a00'
        assert doc('perf-enable-ack.json')['matched']
        handshake = doc('attach-handshake.json')
        assert handshake['argv_verified'] and handshake['target_stopped_before_exec'] and handshake['enable_ack']
        assert handshake['collector_identity_rechecked']
        assert doc('perf-collector-status.json')['terminal']
        assert doc('perf-collector-status.json')['exit_code'] == -2
        decoder = json.JSONDecoder()
        stderr = archive.read(Q + 'command.stderr').decode()
        events, offset = [], 0
        while True:
            offset = stderr.find('{"event":"cseed-shadow-phase"', offset)
            if offset < 0:
                break
            event, length = decoder.raw_decode(stderr[offset:])
            events.append(event)
            offset += length
        labels = ['dispatch-start', 'report-start', 'report-returned', 'dispatch-returned', 'completion-written', 'flush-start', 'flush-end', 'supervisor-status']
        assert [e['phase'] for e in events] == labels
        supervisor = events[-1]
        child = supervisor['child_pid']
        assert supervisor['pid'] == result['parent_pid'] == handshake['target_pid']
        assert supervisor['completed'] and supervisor['reaped'] and supervisor['deadline_seconds'] == 60
        assert not supervisor['parent_timeout'] and not supervisor['clock_failure']
        assert supervisor['exit_code'] == supervisor['signal'] == 0
        assert all(e['clock_ok'] for e in events) and all(e['pid'] == child for e in events[:-1])
        assert events[0]['value'] == 60 and events[1]['value'] == 1139
        assert all(events[n]['value'] == 1 for n in [2, 3, 4])
        ns = lambda e: e['monotonic_seconds'] * 10**9 + e['monotonic_nanoseconds']
        assert [ns(e) for e in events] == sorted(ns(e) for e in events)
        assert handshake['resume_monotonic_ns'] <= ns(events[0])
        assert sha(archive.read(Q + 'emitter')) == result['output_sha256']
        with tempfile.TemporaryDirectory(dir=args.scratch, prefix='read-perf-') as scratch:
            directory = Path(scratch)
            executable = directory / 'symfs' / root.lstrip('/') / 'bin/nanoc_c'
            executable.parent.mkdir(parents=True)
            executable.write_bytes(seed)
            data = directory / 'cpu.perf.data'
            data.write_bytes(archive.read(Q + 'cpu.perf.data'))
            perf = shutil.which('perf')
            assert perf
            attrs = subprocess.check_output([perf, 'evlist', '-v', '-i', str(data)], text=True)
            check_clock_attributes(attrs)
            build_ids = subprocess.check_output([perf, 'buildid-list', '-i', str(data)], text=True)
            ids = dict(line.split(' ', 1)[::-1] for line in build_ids.splitlines())
            seed_notes = subprocess.check_output(['readelf', '-n', str(executable)], text=True)
            seed_id = re.search(r'Build ID: ([0-9a-f]+)', seed_notes)[1]
            assert ids[root + '/bin/nanoc_c'] == seed_id == '3ccdc1e2c070f296232a2a108bb1e4c4d2520bc9'
            assert ids['/usr/lib/x86_64-linux-gnu/libc.so.6'] == '86304dcc94791043688c314c38955023b3ccc64a'
            dump = subprocess.run([perf, 'script', '-D', '-i', str(data)], capture_output=True, text=True, encoding='utf-8', timeout=60)
            assert dump.returncode == 0 and not dump.stderr
            records = collections.Counter(re.findall(r'\]: event: (\d+)\n', dump.stdout))
            assert not any(records[k] for k in ['2', '5', '6', '13']), records
            assert records['9'] == 7234
            all_samples = subprocess.run([perf, 'script', '--ns', '--show-lost-events', '-F', 'pid,time,event,ip,sym,dso', '-i', str(data)], capture_output=True, text=True, encoding='utf-8', timeout=60)
            assert all_samples.returncode == 0 and not all_samples.stderr
            sample_lines = [line for line in all_samples.stdout.splitlines() if line.strip() and not line.startswith('#')]
            assert len(sample_lines) == records['9']
            for line in sample_lines:
                assert re.fullmatch(r'\s*\d+\s+\d+\.\d+: cpu-clock:u:.*', line), line
            assert (public / 'cpu.perf.data.gz').is_file()
            command = [perf, 'script', '--symfs', str(directory / 'symfs'), '--ns', '--show-lost-events', '--pid', str(child), '-F', 'pid,time,ip,sym,dso', '-i', str(data)]
            read = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', timeout=60)
            assert read.returncode == 0 and not read.stderr, read.stderr
            assert read.stdout.encode() == gzip.decompress((public / 'symbolized-child-samples.txt.gz').read_bytes())
            source_read = subprocess.run([perf, 'script', '--symfs', str(directory / 'symfs'), '--ns', '--show-lost-events', '--pid', str(child), '-F', 'pid,time,ip,sym,symoff,dso,srcline', '-i', str(data)], capture_output=True, text=True, encoding='utf-8', timeout=60)
            assert source_read.returncode == 0 and not source_read.stderr
            assert source_read.stdout.encode() == gzip.decompress((public / 'source-child-samples.txt.gz').read_bytes())
            buckets = {name: collections.Counter() for name in ['shadow', 'cleanup', 'outside']}
            for line in read.stdout.splitlines():
                if not line.strip() or line.startswith('#'):
                    continue
                assert 'LOST' not in line, line
                match = re.fullmatch(r'\s*(\d+)\s+(\d+)\.(\d+):\s+([0-9a-fA-Fx]+)\s+(.+?)\s+\((.*)\)\s*', line)
                assert match, line
                pid, sec, fraction, ip, symbol, dso = match.groups()
                assert int(pid) == child
                if dso == '/usr/lib/x86_64-linux-gnu/libc.so.6':
                    assert symbol == '[unknown]'
                else:
                    assert dso == root + '/bin/nanoc_c' and symbol != '[unknown]'
                stamp = int(sec) * 10**9 + int(fraction.ljust(9, '0'))
                region = 'shadow' if ns(events[0]) <= stamp < ns(events[1]) else 'cleanup' if ns(events[2]) <= stamp < ns(events[3]) else 'outside'
                buckets[region][(symbol.split('+0x')[0], dso)] += 1
            counts = {name: sum(counter.values()) for name, counter in buckets.items()}
            assert counts == dict(shadow=1485, cleanup=164, outside=0)
            retained = json.loads((public / 'local-sample-summary.json').read_text())
            assert retained['counts'] == counts and retained['child_pid'] == child and not retained['lost_records']
            for region, counter in buckets.items():
                assert retained['top'][region] == [dict(symbol=symbol, dso=dso, samples=count, fraction=count / counts[region]) for (symbol, dso), count in counter.most_common(35)]
            print(json.dumps(dict(archive_bytes=len(raw), members=len(archive.namelist()), source_guards=len(sources), total_guards=len(before), retained_images=len(images), child_pid=child, sample_counts=counts, recorded_libc_build_id=ids['/usr/lib/x86_64-linux-gnu/libc.so.6'], recorded_seed_build_id=seed_id, unfiltered_sample_count=records['9'], lost_or_throttle_records=0, local_reader_version=subprocess.check_output([perf, '--version'], text=True).strip(), local_reader_sha256=sha(Path(perf).resolve().read_bytes()), host_tool_bytes_independently_closed=False, libc_symbols_resolved=False, qualification=False), indent=2))


if __name__ == '__main__':
    main()
