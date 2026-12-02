"""I verify normal Apple controls and diagnostic nominal allocation arithmetic."""
import argparse
import ast
import hashlib
import json
import os
import struct
import subprocess
import zipfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
for name in ['metadata', 'archive', 'job', 'repo', 'out']:
    p.add_argument('--' + name, type=Path, required=True)
p.add_argument('--artifact-id', type=int, required=True)
a = p.parse_args()
PRODUCT = 'd75a8de3f121486a563e41e9b5bf1afee30667b5'
OBSERVER = '8d00927dc07e497e7c9f26a27f08a9d26d83bdd5'
RUN, JOB = 46985258099, 143837556124
sha = lambda data: hashlib.sha256(data).hexdigest()
git = lambda *args: subprocess.check_output(['git', *args], cwd=a.repo, env=os.environ | {'GIT_NO_REPLACE_OBJECTS': '1'})
metadata = json.loads(a.metadata.read_text())
assert a.artifact_id == 15665147815
assert metadata['id'] == a.artifact_id and metadata['workflow_run']['id'] == RUN
assert metadata['workflow_run']['head_sha'] == OBSERVER and not metadata['expired']
assert metadata['name'] == 'private-record-storage-census-' + OBSERVER
raw = a.archive.read_bytes()
assert len(raw) == metadata['size_in_bytes'] and 'sha256:' + sha(raw) == metadata['digest']
assert len(raw) == 19000086 and sha(raw) == '3d9f74f3cf1a89117190bbd6f3528a2c2386366413bcab0dd6115dfb99c1f7ca'
job = json.loads(a.job.read_text())
assert job['id'] == JOB and job['run_id'] == RUN and job['head_sha'] == OBSERVER
assert job['conclusion'] == 'success' and all(s['conclusion'] == 'success' for s in job['steps'])
prefix = '.test_output/record-storage-census/'
with zipfile.ZipFile(a.archive) as z:
    names = z.namelist()
    assert len(names) == len(set(names)) == 89 and z.testzip() is None
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
    load = lambda name: json.loads(z.read(prefix + name))
    for name in ['ci_record_storage_census.py', 'ci_run_record_storage_census.py']:
        assert z.read(prefix + name) == git('show', OBSERVER + ':scripts/' + name)
    tree = ast.parse(z.read(prefix + 'ci_record_storage_census.py'))
    control = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'CONTROL' for t in n.targets))
    assert z.read(prefix + 'overlay/control.c') == control.encode()
    original = load('source-original.json')
    tracked = {n.decode() for n in git('ls-tree', '-rz', '--name-only', PRODUCT).split(b'\0')
               if n and not n.startswith(b'docs/evidence/')}
    assert set(original) == tracked and len(original) == 5430
    request = ''.join(PRODUCT + ':' + n + '\n' for n in original).encode()
    blobs = subprocess.check_output(['git', 'cat-file', '--batch'], input=request, cwd=a.repo,
                                    env=os.environ | {'GIT_NO_REPLACE_OBJECTS': '1'})
    offset = 0
    for name, h in original.items():
        end = blobs.index(b'\n', offset)
        header = blobs[offset:end].split()
        assert len(header) == 3, name
        size = int(header[2]); body = blobs[end + 1:end + 1 + size]
        assert sha(body) == h, name
        assert hashlib.sha1(b'blob ' + str(size).encode() + b'\0' + body).hexdigest().encode() == header[0]
        offset = end + size + 2
    assert offset == len(blobs)
    assert load('source-normal-after.json') == original
    before = load('source-overlay-before.json')
    assert before == load('source-overlay-after.json') and set(before) == set(original)
    changed = {n for n in original if before[n] != original[n]}
    assert changed == {'src/eval/record_storage.inc', 'src/runtime/shadow_observation.h'}
    overlay = load('overlay/overlay.json')
    assert overlay['product_revision'] == PRODUCT and overlay['qualification'] is False
    assert set(overlay['changes']) == changed
    for name in changed:
        assert original[name] == overlay['changes'][name]['source_sha256']
        assert before[name] == overlay['changes'][name]['overlay_sha256'] == sha(z.read(prefix + 'overlay/' + name))
    assert load('tools-before.json') == load('tools-normal-after.json') == load('tools-after.json')
    macros = z.read(prefix + 'preselected-posix-macros.stdout').decode().splitlines()
    assert all(line in macros for line in ['#define _POSIX_C_SOURCE 200112L', '#define _DARWIN_C_SOURCE 1', '#define MAP_ANONYMOUS MAP_ANON'])
    expected_commands = {'preselected-posix-macros': 60, 'compiler-version': 30,
        'normal-original-tools': 600, 'normal-original-storage-controls': 600,
        'generate-overlay': 30, 'build-control-normal': 60, 'run-control-normal': 60,
        'instrumented-tools': 600, 'original-storage-controls': 600}
    for name, seconds in expected_commands.items():
        row = load(name + '.json')
        assert row['exit_code'] == 0 and not row['timeout'] and row['limit_seconds'] == seconds
        assert row['qualification'] is False
    for name in ['normal-original-storage-controls', 'original-storage-controls']:
        row = load(name + '.json')
        assert row['command'][-2:] == ['test-env-record-storage', 'test-record-name-copy']
        text = z.read(prefix + name + '.stdout').decode()
        assert text.count('I complete my binding storage controls.') == 1
        assert text.count('I complete my record-name copy controls.') == 1
        rows = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
        for item in [{'alignment_cases': 33024}, {'protected_page_cases': 129},
                     {'independent_public_names': 129}, {'short_name_copy': 1}]:
            assert rows.count(item) == 1
        assert sorted(r['allocation_refusal'] for r in rows if 'allocation_refusal' in r) == [0, 1, 2, 3]
        assert all(r['aborted'] and r['injection_observed'] for r in rows if 'allocation_refusal' in r)
    normal_images = load('normal-images.json')
    assert len(normal_images) == 8
    image_count = 0
    def apple(data):
        assert data[:4] == bytes.fromhex('cffaedfe') and struct.unpack_from('<I', data, 4)[0] == 0x0100000c
    for name, h in normal_images.items():
        data = z.read(prefix + 'normal-inputs/' + Path(name).name)
        assert sha(data) == h; apple(data); image_count += 1
    images = load('images-before.json')
    assert images == load('images-after.json') and len(images) == 6
    root = load('invocation.json')['cwd']
    for name, h in images.items():
        relative = str(Path(name).relative_to(root))
        data = z.read(relative)
        assert sha(data) == h; apple(data); image_count += 1
    calibration = [json.loads(line) for line in z.read(prefix + 'run-control-normal.stderr').splitlines() if line.strip()]
    assert len(calibration) == 2 and calibration[0]['arena_bytes'] == 2056
    assert all(calibration[1][k] == v for k, v in dict(stride=128, pages_created=2, pages_freed=2,
        acquisitions=4, releases=4, fresh=3, reused=1, retired_capacity=1024, retired_used=3,
        page_bytes=0, live_requested=0, live_slots=0, peak_page_bytes=65608, peak_requested=128,
        requested_total=256, detached=1, detached_freed=1).items())
    control_image = z.read(prefix + 'control-normal')
    assert load('control-images.json') == {'control-normal': sha(control_image)}
    apple(control_image); image_count += 1
    invocation = load('invocation.json')
    assert invocation['product_revision'] == PRODUCT and invocation['observer_revision'] == OBSERVER
    assert invocation['shadow_seconds'] == 60 and invocation['command_seconds'] == 300
    assert invocation['original_release_shadow_seconds'] == 10 and invocation['run_count'] == 1
    assert invocation['qualification'] is False and invocation['environment']['NANO_SHADOW_TRACE'] is None
    assert invocation['environment']['NANO_SHADOW_TIMEOUT_SECONDS'] == '60'
    assert invocation['environment']['NANO_SHADOW_PHASE_TRACE'] == '1'
    result = load('result.json'); command = load('census-command.json')
    assert all(result[k] == v for k, v in command.items())
    assert result['command'] == invocation['command'] and result['limit_seconds'] == 300
    assert not result['timeout'] and result['qualification'] is False and not result['original_release_gate_passed']
    assert result['exit_code'] == 0
    apple(z.read(prefix + 'emitter')); image_count += 1
    events = []
    decoder = json.JSONDecoder()
    for line in z.read(prefix + 'census-command.stderr').decode().splitlines():
        pos = line.find('{"event":')
        if pos >= 0:
            item, _ = decoder.raw_decode(line[pos:])
            assert item['event'] in ['cseed-shadow-phase', 'record-storage-census-arenas', 'record-storage-census-class']
            events.append(item)
    assert events == load('events.json')
    phases = [r for r in events if r['event'] == 'cseed-shadow-phase']
    phase_names = ['dispatch-start', 'report-start', 'report-returned', 'dispatch-returned',
                   'completion-written', 'flush-start', 'flush-end', 'supervisor-status']
    assert [r['phase'] for r in phases] == phase_names
    child = phases[0]['pid']; terminal = phases[-1]
    assert phases[0]['value'] == 60 and phases[1]['value'] == 1139
    assert all(r['value'] == 1 for r in phases[2:5])
    assert all(r['pid'] == child for r in phases[:-1])
    assert terminal['pid'] == result['pid'] and terminal['child_pid'] == child
    assert terminal['reaped'] and terminal['completed'] and not terminal['parent_timeout']
    assert terminal['deadline_seconds'] == 60 and terminal['exit_code'] == 0 and terminal['signal'] == 0
    assert not terminal['clock_failure'] and all(r['clock_ok'] for r in phases)
    clocks = [r['monotonic_seconds'] * 10**9 + r['monotonic_nanoseconds'] for r in phases]
    assert clocks == sorted(clocks)
    snapshots = []
    for phase in phase_names[:-1]:
        arena_rows = [r for r in events if r['event'] == 'record-storage-census-arenas' and r['phase'] == phase]
        assert len(arena_rows) == 1
        arena = arena_rows[0]
        assert arena['pid'] == child and arena['created'] - arena['freed'] == arena['live'] >= 0
        assert arena['arena_bytes'] == 2056
        classes = [r for r in events if r['event'] == 'record-storage-census-class' and r['phase'] == phase]
        assert len(classes) == len({r['stride'] for r in classes})
        for r in classes:
            assert r['pid'] == child and 64 <= r['stride'] <= 16384 and r['stride'] % 64 == 0
            assert all(v >= 0 for k, v in r.items() if isinstance(v, int))
            capacity = 65536 // r['stride']
            assert r['pages_created'] - r['pages_freed'] == r['pages']
            assert r['capacity_created'] == r['pages_created'] * capacity
            assert r['retired_capacity'] == r['pages_freed'] * capacity
            assert r['capacity_created'] - r['retired_capacity'] == r['capacity']
            assert r['fresh'] - r['retired_used'] == r['used_slots']
            assert r['acquisitions'] == r['fresh'] + r['reused']
            assert r['acquisitions'] - r['releases'] == r['live_slots']
            assert r['live_slots'] <= r['used_slots'] <= r['capacity']
            assert r['page_bytes'] == r['pages'] * 72 + r['capacity'] * r['stride']
            assert r['peak_page_bytes'] >= r['page_bytes'] and r['requested_total'] >= r['peak_requested'] >= r['live_requested']
            assert r['pages_freed'] == sum(r[k] for k in ['retired_le_1_64', 'retired_le_1_16', 'retired_le_1_4', 'retired_gt_1_4'])
            assert r['detached_freed'] <= r['detached'] <= r['pages_created']
        sums = {k: sum(r[k] for r in classes) for k in ['page_bytes', 'live_requested', 'pages', 'acquisitions',
            'fresh', 'reused', 'releases', 'live_slots', 'used_slots', 'capacity', 'requested_total',
            'pages_created', 'pages_freed', 'retired_capacity', 'retired_used', 'retired_le_1_64']}
        sums['unused_slot_bytes'] = sum((r['capacity'] - r['used_slots']) * r['stride'] for r in classes)
        snapshots.append(dict(phase=phase, arenas=arena['live'], arena_bytes=arena['live'] * 2056,
                              nominal_reserved_bytes=sums['page_bytes'] + arena['live'] * 2056, **sums, classes=classes))
    hosts = load('present-host-libraries.json')
    for name, h in hosts.items():
        data = z.read(prefix + 'present-host-inputs/' + h + '-' + Path(name).name)
        assert sha(data) == h; apple(data)
    for name in names:
        if name.startswith(prefix) and name.endswith('-storage.json'):
            rows = json.loads(z.read(name))
            assert len(rows) == 3 and all(r['free'] >= 20 * 1024**3 and r['free'] / r['total'] >= .10 for r in rows)
    at_report = next(s for s in snapshots if s['phase'] == 'report-start')
    assert at_report['acquisitions'] == at_report['fresh'] == at_report['live_slots'] == 1054139
    assert at_report['reused'] == at_report['releases'] == 0 and at_report['arenas'] == 1
    assert at_report['pages'] == 44667 and at_report['capacity'] == 1054692
    assert at_report['live_requested'] == 2795894560
    assert all(s[k] == 0 for s in snapshots if s['phase'] in ['dispatch-returned', 'completion-written', 'flush-start', 'flush-end']
               for k in ['arenas', 'page_bytes', 'pages', 'live_requested', 'live_slots'])
report = dict(run=RUN, job=JOB, artifact=a.artifact_id, product_revision=PRODUCT, observer_revision=OBSERVER,
    zip_bytes=len(raw), zip_members=len(names), zip_sha256=sha(raw), git_sources_verified=len(original),
    actual_macho_arm64_images=image_count, retained_macho_arm64_hosts=len(hosts), normal_portability_controls_passed=True,
    selected_shadows=phases[1]['value'], shadow_dispatch_completed=terminal['completed'],
    command_exit=result['exit_code'], snapshots=snapshots, qualification=False, original_release_gate_passed=False,
    limits='I verify a changed instrumented diagnostic60 image and nominal allocation arithmetic, including inherited fork state. I establish no RSS, faults, cache misses, paired speedup, full SDK/tool closure, original10 or full emitter/platform acceptance.')
a.out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: v for k, v in report.items() if k != 'snapshots'}))
