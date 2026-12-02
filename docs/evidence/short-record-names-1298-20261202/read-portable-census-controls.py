"""I verify retained native accounting controls; I accept no emitter gate."""
import argparse
import ast
import hashlib
import json
import struct
import subprocess
import zipfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--root', type=Path, required=True)
p.add_argument('--repo', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--metadata', type=Path)
a = p.parse_args()
product = 'd75a8de3f121486a563e41e9b5bf1afee30667b5'
observer = '8d00927dc07e497e7c9f26a27f08a9d26d83bdd5'
sha = lambda b: hashlib.sha256(b).hexdigest()
git = lambda *args: subprocess.check_output(['git', *args], cwd=a.repo)
meta = json.loads((a.metadata or a.root / '15660634708.json').read_text())
assert meta['id'] == 15660634708 and meta['workflow_run']['id'] == 46985258099
assert meta['workflow_run']['head_sha'] == observer and not meta['expired']
assert meta['name'] == 'private-record-storage-census-controls-' + observer
raw = (a.root / '15660634708.zip').read_bytes()
assert len(raw) == meta['size_in_bytes'] == 858391
assert 'sha256:' + sha(raw) == meta['digest'] == 'sha256:31f5f753b764a969890b925d911986a0a67b55f320d3f038d44475af9bf436e3'
job = json.loads((a.root / 'census-portable-controls.job.json').read_text())
assert job['id'] == 143837131485 and job['run_id'] == 46985258099
assert job['head_sha'] == observer and job['conclusion'] == 'success'
assert all(s['conclusion'] == 'success' for s in job['steps'])
with zipfile.ZipFile(a.root / '15660634708.zip') as z:
    names = z.namelist()
    assert len(names) == len(set(names)) == 42 and z.testzip() is None
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
    load = lambda name: json.loads(z.read(name))
    for name in ['ci_record_storage_census.py', 'ci_run_record_storage_census.py']:
        assert z.read(name) == git('show', observer + ':scripts/' + name)
    tree = ast.parse(z.read('ci_record_storage_census.py'))
    control = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'CONTROL' for t in n.targets))
    assert z.read('overlay/control.c') == control.encode()
    original = load('source-original.json')
    tracked = {n.decode() for n in git('ls-tree', '-rz', '--name-only', product).split(b'\0')
               if n and not n.startswith(b'docs/evidence/')}
    assert set(original) == tracked and len(original) == 5430
    request = ''.join(product + ':' + n + '\n' for n in original).encode()
    blobs = subprocess.check_output(['git', 'cat-file', '--batch'], input=request, cwd=a.repo)
    offset = 0
    for name, h in original.items():
        end = blobs.index(b'\n', offset)
        header = blobs[offset:end].split()
        assert len(header) == 3, name
        size = int(header[2])
        assert sha(blobs[end + 1:end + 1 + size]) == h, name
        offset = end + size + 2
    assert offset == len(blobs)
    before = load('source-overlay-before.json')
    assert before == load('source-overlay-after.json') and set(before) == set(original)
    changed = {n for n in before if before[n] != original[n]}
    assert changed == {'src/eval/record_storage.inc', 'src/runtime/shadow_observation.h'}
    overlay = load('overlay/overlay.json')
    assert overlay['product_revision'] == product and overlay['qualification'] is False
    assert set(overlay['changes']) == changed
    for name in changed:
        assert original[name] == overlay['changes'][name]['source_sha256']
        assert before[name] == overlay['changes'][name]['overlay_sha256'] == sha(z.read('overlay/' + name))
    assert load('tools-before.json') == load('tools-after.json')
    results = load('controls-result.json')
    assert results == dict(passed=True, qualification=False, product_revision=product,
        observer_revision=observer, profiles=['normal', 'san'],
        asan_options='detect_leaks=1:halt_on_error=1',
        ubsan_options='halt_on_error=1:print_stacktrace=1')
    expected = dict(stride=128, pages_created=2, pages_freed=2, capacity_created=1024,
        fresh=3, reused=1, acquisitions=4, releases=4, requested_total=256,
        live_requested=0, peak_requested=128, page_bytes=0, peak_page_bytes=65616,
        pages=0, capacity=0, used_slots=0, live_slots=0, retired_capacity=1024,
        retired_used=3, retired_le_1_64=2, retired_le_1_16=0, retired_le_1_4=0,
        retired_gt_1_4=0, detached=1, detached_freed=1)
    images = load('control-images.json')
    assert set(images) == {'control-normal', 'control-san'}
    for profile in ['normal', 'san']:
        build = load('build-control-' + profile + '.json')
        run = load('run-control-' + profile + '.json')
        for row in [build, run]:
            assert row['exit_code'] == 0 and not row['timeout'] and row['limit_seconds'] == 60
            assert row['qualification'] is False
        command = build['command']
        assert all(flag in command for flag in ['-Wall', '-Wextra', '-Werror', '-std=c99', '-D_GNU_SOURCE', '-Isrc', '-g'])
        assert '-DNDEBUG' not in command and command[-3].endswith('/overlay/control.c')
        assert command[-2] == '-o' and command[-1].endswith('/control-' + profile)
        assert run['command'] == [command[-1]]
        if profile == 'san':
            assert all(flag in command for flag in ['-O1', '-fsanitize=address,undefined', '-fno-omit-frame-pointer'])
        else:
            assert '-O3' in command
        binary = z.read('control-' + profile)
        assert sha(binary) == images['control-' + profile]
        assert binary[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<H', binary, 18)[0] == 62
        assert z.read('run-control-' + profile + '.stdout') == b'I pass private-buffer census allocation/reuse/detach/final-release controls.\n'
        events = [json.loads(line) for line in z.read('run-control-' + profile + '.stderr').splitlines() if line.strip()]
        assert events[0] == dict(event='record-storage-census-arenas', phase='control-complete',
                                pid=run['pid'], created=2, freed=2, live=0, arena_bytes=2056)
        assert len(events) == 2
        assert events[1] == dict(event='record-storage-census-class', phase='control-complete', pid=run['pid'], **expected)
    for name in names:
        if name.endswith('-storage.json'):
            rows = load(name)
            assert len(rows) == 3 and all(r['free'] >= 20 * 1024**3 and r['free'] / r['total'] >= .1 for r in rows)
report = dict(run=46985258099, job=143837131485, artifact=15660634708,
    product_revision=product, observer_revision=observer, zip_bytes=len(raw), zip_sha256=sha(raw),
    zip_members=len(names), git_sources_verified=len(original), actual_elf_x86_64_images=2,
    profiles=['normal', 'strict-ASan-UBSan-leak'], accounting_controls_passed=True,
    qualification=False, original_release_gate_passed=False,
    limits='I verify synthetic accounting controls and declared stable tool hashes. I establish no Darwin utilization, complete retained tool/SDK closure, timing improvement or original10 acceptance.')
a.out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report))
