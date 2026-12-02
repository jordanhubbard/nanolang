"""I inspect my failed original Darwin packet without executing its products."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import zipfile

p = argparse.ArgumentParser()
p.add_argument('archive', type=Path)
p.add_argument('metadata', type=Path)
p.add_argument('job', type=Path)
p.add_argument('--repository', type=Path, required=True)
a = p.parse_args()
head = '1154eb21e70f6af78114aca5b7d5002bb1eac83d'
meta = json.loads(a.metadata.read_text())
job = json.loads(a.job.read_text())
assert meta['id'] == 15657746393 and meta['workflow_run']['id'] == job['run_id'] == 46965850616
assert meta['workflow_run']['head_sha'] == job['head_sha'] == head
assert job['id'] == 143766487969 and job['conclusion'] == 'failure'
steps = {s['name']: s['conclusion'] for s in job['steps']}
assert steps['Execute the original bootstrap with its default limits'] == 'success'
assert steps['Execute the original native compiler and emitter suites'] == 'failure'
assert steps['Verify source and selected tool guards'] == 'success'
sha = lambda raw: hashlib.sha256(raw).hexdigest()
raw = a.archive.read_bytes()
assert len(raw) == meta['size_in_bytes'] and 'sha256:' + sha(raw) == meta['digest']
with zipfile.ZipFile(a.archive) as z:
    names = z.namelist()
    assert len(names) == len(set(names)) and z.testzip() is None
    markers = [n for n in names if n.endswith('/.test_output/c-repair-original-gates/revision.txt')]
    assert len(markers) == 1
    prefix = markers[0][:-len('.test_output/c-repair-original-gates/revision.txt')]
    guard = prefix + '.test_output/c-repair-original-gates/'
    read = lambda name: z.read(prefix + name)
    load = lambda name: json.loads(read(name))
    assert z.read(markers[0]).decode().strip() == head
    tree = subprocess.check_output(['git', 'ls-tree', '-r', head], cwd=a.repository)
    assert z.read(guard + 'source-tree.txt') == tree
    def arm64(body):
        assert body[:4] == b'\xcf\xfa\xed\xfe' and struct.unpack_from('<I', body, 4)[0] == 0x0100000c
    guards = {}
    for kind in ['tools', 'images']:
        before = json.loads(z.read(guard + kind + '-before.json'))
        assert before == json.loads(z.read(guard + kind + '-after.json'))
        for i, (name, digest) in enumerate(sorted(before.items())):
            member = prefix + 'bin/' + name if kind == 'images' else guard + 'selected-tools/' + str(i) + '-' + Path(name).name
            body = z.read(member)
            assert sha(body) == digest
            if kind == 'images': arm64(body)
        guards[kind] = before
    q = load('bin/nanoc_bootstrap.json')
    assert q['phase'] == 'stage2' and q['raw_stage1_stage2_equal']
    assert q['stage_timeout_seconds'] == 1800 and q['shadow_timeout_seconds'] == 30
    assert len(q['steps']) == 17 and all(s['exit_code'] == 0 for s in q['steps'])
    assert read('bin/nanoc_stage1.nvm') == read('bin/nanoc_stage2.nvm')
    for name, digest in q['artifacts'].items(): assert sha(read('bin/' + name)) == digest
    for name, digest in q['tools'].items(): assert sha(read('bin/' + name)) == digest
    def retained(absolute):
        relative = Path(absolute).relative_to(q['root'])
        assert '..' not in relative.parts
        return prefix + str(relative)
    for row in q['steps']: assert sha(z.read(retained(row['log']))) == row['log_sha256']
    assert len(q['hosts']) == 6
    for name, digest in q['hosts'].items():
        body = z.read(retained(name))
        assert sha(body) == digest
        arm64(body)
    native = z.read(guard + 'native-suites.log').decode()
    assert re.search(r'^Ran 36 tests in [^\n]+\n\nOK(?:\n|$)', native, re.M)
    assert re.search(r'^Ran 0 tests in ', native, re.M)
    assert 'I stopped shadow execution after 10 seconds.' in native and 'FAILED (errors=1)' in native
    diagnostic = json.loads(z.read(guard + 'emitter-setup-diagnostic.json'))
    assert diagnostic['qualification'] is False and diagnostic['shadow_seconds'] == 10
    events = []
    decoder = json.JSONDecoder()
    for line in z.read(guard + 'emitter-setup-diagnostic.stderr').decode(errors='replace').splitlines():
        start = line.find('{"event":')
        if start >= 0:
            event, used = decoder.raw_decode(line[start:])
            events.append(event)
    starts = [e for e in events if e['event'] == 'shadow-start']
    completed = [e for e in events if e['event'] == 'shadow-complete']
    print(json.dumps(dict(run=46965850616, head=head, job=job['id'], artifact=meta['id'],
                          archive_bytes=len(raw), archive_sha256=sha(raw), members=len(names),
                          source_tree_verified=True, selected_tool_image_guards=guards,
                          actual_macho_arm64_production_images=len(guards['images']),
                          bootstrap_steps=17, bootstrap_raw_equal=True,
                          raw_module_bytes=len(read('bin/nanoc_stage1.nvm')),
                          host_libraries=6, native_methods_passed=36, emitter_methods_run=0,
                          original_shadow_deadline=10, original_emitter_gate_passed=False,
                          separate_diagnostic=diagnostic,
                          diagnostic_trace_sha256=sha(z.read(guard + 'emitter-setup-diagnostic.stderr')),
                          diagnostic_phase_events=[e for e in events if e['event'] == 'cseed-shadow-phase'],
                          diagnostic_shadow_starts=len(starts), diagnostic_shadows_completed=len(completed),
                          diagnostic_last_start=starts[-1] if starts else None,
                          diagnostic_last_completion=completed[-1] if completed else None,
                          limits='I verify this failed packet and recorded bootstrap bytes/logs, not its complete declared source/tool/SDK closure or the untraced timeout phase.',
                          release_accepted=False, native_execution=False), indent=2))
