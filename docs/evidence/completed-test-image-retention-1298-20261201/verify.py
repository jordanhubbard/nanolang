"""I verify my retained recovery metadata; I do not execute retained images."""
from pathlib import Path
import gzip, hashlib, json
root = Path(__file__).resolve().parent
def read(name):
    path = root / name
    raw = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    return json.loads(raw)
inv, result, controls = [read(n) for n in ('inventory.json', 'result.json', 'restoration-controls.json')]
entries = inv['entries']
assert len(entries) == len({e['relative'] for e in entries}) == result['images'] == 70
for entry in entries:
    rel = Path(entry['relative'])
    assert len(rel.parts) == 4 and rel.parts[0] in ('normal', 'san')
    assert rel.parts[1:3] == ('source', 'obj') and rel.name.startswith('test')
    assert not rel.suffix and '..' not in rel.parts and 0 < entry['mode'] <= 0o777
    assert entry['bytes'] > entry['packed_bytes'] > 0
    for field in ('sha256', 'packed_sha256'):
        assert len(entry[field]) == 64 and int(entry[field], 16) >= 0
assert sum(e['bytes'] for e in entries) == result['raw_bytes']
assert sum(e['packed_bytes'] for e in entries) == result['packed_bytes']
assert result['raw_bytes'] - result['packed_bytes'] == result['logical_bytes_reclaimed']
assert sum(e['allocated_bytes'] - e['packed_allocated_bytes'] for e in entries) == result['allocated_bytes_reclaimed']
before, after = [read('protected-' + n + '.json.gz') for n in ('before', 'after')]
assert before == after and len(before) == 6357
assert len(inv['terminal_receipts']) == 4
for name, expected in inv['terminal_receipts'].items():
    raw = gzip.decompress((root / 'terminal' / (name + '.gz')).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == expected['sha256']
    state = json.loads(raw)
    assert state['phase'] == expected['phase'] == 'terminal'
    assert state.get('failed_phase') == expected['failed_phase']
assert inv['terminal_receipts']['normal/state.json']['failed_phase']
assert inv['terminal_receipts']['normal/qualification-state.json']['failed_phase']
for name in ('process-before.json', 'process-pack.json'):
    process = read(name)
    assert process['accessible_processes_checked'] > 0 and process['references'] == []
assert [c['exit_code'] for c in controls['cases']] == [0, 0, 1, 1]
for key in ('mode_and_mtime_match', 'matching_existing_inode_preserved', 'mismatching_existing_bytes_preserved', 'corrupt_archive_produces_no_output'):
    assert controls[key] is True
assert controls['images_executed'] == 0 and result['qualification'] is False
verification = read('verification.json')
assert verification['images_retained_and_reverified'] == 70
assert verification['protected_inputs_byte_equal'] == 6357
assert verification['original_acceptance_unchanged'] is True
assert verification['full_worker_admission_established'] is False
assert verification['qualification'] is False
print(json.dumps({'metadata_verified': True, 'images': 70, 'protected_inputs': 6357, 'terminal_receipts': 4, 'qualification': False}))
