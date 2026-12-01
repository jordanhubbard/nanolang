#!/usr/bin/env python3
"""I replay an unfinished candidate checkpoint without running native code."""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

PIN = '5c6aaa38f6f9a514ee4b98b410f687f48b68098b4290ae5de614004ebf9fd363'
sha = lambda raw: hashlib.sha256(raw).hexdigest()
p = argparse.ArgumentParser()
p.add_argument('--repo', type=Path, required=True)
a = p.parse_args()
d = Path(__file__).resolve().parent
raw = (d/'manifest.json').read_bytes()
assert sha(raw) == PIN
m = json.loads(raw)
data = {}
for name, row in m['files'].items():
    packed = (d/name).read_bytes()
    assert sha(packed) == row['compressed_sha256'], name
    raw = gzip.decompress(packed)
    assert len(raw) == row['raw_bytes'] and sha(raw) == row['raw_sha256'], name
    data[name.removeprefix('streams/').removesuffix('.gz')] = raw
for name, row in m['candidate_sources'].items():
    raw = subprocess.check_output(['git','cat-file','blob',row['git_blob']], cwd=a.repo)
    assert sha(raw) == row['sha256'], name
read = lambda name: json.loads(data[name])
first = read('candidate-first/state.json')
assert [c['exit'] for c in first['commands']] == [0,0]
assert read('candidate-first/adjudication.json')['normal_and_SAN_three_targets_passed']
expanded = read('candidate-boundaries/state.json')
assert [c['exit'] for c in expanded['commands']] == [0,2]
prior = read('prior-eval-control/state.json')
assert [c['exit'] for c in prior['commands']] == [2]
for state in [first, expanded, prior]:
    for c in state['commands']:
        assert c['source_guards_match'] and 0 < c['seconds'] < c['deadline_seconds'] == 600
for group in ['candidate-first','candidate-boundaries']:
    for mode, count in [('normal',20 if group=='candidate-first' else 21),
                        ('sanitized',20 if group=='candidate-first' else 21)]:
        rows = [json.loads(line) for line in data[group+'/'+mode+'/stdout'].decode().splitlines()
                if line.startswith('{"case":')]
        assert len(rows) == count and all(r['actual_reclaims']==r['expected_reclaims'] for r in rows)

def leaks(raw):
    records = []
    for block in re.split(r'\n\n+', raw.decode()):
        match = re.match(r'(Direct|Indirect) leak of (\d+) byte\(s\) in (\d+) object\(s\) allocated from:',block)
        if not match:
            continue
        frames = []
        for line in block.splitlines()[1:]:
            frame = re.search(r' in ([^ ]+) ([^ ]+):\d+(?::\d+)?$',line)
            if frame:
                file = frame[2]
                file = re.sub(r'^.*?(?=(?:src|tests)/)', '', file) if 'src/' in file or 'tests/' in file else Path(file).name
                frames.append((frame[1],file))
        records.append((match[1],int(match[2]),int(match[3]),tuple(frames)))
    return records
old = leaks(data['prior-eval-control/sanitized-prior-eval/stderr'])
new = leaks(data['candidate-boundaries/sanitized/stderr'])
assert (sum(x[1] for x in old),sum(x[2] for x in old)) == (5920,158)
assert (sum(x[1] for x in new),sum(x[2] for x in new)) == (5745,149)
assert not collections.Counter(new)-collections.Counter(old)
assert sum((collections.Counter(old)-collections.Counter(new)).values()) == 7
assert not m['component_repair_accepted'] and not m['whole_release_accepted']
print(json.dumps({'retained_checkpoint_verified':True,'candidate_repair_accepted':False,
                  'whole_interpreter_SAN_passed':False,'reported_new_leak_records':0,
                  'prior_only_leak_records':7,'pending_review_findings':2},indent=2))
