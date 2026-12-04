"""I count exclusive sampled frames; I infer no elapsed speedup from them."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archive', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
assert not args.out.exists()
raw = args.archive.read_bytes()
assert len(raw) == 83260563
assert hashlib.sha256(raw).hexdigest() == '15ae9f1ce91ce7a5f29f41fb19470953b7af6b3a7894336a25e82981509051f4'
with zipfile.ZipFile(args.archive) as archive:
    text = archive.read('dispatch-start.sample.txt').decode()
    cpu = json.loads(archive.read('cpu-readback.json'))
    result = json.loads(archive.read('result.json'))
    seed = archive.read('images/nanoc_c')
    assert hashlib.sha256(seed).hexdigest() == json.loads(archive.read('images-before.json'))['nanoc_c']
assert result['observation_passed'] and result['product'] == '6da08eace402a19ebac72a3ea5d5fe3260b1d6a4'
assert re.search(r'^Process:\s+nanoc_c \[' + str(cpu['child_pid']) + r'\]$', text, re.M)
body = text.split('Call graph:\n', 1)[1].split('\nTotal number in stack', 1)[0]
assert 'Total number in stack' in text
nodes = []
stack = []
roots = []
for line in body.splitlines():
    if not line.strip():
        continue
    match = re.fullmatch(r'([ +!:|]*)(\d+) (.+)', line)
    assert match is not None, line
    indent, count, frame = match.groups()
    level = len(indent)
    while stack and nodes[stack[-1]]['level'] >= level:
        stack.pop()
    parent = stack[-1] if stack else None
    if parent is not None:
        assert level == nodes[parent]['level'] + 2, line
    node = {'level': level, 'count': int(count), 'frame': frame,
            'parent': parent, 'children': []}
    index = len(nodes)
    nodes.append(node)
    if parent is None:
        assert frame.startswith('Thread_'), frame
        roots.append(index)
    else:
        nodes[parent]['children'].append(index)
    stack.append(index)

exclusive = collections.Counter()
program = collections.Counter()
leaves_by_program = collections.defaultdict(collections.Counter)
unmapped = 0
for node in nodes:
    count = node['count'] - sum(nodes[i]['count'] for i in node['children'])
    assert count >= 0, node
    node['exclusive'] = count
    if not count:
        continue
    symbol = re.match(r'(.+?)\s+\(in ([^)]+)\)', node['frame'])
    label = symbol.group(1) + ' (in ' + symbol.group(2) + ')' if symbol else node['frame']
    exclusive[label] += count
    current = node
    while '(in nanoc_c)' not in current['frame'] and current['parent'] is not None:
        current = nodes[current['parent']]
    if '(in nanoc_c)' in current['frame']:
        program[current['frame']] += count
        leaves_by_program[current['frame']][label] += count
    else:
        unmapped += count
total = sum(nodes[i]['count'] for i in roots)
assert total == sum(exclusive.values()) == sum(program.values()) + unmapped
collapsed = text.split('Sort by top of stack, same collapsed (when >= 5):\n', 1)[1].split('Binary Images:', 1)[0]
summary = {}
for line in collapsed.splitlines():
    match = re.fullmatch(r'\s*(.+?)\s+\(in ([^)]+)\)\s+(\d+)', line)
    if match:
        name, image_name, count = match.groups()
        label = name + ' (in ' + image_name + ')'
        assert label not in summary
        summary[label] = int(count)
assert summary == {name: count for name, count in exclusive.items() if count >= 5}
report = {'product': result['product'], 'observer': result['observer'],
          'archive_sha256': hashlib.sha256(raw).hexdigest(),
          'nanoc_c_sha256': hashlib.sha256(seed).hexdigest(),
          'cpu_counter_samples': cpu['samples'], 'usable_cpu_counter_samples': cpu['usable_samples'],
          'cpu_observed_wall_seconds': cpu['observed_wall_seconds'],
          'cpu_observed_user_seconds': cpu['observed_user_seconds'],
          'cpu_observed_system_seconds': cpu['observed_system_seconds'],
          'apple_callgraph_root_samples': total, 'parsed_callgraph_nodes': len(nodes),
          'root_threads': [nodes[i]['frame'] for i in roots],
          'exclusive_frame_counts': dict(exclusive.most_common()),
          'nearest_program_frame_counts': dict(program.most_common()),
          'apple_collapsed_leaf_summary_matches': True,
          'nearest_program_leaf_counts': {name: dict(rows.most_common()) for name, rows in leaves_by_program.items()},
          'program_mapped_samples': sum(program.values()), 'unmapped_samples': unmapped,
          'method': 'I subtract each node\'s immediate-child counts from its inclusive count and require nonnegative exclusive counts and exact root conservation. I attribute each exclusive sample to its nearest retained nanoc_c ancestor frame when present.',
          'limits': 'CPU counter observations and Apple callgraph counts are different data streams with different windows. Counts are sampled attribution, not elapsed cost, a byte distribution, or paired speedup. I infer no post-report cleanup or untraced phase.',
          'accepted_speedup': False, 'accepted_original_emitter': False,
          'accepted_release': False, 'native_execution': False}
args.out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: v for k, v in report.items() if k not in ['exclusive_frame_counts', 'nearest_program_frame_counts', 'nearest_program_leaf_counts']}, indent=2))
print('My first exclusive frames:', json.dumps(dict(exclusive.most_common(12))))
print('My first program ancestors:', json.dumps(dict(program.most_common(12))))
