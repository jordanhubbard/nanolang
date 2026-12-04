"""I preserve specific data-only reader refusals without running native products."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import re
import struct
import subprocess
import sys
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
for name in ['reader', 'repo', 'packets', 'out']:
    parser.add_argument('--' + name, type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(exist_ok=False)
reader_hash = hashlib.sha256(args.reader.read_bytes()).hexdigest()
base = args.packets
original = base / '15802464566.zip'
original_hash = hashlib.sha256(original.read_bytes()).hexdigest()
metadata = json.loads((base / '15802464566-metadata.json').read_text())
job = json.loads((base / 'gcc-job.json').read_text())
with zipfile.ZipFile(original) as archive:
    members = {name: archive.read(name) for name in archive.namelist()}
after = json.loads(members['after.json'])
root = 'heap-roots/' + Path(after['roots_by_prefix']['nano-record-map-heap-'][0]).name + '/'
rows = []


def json_member(data, name, change):
    value = json.loads(data[name]); change(value)
    data[name] = (json.dumps(value, indent=2) + '\n').encode()


def case(name, expected, *, mutate=None, change_meta=None, change_job=None, existing=False):
    directory = args.out / name; directory.mkdir()
    data = dict(members); meta = copy.deepcopy(metadata); state = copy.deepcopy(job)
    archive = original
    if mutate:
        mutate(data)
        archive = directory / 'changed.zip'
        with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as output:
            for member, raw in data.items():
                output.writestr(member, raw)
        meta['size_in_bytes'] = archive.stat().st_size
        meta['digest'] = 'sha256:' + hashlib.sha256(archive.read_bytes()).hexdigest()
    if change_meta:
        change_meta(meta)
    if change_job:
        change_job(state)
    m = directory / 'metadata.json'; m.write_text(json.dumps(meta, indent=2) + '\n')
    j = directory / 'job.json'; j.write_text(json.dumps(state, indent=2) + '\n')
    report = directory / 'report.json'
    if existing:
        report.write_bytes(b'I preserve this existing report.\n')
    argv = [sys.executable, '-I', str(args.reader), '--role', 'gcc', '--repo', str(args.repo),
            '--archive', str(archive), '--metadata', str(m), '--job', str(j), '--out', str(report)]
    done = subprocess.run(argv, capture_output=True, timeout=120)
    (directory / 'stdout.txt').write_bytes(done.stdout)
    (directory / 'stderr.txt').write_bytes(done.stderr)
    assert done.returncode != 0 and expected in done.stderr.decode(), (name, done.stderr.decode())
    if existing:
        assert report.read_bytes() == b'I preserve this existing report.\n'
    else:
        assert not report.exists()
    deltas = {n: {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
              for n, raw in data.items() if members.get(n) != raw}
    for n in deltas:
        target = directory / 'changed-members' / n
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data[n])
    rows.append({'case': name, 'exit_code': done.returncode, 'specific_refusal': expected,
                 'changed_members': deltas, 'argv': argv,
                 'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                 'report_withheld_or_preserved': True})
    if mutate:
        archive.unlink()  # I retain exact deltas; the official archive stays untouched.


case('wrong-head', 'I require my exact product head.',
     change_meta=lambda m: m['workflow_run'].update(head_sha='0' * 40))
case('wrong-role', 'I require my successful original job and attempt.',
     change_job=lambda j: j.update(name='wrong role'))
case('failed-job', 'I require my successful original job and attempt.',
     change_job=lambda j: j.update(conclusion='failure'))
case('missing-step', 'I require successful step: Execute my original test-nanovm',
     change_job=lambda j: j.update(steps=[s for s in j['steps'] if s['name'] != 'Execute my original test-nanovm']))
case('incomplete-api-size', 'I require my complete API-bound archive.',
     change_meta=lambda m: m.update(size_in_bytes=m['size_in_bytes'] + 1))
case('wrong-workflow', 'I require my executed reviewed workflow and product.',
     mutate=lambda d: d.update({'executed-workflow.yml': b'changed\n'}))
case('wrong-source', 'I require all Git-bound source hashes.',
     mutate=lambda d: json_member(d, 'before.json', lambda b: b['sources'].update({'src/nanovm/value.c': '0' * 64})))
case('wrong-tool', 'I require retained selected tool bytes: cc',
     mutate=lambda d: d.update({'selected-tools/cc': b'changed\n'}))
case('missing-mode', 'I require six distinct original heap invocations.',
     mutate=lambda d: json_member(d, 'after.json', lambda a: a.update(roots=a['roots'][:-1])))
case('failed-supervision', 'I require original successful supervised commands.',
     mutate=lambda d: json_member(d, root + 'value-build-status.json', lambda a: a.update(timeout=True)))
case('wrong-native-architecture', 'I require x86-64 and the expected native file type.',
     mutate=lambda d: d.update({root + 'heap': d[root + 'heap'][:18] + struct.pack('<H', 1) + d[root + 'heap'][20:]}))
case('missing-heap-marker', 'I require the original completed heap assertion marker.',
     mutate=lambda d: d.update({root + 'heap-run-stdout.log': b'no assertions completed\n'}))
case('false-forced-header-flag', 'I require an honest forced-header reproduction flag.',
     mutate=lambda d: json_member(d, 'feature-probe-summary.json', lambda a: a.update(linux_202405_header_path_exercised=False)))
case('missing-vm-summary', 'I require original fixture completion: test-nanovm',
     mutate=lambda d: d.update({'test-nanovm.log': b'569591\n'}))
case('failed-vm-summary', 'I require the actual VM zero-failure summary.',
     mutate=lambda d: d.update({'test-nanovm.log': b'=== Results: 569590 passed, 1 failed, 569591 total ===\n'}))
def failed_capture(data):
    result = json.loads(data['linux-capture.json']); result['error'] = 'injected retained selection error'
    data['linux-capture.json'] = (json.dumps(result, indent=2) + '\n').encode()
    json_member(data, 'before.json', lambda b: b['configurations'].update({'linux-capture': result}))

case('failed-capture', 'I require a successful settings-preserving capture selection.', mutate=failed_capture)
case('failed-checkout', 'I require every step successful except exactly the opposite-platform pair.',
     change_job=lambda j: next(row for row in j['steps'] if row['name'].startswith('Run actions/checkout@')).update(conclusion='failure'))
case('wrong-compiler-family', 'I require the recorded compiler family for my role.',
     mutate=lambda d: json_member(d, 'before.json', lambda b: b.update(compiler_version='clang version 21\n')))
case('zero-heap-assertions', 'I require my exact positive fixture assertion count.',
     mutate=lambda d: d.update({root + 'heap-run-stdout.log': re.sub(rb'I checked [0-9]+ private heap assertions;', b'I checked 0 private heap assertions;', d[root + 'heap-run-stdout.log'])}))
case('missing-direct-summary', 'I require all three direct unittest cases.',
     mutate=lambda d: d.update({'tests.log': b'no completed unittest summary\n'}))
case('unknown-root-file', 'I require exact original root files and identified Darwin debug companions.',
     mutate=lambda d: d.update({root + 'unexpected.o': b'injected unknown member'}))
case('undefined-carrier-predicate', 'I require the production carrier predicate source and retained symbol.',
     mutate=lambda d: d.update({'images/test_eval_record_fields.nm': re.sub(rb' [Tt] env_carrier_enabled$', b' U env_carrier_enabled', d['images/test_eval_record_fields.nm'], flags=re.M)}))
case('existing-report', 'I refuse an existing report.', existing=True)
assert hashlib.sha256(args.reader.read_bytes()).hexdigest() == reader_hash
assert hashlib.sha256(original.read_bytes()).hexdigest() == original_hash
receipt = {'reader_sha256': reader_hash, 'official_archive_sha256': original_hash,
           'specific_negative_cases': len(rows), 'cases': rows,
           'native_execution': False, 'original_archive_and_reader_unchanged': True}
(args.out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps({k: v for k, v in receipt.items() if k != 'cases'}))
