"""I independently re-read the old archive, both retained files and grammar."""
import hashlib
import json
from pathlib import Path
import re
import struct
import zipfile

base = Path(__file__).resolve().parent
manifest = json.loads((base/'retained-sample-input-custody.json').read_text())


def require(condition, text):
    if not condition:
        raise RuntimeError(text)


archive = Path(manifest['archive'])
with archive.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
require(digest == manifest['archive_sha256'] ==
        'aefdea05457fd52fdbf75b484e722b4255abe17cab5ef7842761982b422b012d', 'I refuse archive drift.')
require(archive.stat().st_size == manifest['archive_bytes'] == 83286504, 'I refuse archive length drift.')
verified, bodies = [], {}
require(len(manifest['files']) == 2 and {r['member'] for r in manifest['files']} ==
        {'dispatch-start.sample.txt', 'images/nanoc_c'}, 'I refuse an input set change.')
with zipfile.ZipFile(archive) as source:
    require(len(source.namelist()) == len(set(source.namelist())), 'I refuse duplicate archive members.')
    for row in manifest['files']:
        member = source.read(row['member'])
        retained = Path(row['path']).read_bytes()
        sha = hashlib.sha256(retained).hexdigest()
        require(retained == member and len(member) == row['bytes'] and sha == row['sha256'],
                'I refuse retained/member byte drift.')
        verified.append(dict(member=row['member'], path=row['path'], bytes=len(member), sha256=sha))
        bodies[row['member']] = member
image = bodies['images/nanoc_c']
magic, cpu, subtype, kind, count, size, flags, reserved = struct.unpack_from('<8I', image)
require((magic, cpu, kind) == (0xfeedfacf, 0x100000c, 2), 'I refuse an unexpected image header.')
position, identifiers = 32, []
for _ in range(count):
    require(position+8 <= 32+size <= len(image), 'I refuse load-command bounds.')
    command, length = struct.unpack_from('<II', image, position)
    require(length >= 8 and length % 8 == 0 and position+length <= 32+size, 'I refuse a load-command length.')
    if command == 0x1b:
        require(length == 24, 'I refuse an LC_UUID length.')
        identifiers.append(image[position+8:position+24].hex())
    position += length
require(position == 32+size and identifiers == [manifest['sole_image_uuid']], 'I refuse an image UUID change.')
lines = bodies['dispatch-start.sample.txt'].decode('utf-8').splitlines()
start, images = lines.index('Call graph:'), lines.index('Binary Images:')
end = next(i for i in range(start+1, len(lines)) if lines[i] and not lines[i][0].isspace())
tree = [line for line in lines[start+1:end] if line.strip()]
thread = re.compile(r'^\s*[0-9]+ Thread_')
frame = re.compile(r'^([ +!:|]*)([1-9][0-9]*) (.+?)  \(in ([^)]+)\)(?: \+ ([0-9.,]+))?  \[([^]]+)\]$')
threads = [line for line in tree if thread.match(line)]
frames = [line for line in tree if not thread.match(line)]
require(all(frame.fullmatch(line) for line in frames), 'I refuse unrecorded frame grammar.')
grammar = manifest['grammar']
markers = [line for line in lines if line in ('Call graph:', 'Binary Images:') or
           line.startswith(('Total number in stack', 'Sort by top of stack'))]
require(markers == grammar['section_markers'] and threads == grammar['main_thread_lines'] and
        len(frames) == grammar['frame_count'], 'I refuse section/thread/count drift.')
for field in ('complete_pc_list_examples', 'elided_pc_examples'):
    require(grammar[field] and all(line in frames for line in grammar[field]), 'I refuse grammar-example drift.')
require(grammar['single_pc_example'] in frames and lines[end-4:end] == grammar['tree_last_lines'],
        'I refuse frame-example or tree-end drift.')
image_rows = [line for line in lines[images+1:] if '+nanoc_c ' in line]
require(len(image_rows) == 1, 'I refuse an ambiguous program image.')
reported_uuid = re.search(r'<([0-9A-F-]+)>', image_rows[0]).group(1).replace('-', '').lower()
require(reported_uuid == identifiers[0], 'I refuse a report/image UUID mismatch.')
print(json.dumps({'kind': 'independent_old_sample_custody_verification',
    'verifier_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'manifest_sha256': hashlib.sha256((base/'retained-sample-input-custody.json').read_bytes()).hexdigest(),
    'archive_sha256': digest, 'files': verified, 'uuid': identifiers[0],
    'grammar_and_matching_uuid_verified': True, 'frame_rows': len(frames),
    'custody_verified': True, 'synthetic_identity_for_parser_controls_only': True,
    'descriptive_raw_report_valid': False, 'native_execution': False}, indent=2))
