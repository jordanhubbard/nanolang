#!/usr/bin/env python3
"""I inspect retained original platform gates without executing their products."""
import argparse
import ast
import hashlib
import gzip
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zipfile

if not __debug__:
    raise SystemExit('I require enabled verification checks; optimized Python is refused.')

PRODUCT = 'ba3309aa87a8ae7ba6815e8b4049e7a3553ca25f'
RUN = 46328777603
MANIFEST_SHA256 = '9cdfddadb11c5416691667b91ac0fc90de52498b5069e0295882eeba8bb7535c'
EXPECTED = {
    'linux-bootstrap': (141553543865, 15339250263, 'linux', 'bootstrap'),
    'linux-cache': (141553543930, 15337199299, 'linux', 'cache'),
    'darwin-bootstrap': (141553543948, 15337833691, 'darwin', 'bootstrap'),
    'darwin-cache': (141553543639, 15341586023, 'darwin', 'cache'),
}
ROOT = Path(__file__).resolve().parent
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def safe_name(name):
    path = PurePosixPath(name)
    assert (name and not path.is_absolute() and '..' not in path.parts and
            '\\' not in name and ':' not in name and
            all(part not in ('', '.') for part in name.split('/'))), name


def local(name):
    safe_name(name)
    path = (ROOT / name).resolve()
    assert path.is_relative_to(ROOT), name
    return path


def hashed(raw):
    return {'bytes': len(raw), 'sha256': sha(raw)}


def git_blob(raw):
    return hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()


def tree_entries(raw):
    result = {}
    for line in raw.decode().split('\n'):
        if not line:
            continue
        header, name = line.split('\t', 1)
        mode, kind, identity = header.split()
        if name.startswith('"'):
            name = os.fsdecode(ast.literal_eval('b' + name))
        assert name not in result
        result[name] = (mode, kind, identity)
    return result


def git_tree_id(tree):
    """I reconstruct the canonical Git tree hash from the recursive source listing."""
    root = {}
    for name, record in tree.items():
        parts = name.split('/')
        assert all(part not in ('', '.', '..') for part in parts)
        node = root
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            assert isinstance(node, dict)
        assert parts[-1] not in node
        mode, kind, oid = record
        assert mode in ('100644', '100755', '120000', '160000')
        assert kind == ('commit' if mode == '160000' else 'blob')
        assert re.fullmatch('[0-9a-f]{40}', oid)
        node[parts[-1]] = record
    def digest(node):
        entries = []
        for name, value in sorted(node.items(), key=lambda item: os.fsencode(item[0]) + (b'/' if isinstance(item[1], dict) else b'')):
            if isinstance(value, dict):
                mode, oid = '40000', digest(value)
            else:
                mode, _, oid = value
            entries.append(mode.encode() + b' ' + os.fsencode(name) + b'\0' + bytes.fromhex(oid))
        raw = b''.join(entries)
        return hashlib.sha1(b'tree ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    return digest(root)


def source_text(name, raw, tree):
    safe_name(name)
    path = PurePosixPath(name)
    special = {'Makefile.gnu', 'scripts/bootstrap_nanoisa.py', 'tests/bootstrap_native_guard.py'}
    roots = {'src_nano', 'src', 'modules', 'std', 'stdlib'}
    assert name in special or (path.parts[0] in roots and
           path.suffix in {'.nano', '.c', '.h', '.inc', '.json'})
    assert name != 'modules/index.json' and all(not part.startswith('.') for part in path.parts)
    assert not set(path.parts) & {'bin', 'obj', '_temp'}
    assert b'\0' not in raw
    assert raw[:4] not in (b'\x7fELF', b'\xcf\xfa\xed\xfe', b'\xfe\xed\xfa\xcf', b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca')
    assert tree[name][0] in ('100644', '100755') and tree[name][1] == 'blob'
    assert git_blob(raw) == tree[name][2]


def image(raw, platform, kind):
    if platform == 'linux':
        assert len(raw) >= 64 and int.from_bytes(raw[52:54], 'little') == 64
        assert raw[:6] == b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20], 'little') == 62
        assert int.from_bytes(raw[16:18], 'little') in {'executable': (2, 3), 'host': (3,), 'object': (1,)}[kind]
        if kind == 'object':
            offset = int.from_bytes(raw[40:48], 'little')
            size, count = (int.from_bytes(raw[a:a+2], 'little') for a in (58, 60))
            assert size == 64 and count > 0 and offset + size * count <= len(raw)
        else:
            offset = int.from_bytes(raw[32:40], 'little')
            size, count = (int.from_bytes(raw[a:a+2], 'little') for a in (54, 56))
            assert size == 56 and count > 0 and offset + size * count <= len(raw)
            loads = []
            for i in range(count):
                h = raw[offset + i*size:offset + (i+1)*size]
                if int.from_bytes(h[:4], 'little') == 1:
                    fileoff, address, filesz, memsz = (int.from_bytes(h[a:a+8], 'little') for a in (8, 16, 32, 40))
                    assert fileoff + filesz <= len(raw) and filesz <= memsz
                    loads.append((address, memsz, int.from_bytes(h[4:8], 'little')))
            assert loads
            if kind == 'executable':
                entry = int.from_bytes(raw[24:32], 'little')
                assert entry and any(a <= entry < a+n and flags & 1 for a, n, flags in loads)
    else:
        assert len(raw) >= 32
        assert raw[:4] == b'\xcf\xfa\xed\xfe' and int.from_bytes(raw[4:8], 'little') == 0x100000c
        assert int.from_bytes(raw[12:16], 'little') in {'executable': (2,), 'host': (6, 8), 'object': (1,)}[kind]
        count, size = (int.from_bytes(raw[a:a+4], 'little') for a in (16, 20))
        assert count > 0 and 32 + size <= len(raw)
        offset, segments, entry = 32, [], None
        for _ in range(count):
            assert offset + 8 <= 32 + size
            command, length = (int.from_bytes(raw[a:a+4], 'little') for a in (offset, offset+4))
            assert length >= 8 and offset + length <= 32 + size
            if command == 0x19:
                assert length >= 72
                sections = int.from_bytes(raw[offset+64:offset+68], 'little')
                assert length >= 72 + 80 * sections
                fileoff, filesz = (int.from_bytes(raw[a:a+8], 'little') for a in (offset+40, offset+48))
                assert fileoff + filesz <= len(raw)
                segments.append((fileoff, filesz, int.from_bytes(raw[offset+60:offset+64], 'little')))
            if command == 0x80000028:
                assert length >= 24 and entry is None
                entry = int.from_bytes(raw[offset+8:offset+16], 'little')
            offset += length
        assert offset == 32 + size and segments
        if kind == 'executable':
            assert entry is not None and any(a <= entry < a+n and flags & 4 for a, n, flags in segments)


class Archive:
    def __init__(self, spec, *, check_members=True):
        parts = []
        for row in spec['parts']:
            raw = local(row['name']).read_bytes()
            assert hashed(raw) == {key: row[key] for key in ('bytes', 'sha256')}
            parts.append(raw)
        raw = b''.join(parts)
        assert hashed(raw) == {key: spec[key] for key in ('bytes', 'sha256')}
        self.zip = zipfile.ZipFile(io.BytesIO(raw))
        names = self.zip.namelist()
        assert len(names) == len(set(names))
        for info in self.zip.infolist():
            safe_name(info.filename)
            assert not info.is_dir()
        if check_members:
            observed = {}
            for info in self.zip.infolist():
                digest, size = hashlib.sha256(), 0
                with self.zip.open(info) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(block)
                        size += len(block)
                assert size == info.file_size
                observed[info.filename] = {'bytes': size, 'sha256': digest.hexdigest(), 'crc32': info.CRC}
            assert observed == spec['members']
        gate = '.test_output/c-repair-original-gates/'
        revision = [name for name in names if name.endswith(gate + 'revision.txt')]
        assert len(revision) == 1
        self.prefix = revision[0][:-len(gate + 'revision.txt')]
        assert self.prefix == 'nanolang/nanolang/'
        self.gate = gate

    def read(self, name):
        return self.zip.read(self.prefix + name)

    def record(self, name):
        return json.loads(self.read(name))

    def log(self, name):
        return self.read(self.gate + name).decode()


def nested_storage(archive, kind):
    records, labels = {}, set()
    expected_labels = ({'original-cache-workers'} if kind == 'cache' else
                       {'original-bootstrap', 'original-native-suites', 'compiler-line-splitting'})
    for name in archive.zip.namelist():
        if not name.endswith('.tar.gz'):
            continue
        assert name.startswith(archive.prefix + '.test_output/retirement/storage/nano-qualification-')
        assert name + '.json' in archive.zip.namelist()
        raw = archive.zip.read(name)
        expected = json.loads(archive.zip.read(name + '.json'))
        assert sha(raw) == expected['archive_sha256']
        observed = {}
        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as stream:
            for entry in stream:
                safe_name(entry.name)
                assert entry.name not in observed
                row = {'mode': entry.mode}
                if entry.isdir():
                    row['kind'] = 'directory'
                elif entry.issym():
                    row.update(kind='link', target=entry.linkname)
                else:
                    assert entry.isfile() or entry.islnk()
                    digest, size = hashlib.sha256(), 0
                    with stream.extractfile(entry) as content:
                        for block in iter(lambda: content.read(1024 * 1024), b''):
                            digest.update(block)
                            size += len(block)
                    row.update(kind='file', size=size, sha256=digest.hexdigest())
                observed[entry.name] = row
        assert observed == expected['entries']
        journal = archive.zip.read(name[:-len('.tar.gz')] + '.jsonl').decode()
        events = [json.loads(line) for line in journal.splitlines()]
        assert len(events) >= 3
        assert [event['event'] for event in events] == ['before'] + ['running'] * (len(events)-3) + ['after', 'archived']
        basename = PurePosixPath(name).name[:-len('.tar.gz')]
        assert all(PurePosixPath(event['temporary_root']).name == basename for event in events)
        assert len({event['temporary_root'] for event in events}) == 1
        assert all(PurePosixPath(event['temporary_root']).parent.name == '_temp' for event in events)
        assert events[-1]['archive'].endswith('/.test_output/retirement/storage/' + basename + '.tar.gz')
        label = events[0]['label']
        assert label in expected_labels and label not in labels
        assert all(event['label'] == label for event in events)
        after = [event for event in events if event['event'] == 'after']
        assert len(after) == 1 and after[0]['returncode'] == 0
        assert events[-1]['archive_sha256'] == sha(raw)
        command = events[0]['command']
        assert command[:5] == ['make', '-f', 'Makefile.gnu', '-j1', 'CC=cc']
        target = {'original-bootstrap': ['bootstrap3'],
                  'original-native-suites': ['test-native-shadows', 'test-native-shadow-emitter'],
                  'compiler-line-splitting': ['test-compiler-line-splitting'],
                  'original-cache-workers': ['test-bytecode-shadows', 'test-module-assembly-workers']}[label]
        assert command == ['make', '-f', 'Makefile.gnu', '-j1', 'CC=cc'] + target
        records[name] = dict(**hashed(raw), label=label, entries=len(observed), empty=not observed)
        labels.add(label)
    assert labels == expected_labels
    storage_prefix = archive.prefix + '.test_output/retirement/storage/'
    actual = {name for name in archive.zip.namelist() if name.startswith(storage_prefix)}
    triples = {member for name in records for member in (name, name + '.json', name[:-len('.tar.gz')] + '.jsonl')}
    assert actual == triples, 'I refuse unpaired or partial storage evidence'
    return {'archives': records, 'entries': sum(row['entries'] for row in records.values())}


def unittest_results(text):
    """I bind each discovered count to its immediately following terminal status."""
    events = list(re.finditer(r'^Ran [^\n]*$|^(?:OK|FAILED)\b[^\n]*$', text, re.M))
    assert events and len(events) % 2 == 0
    result = []
    for summary, status in zip(events[::2], events[1::2]):
        count = re.fullmatch(r'Ran (\d+) tests? in ([0-9]+(?:\.[0-9]+)?)s', summary.group())
        success = re.fullmatch(r'OK(?: \(skipped=(\d+)\))?', status.group())
        assert count and success, 'I require paired successful unittest summaries'
        assert not text[summary.end():status.start()].strip(), 'I refuse interleaved terminal reports'
        result.append((int(count[1]), count[2], int(success[1] or 0)))
    return result


def job_results(text):
    lines = []
    for line in text.split('\n'):
        line = re.sub(r'^\d{4}-\d\d-\d\dT\S+Z ', '', line)
        lines.append(re.sub(r'\x1b\[[0-9;]*m', '', line))
    return unittest_results('\n'.join(lines))


def summaries(text):
    return [[str(count), elapsed] for count, elapsed, _ in unittest_results(text)]


def check_source_selection(names, tree):
    expected = {'Makefile.gnu', 'scripts/bootstrap_nanoisa.py', 'tests/bootstrap_native_guard.py',
                'modules/index.json'}
    for name, (mode, kind, _) in tree.items():
        path = PurePosixPath(name)
        if (path.parts[0] in {'src_nano', 'src', 'modules', 'std', 'stdlib'}
                and path.suffix in {'.nano', '.c', '.h', '.inc', '.json'}
                and all(not part.startswith('.') for part in path.parts)):
            assert kind == 'blob' and mode in ('100644', '100755')
            expected.add(name)
    assert set(names) == expected, 'I require the complete original producer source selection'


def check_bootstrap_selections(boot, platform):
    tools = {'nano_virt', 'nano_vm', 'nanoisa', 'nvm2c', 'nano_aot_runtime.o'}
    if platform == 'linux':
        tools.add('nano_as_capture.so')
    assert set(boot['tools']) == tools
    assert set(boot['artifacts']) == {'nanoc_seed.nvm', 'nanoc_stage1.nvm',
                                     'nanoc_stage2.nvm', 'nanoc_stage1', 'nanoc_stage2'}
    hosts = {'compiler_support', 'nanoisa', 'std', 'file_source_inputs',
             'file_source_catalog', 'file_product'}
    names = []
    for name in boot['hosts']:
        path = Path(name)
        assert path.parent.name.startswith('.nano-gen-')
        assert path.suffix == ('.so' if platform == 'linux' else '.dylib')
        names.append(path.name.removeprefix('lib').split('.')[0])
    assert len(names) == 6 and set(names) == hosts


def check_images_selection(before, platform, capture_present):
    expected = {'nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa', 'nano_aot_runtime.o'}
    if platform == 'linux':
        assert capture_present
    if capture_present:
        expected.add('nano_as_capture.so')
    assert set(before) == expected


def check_bootstrap(a, platform, common):
    boot = a.record('bin/nanoc_bootstrap.json')
    assert boot['version'] == 2
    check_bootstrap_selections(boot, platform)
    assert boot['phase'] == 'stage2' and boot['raw_stage1_stage2_equal'] is True
    assert boot['stage_timeout_seconds'] == 1800 and boot['shadow_timeout_seconds'] == 30
    assert len(boot['steps']) == 17 and all(row['exit_code'] == 0 for row in boot['steps'])
    assert all('interrupted_or_timed_out' not in row for row in boot['steps'])
    assert not any(name.endswith('/unexpected-native-compiler') for name in a.zip.namelist())
    labels = ['seed', 'seed-verify', 'stage1', 'stage1-verify', 'stage1-translate',
              'stage1-native', 'stage1-hello-compile', 'stage1-hello-execute',
              'stage2', 'stage2-verify', 'stage2-translate', 'stage2-native',
              'stage2-hello-compile', 'stage2-hello-execute', 'seed-final-verify',
              'stage1-final-verify', 'stage2-final-verify']
    assert [row['label'] for row in boot['steps']] == labels
    assert all(Path(arg).name != 'nanoc_c' for row in boot['steps'] for arg in row['argv'])
    assert all(Path(boot['steps'][i]['argv'][0]).name == 'nano_vm' for i in (1, 2, 3, 8, 9, 14, 15, 16))
    tree = tree_entries(a.read(a.gate + 'source-tree.txt'))
    check_source_selection(boot['sources'], tree)
    assert len(boot['hosts']) == 6
    own, shared = 0, 0
    for name, expected in boot['sources'].items():
        safe_name(name)
        member = a.prefix + name
        if member in a.zip.namelist():
            raw = a.zip.read(member)
            own += 1
        else:
            raw = common.read(name)
            shared += 1
        assert sha(raw) == expected, name
        if name != 'modules/index.json':
            source_text(name, raw, tree)
    # I never borrow a host, executable or generated module index from a
    # source supplement or another platform observation.
    assert a.prefix + 'modules/index.json' in a.zip.namelist()
    work = Path(boot['work'])
    assert work.parent == Path(boot['root']) / 'obj/bootstrap-nanoisa' and work.name.startswith('run-')
    run_directories = {PurePosixPath(name).parts[4] for name in a.zip.namelist()
                       if name.startswith(a.prefix + 'obj/bootstrap-nanoisa/run-')}
    assert run_directories == {work.name}
    for index, row in enumerate(boot['steps']):
        assert Path(row['log']) == work / f"{index:02d}-{row['label']}.log"
        name = Path(row['log']).relative_to(boot['root']).as_posix()
        assert sha(a.read(name)) == row['log_sha256']
    for name, expected in boot['artifacts'].items():
        assert sha(a.read('bin/' + name)) == expected
    for name, expected in boot['tools'].items():
        assert sha(a.read('bin/' + name)) == expected
    for name, expected in boot['hosts'].items():
        relative = Path(name).relative_to(boot['root']).as_posix()
        raw = a.read(relative)
        assert sha(raw) == expected
        image(raw, platform, 'host')
    for name in ('nanoc_stage1', 'nanoc_stage2', 'nanoc'):
        image(a.read('bin/' + name), platform, 'executable')
    one, two = (a.read('bin/nanoc_stage' + n + '.nvm') for n in ('1', '2'))
    assert one == two and one
    assert a.read('bin/nanoc') == a.read('bin/nanoc_stage2')
    assert re.search(r'^✅ bin/nanoc succeeded with bin/nanoc_c removed$', a.log('bootstrap.log'), re.M)
    native = a.log('native-suites.log')
    observed = summaries(native)
    assert [int(n) for n, _ in observed] == [36, 12]
    assert re.findall(r'^OK.*$', native, re.M) == ['OK', 'OK']
    assert not re.search(r'^FAILED\b', native, re.M)
    lines = a.log('compiler-line-splitting.log')
    assert [int(n) for n, _ in summaries(lines)] == [2]
    assert re.findall(r'^OK.*$', lines, re.M) == ['OK']
    assert not re.search(r'^FAILED\b', lines, re.M)
    return {'bootstrap_steps': 17, 'raw_bytes': len(one), 'raw_sha256': sha(one),
            'native_emitter_summaries': observed, 'line_summaries': summaries(lines),
            'own_sources': own, 'supplemented_sources': shared, 'source_count': len(boot['sources']), 'hosts': 6,
            'compiler': boot['compiler'], 'cflags': boot['cflags'], 'ldflags': boot['ldflags'],
            'module_build_cache': boot['module_build_cache']}


def check_cache(a, platform):
    text = a.log('cache-workers.log')
    observed = summaries(text)
    assert [int(n) for n, _ in observed] == [42, 57, 4, 132, 20, 16, 13, 3]
    skips = [skipped for _, _, skipped in unittest_results(text)]
    assert len(skips) == 8
    assert skips == ([0, 9, 0, 24, 1, 0, 0, 0] if platform == 'linux' else [0, 0, 4, 22, 0, 0, 0, 0])
    ran = [int(n) for n, _ in observed]
    assert all(0 <= skipped <= count for skipped, count in zip(skips, ran))
    discovered = sum(ran[:7])
    assert discovered == 284 and ran[7] == 3 and skips[7] == 0
    arrays = a.log('array-regression.log')
    assert [int(n) for n, _ in summaries(arrays)] == [6]
    assert re.findall(r'^OK.*$', arrays, re.M) == ['OK']
    return {'cache_summaries': observed, 'cache_discovered': discovered,
            'cache_executed': discovered - sum(skips[:7]), 'original_skips': sum(skips[:7]),
            'skips_by_suite': skips,
            'worker_methods': 3, 'array_summaries': summaries(arrays)}


SOURCE_FILES = {
    'workflow.yml': '.github/workflows/c-repair-original-gates.yml',
    'bootstrap-producer.py': 'scripts/bootstrap_nanoisa.py',
    'storage-producer.py': 'scripts/ci_qualification_storage.py',
    'verify-no-seed.sh': 'scripts/verify_no_nanoc_c.sh',
    'original-Makefile.gnu': 'Makefile.gnu',
}


def check_job(job, api, name, job_id, artifact_id, platform, kind):
    os_label = 'ubuntu-latest' if platform == 'linux' else 'xcode-27'
    assert job['id'] == job_id and job['run_id'] == RUN and job['run_attempt'] == 1
    assert job['status'] == 'completed' and job['conclusion'] == 'success'
    assert job['head_sha'] == PRODUCT and job['workflow_name'] == 'C repair original qualification'
    assert job['runner_group_name'] == 'GitHub Actions'
    assert all(step['status'] == 'completed' for step in job['steps'])
    assert all(step['conclusion'] in ('success', 'skipped') for step in job['steps'])
    assert job['name'] == f'C repair original gates ({os_label}, {kind})'
    assert job['labels'] == [os_label]
    assert api['id'] == artifact_id and api['expired'] is False
    assert api['url'] == f'https://api.github.com/repos/jordanhubbard/nanolang/actions/artifacts/{artifact_id}'
    assert api['name'] == f'c-repair-original-{os_label}-{kind}-{PRODUCT}'
    assert api['workflow_run']['id'] == RUN and api['workflow_run']['head_sha'] == PRODUCT
    steps = {row['name']: row['conclusion'] for row in job['steps']}
    assert len(steps) == len(job['steps'])
    always = ['Set up job', 'Require a hosted worker before provisioning',
              'Require storage headroom', 'Install Python dependencies',
              'Record source and tool identities', 'Build fresh production tools',
              'Check managed STRING publication and exact alias retention',
              'Verify source and selected tool guards',
              'Retain terminal logs, products and actual host closures', 'Complete job']
    assert all(steps[name] == 'success' for name in always)
    linux = ['Run actions/checkout@v4', 'Install Linux dependencies',
             'Select the existing verified Linux capture assembler']
    darwin = ['Check out Darwin product and original test inputs',
              'Install Darwin dependencies', 'Select the pinned Darwin compiler and SDK']
    for key in linux: assert steps[key] == ('success' if platform == 'linux' else 'skipped')
    for key in darwin: assert steps[key] == ('success' if platform == 'darwin' else 'skipped')
    for key in ['Execute my array repair regression', 'Execute the complete original cache and worker gates']:
        assert steps[key] == ('success' if kind == 'cache' else 'skipped')
    for key in ['Execute the original bootstrap with its default limits',
                'Execute the original native compiler and emitter suites',
                'Check compiler line boundaries and native length work']:
        assert steps[key] == ('success' if kind == 'bootstrap' else 'skipped')
    for key in ['Localize a refused emitter setup at unchanged limits', 'Print retained bootstrap failure logs']:
        assert steps[key] == 'skipped'
    post = 'Post Run actions/checkout@v4' if platform == 'linux' else 'Post Check out Darwin product and original test inputs'
    assert steps[post] == 'success'
    expected = set(always + linux + darwin + [post,
        'Execute my array repair regression', 'Execute the complete original cache and worker gates',
        'Execute the original bootstrap with its default limits',
        'Execute the original native compiler and emitter suites',
        'Check compiler line boundaries and native length work',
        'Localize a refused emitter setup at unchanged limits', 'Print retained bootstrap failure logs'])
    assert set(steps) == expected



def verify(manifest_path, repo=None, current_inputs=False):
    if MANIFEST_SHA256 == 'TO_BE_SEALED':
        raise RuntimeError('I have not sealed or accepted these archives; this is preparation only.')
    if repo:
        repo = Path(subprocess.check_output(['git', '-C', str(repo), 'rev-parse', '--show-toplevel'], text=True).strip()).resolve()
    raw = manifest_path.read_bytes()
    assert sha(raw) == MANIFEST_SHA256, 'I refuse an altered or unpinned manifest before archive access'
    m = json.loads(raw)
    assert m['schema'] == 1 and m['product'] == PRODUCT and m['run'] == RUN
    assert m['whole_release'] is False and m['whole_platform_matrix'] is False
    assert m['source_supplement_substitutes_execution_prerequisites'] is False
    assert set(m['observations']) == set(EXPECTED)
    required = {'run.json', 'matching-sources.zip', 'matching-source-origins.json', *SOURCE_FILES}
    required |= {name + suffix for name in EXPECTED for suffix in ('-job.json', '-artifact.json', '-job.log.gz')}
    assert required <= set(m['sidecars'])
    for name, expected in m['sidecars'].items():
        assert hashed(local(name).read_bytes()) == expected
    run = json.loads(local('run.json').read_bytes())
    assert run['id'] == RUN and run['head_sha'] == PRODUCT and run['run_attempt'] == 1
    assert run['name'] == 'C repair original qualification' and run['event'] == 'push'
    assert run['head_branch'] == 'feat/5.1-service-module-integration'
    assert run['head_commit']['id'] == PRODUCT
    assert run['path'] == '.github/workflows/c-repair-original-gates.yml'
    assert run['repository']['full_name'] == 'jordanhubbard/nanolang'
    assert run['status'] == 'completed' and run['conclusion'] == 'success'
    archives, trees = {}, []
    for name, (job_id, artifact_id, platform, kind) in EXPECTED.items():
        spec = m['observations'][name]
        job = json.loads(local(name + '-job.json').read_bytes())
        api = json.loads(local(name + '-artifact.json').read_bytes())
        check_job(job, api, name, job_id, artifact_id, platform, kind)
        assert api['size_in_bytes'] == spec['bytes'] and api['digest'] == 'sha256:' + spec['sha256']
        a = Archive(spec)
        assert a.read(a.gate + 'revision.txt').decode().strip() == PRODUCT
        trees.append(a.read(a.gate + 'source-tree.txt'))
        archives[name] = a
    assert len({sha(tree) for tree in trees}) == 1 and sha(trees[0]) == m['source_tree_sha256']
    tree = tree_entries(trees[0])
    assert git_tree_id(tree) == run['head_commit']['tree_id'] == '831bb69deba9d8c2ab086de8860321340e2a4f8e'
    for filename, original in SOURCE_FILES.items():
        raw = local(filename).read_bytes()
        assert tree[original][0] in ('100644', '100755') and tree[original][1] == 'blob'
        assert git_blob(raw) == tree[original][2]
    common = zipfile.ZipFile(local('matching-sources.zip'))
    assert len(common.namelist()) == len(set(common.namelist()))
    assert set(common.namelist()) == set(m['matching_sources'])
    origins = json.loads(local('matching-source-origins.json').read_bytes())
    assert set(origins) == set(common.namelist())
    for name in common.namelist():
        raw = common.read(name)
        assert hashed(raw) == m['matching_sources'][name]
        source_text(name, raw, tree)
        assert origins[name] == dict(product=PRODUCT, path=name, git_blob=git_blob(raw))
    if current_inputs:
        assert repo, 'I require --repo when checking current inputs'
        paths = ['src', 'src_nano', 'std', 'stdlib', 'modules', 'spec', 'schema', 'examples',
                 'scripts', 'tests', 'Makefile', 'Makefile.gnu', 'GNUmakefile', '.github']
        tracked = subprocess.check_output(['git', '-C', str(repo), 'ls-files', '-v', '-z', '--', *paths])
        assert tracked, 'I refuse an empty current-input selection'
        assert all(row.startswith(b'H ') for row in tracked.split(b'\0') if row), 'I require fully materialized inputs without skip/assume-unchanged flags'
        subprocess.run(['git', '-C', str(repo), 'diff', '--no-ext-diff', '--no-textconv', '--exit-code', PRODUCT, '--', *paths], check=True)
        untracked = subprocess.check_output(['git', '-C', str(repo), 'ls-files', '--others', '--', *paths])
        assert not untracked, 'I refuse unreviewed untracked product inputs'
    if repo:
        expected = subprocess.check_output(['git', '-C', str(repo), '-c', 'core.quotepath=true', 'ls-tree', '--full-tree', '-r', PRODUCT])
        assert tree == tree_entries(expected)
    report = {}
    for name, a in archives.items():
        _, _, platform, kind = EXPECTED[name]
        job_log = gzip.decompress(local(name + '-job.log.gz').read_bytes()).decode()
        assert PRODUCT in job_log
        api_results = iter(job_results(job_log))
        logs = ['array-regression.log', 'cache-workers.log'] if kind == 'cache' else ['native-suites.log', 'compiler-line-splitting.log']
        for filename in logs:
            for expected in unittest_results(a.log(filename)):
                assert any(row == expected for row in api_results), 'I require API-bound counts, timings, skips and terminal OK status in order'
        assert not any('emitter-setup-diagnostic.' in entry for entry in a.zip.namelist())
        for family in ('images', 'tools'):
            before = a.record(a.gate + family + '-before.json')
            assert before == a.record(a.gate + family + '-after.json') and before
            if family == 'images':
                check_images_selection(before, platform, a.prefix + 'bin/nano_as_capture.so' in a.zip.namelist())
            if family == 'tools':
                actual = {n for n in a.zip.namelist() if n.startswith(a.prefix + a.gate + 'selected-tools/')}
                expected = {a.prefix + a.gate + 'selected-tools/' + str(i) + '-' + Path(path).name
                            for i, path in enumerate(sorted(before))}
                assert actual == expected
            for i, (path, expected) in enumerate(sorted(before.items())):
                member = ('bin/' + path if family == 'images' else
                          a.gate + 'selected-tools/' + str(i) + '-' + Path(path).name)
                content = a.read(member)
                assert sha(content) == expected
                if family == 'images':
                    image(content, platform, 'object' if path.endswith('.o') else
                          'host' if path.endswith(('.so', '.dylib')) else 'executable')
        assert 'Shape constraints: 3890 passed, 0 failed' in a.log('string-binding-regression.log')
        row = check_bootstrap(a, platform, common) if kind == 'bootstrap' else check_cache(a, platform)
        row['temporary_storage'] = nested_storage(a, kind)
        assert row == m['observations'][name]['result']
        report[name] = row
    return {'product': PRODUCT, 'run': RUN, 'observations': report,
            'darwin_cache_accepted': True, 'current_inputs_checked': current_inputs, 'whole_platform_matrix': False,
            'whole_release': False, 'archived_products_executed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'manifest.json')
    parser.add_argument('--repo', type=Path)
    parser.add_argument('--current-inputs', action='store_true',
                        help='I additionally require equality for the explicitly listed product/build/test paths.')
    args = parser.parse_args()
    print(json.dumps(verify(args.manifest, args.repo, args.current_inputs), indent=2))
