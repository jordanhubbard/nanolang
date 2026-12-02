#!/usr/bin/env python3
"""I verify my retained genuine producer and reconstruct my original map pair.

I read Git and ZIP bytes only. I execute no retained product and install no host
library. My resulting manifest separates the producer epoch from future consumers.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import struct
import subprocess
import zipfile

PRODUCER_REV = '5be26e7477bbca021c9d37b459a835bf267773c5'
ZIP_SHA = 'b29cb41e40a3ec736958522dda67f7d191de37446f94b8f10e2f7742ee97c5bc'
ZIP_BYTES = 137224694
PREFIX = 'nanolang/nanolang/'
ARCHIVE_REV = '428f6a2d1c347e1c696230da3ea71895ff64e744'
ARCHIVE = ('docs/evidence/darwin-current-source-20261124/diagnostics/'
           'symbol-prefix-map-storage-refusal-linux-20261126')
ARCHIVE_SHA = 'd22a3e68664b7de7f3645f6b7f9e47e5eade80a3ec76e053601a794a544fcbbe'
PRODUCER_SHA = '04a44db81c65c3052ddb7e836a7633de8a92007684c3ae63d5df5b642bbb57f1'
BOOTSTRAP_SHA = '59321643f22a01e49868ea9974ab7eaf27820c98eb208f51f902329065cfd18d'
CORPUS_SHA = '82f8fdf7ff42e6229b2970e43ae48c8c7614022d495b9a1452ccf0b7e6d597e5'
STEP_LABELS = ['seed', 'seed-verify', 'stage1', 'stage1-verify', 'stage1-translate',
               'stage1-native', 'stage1-hello-compile', 'stage1-hello-execute',
               'stage2', 'stage2-verify', 'stage2-translate', 'stage2-native',
               'stage2-hello-compile', 'stage2-hello-execute', 'seed-final-verify',
               'stage1-final-verify', 'stage2-final-verify']


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError('I refuse my original map pair: ' + message)


def git(repo, *args, data=None):
    return subprocess.check_output(['git', '-C', str(repo), *args], input=data)


def elf(raw, library=False):
    require(raw[:6] == b'\x7fELF\x02\x01' and len(raw) >= 64,
            'I require little-endian ELF64 bytes.')
    require(struct.unpack_from('<H', raw, 18)[0] == 62,
            'I require my retained x86-64 architecture.')
    require(struct.unpack_from('<H', raw, 16)[0] in ({3} if library else {2, 3}),
            'I require the declared ELF product kind.')


def reconstruct(repo):
    """I verify every chunk used by my exact original pair before returning it."""
    get = lambda name: git(repo, 'show', ARCHIVE_REV + ':' + name)
    manifest_raw = get(ARCHIVE + '/manifest.json')
    require(sha(manifest_raw) == ARCHIVE_SHA, 'my original archive identity changed.')
    manifest = json.loads(manifest_raw)
    files = {r['path']: r for r in manifest['files']}
    names = ['failed/baseline.nano', 'failed/candidate.nano', 'failed/harness.nano',
             'failed/qualify.py', 'failed/binding.json', 'failed/baseline/owned_cleanup.py']
    output = {}
    for name in names:
        record = files[name]
        pieces = []
        for key in record['chunks']:
            chunk = manifest['chunks'][key]
            artifact = posixpath.normpath(ARCHIVE + '/' + chunk['artifact'])
            require(artifact.startswith('docs/evidence/'), 'my archive escapes evidence.')
            packed = get(artifact)
            require(len(packed) == chunk['compressed_bytes'] and
                    sha(packed) == chunk['compressed_sha256'], 'my compressed chunk changed.')
            raw = gzip.decompress(packed)
            require(len(raw) == chunk['bytes'] and sha(raw) == key,
                    'my original chunk changed.')
            pieces.append(raw)
        raw = b''.join(pieces)
        require(len(raw) == record['bytes'] and sha(raw) == record['sha256'],
                'my reconstructed original source changed: ' + name)
        output['original/' + name.removeprefix('failed/')] = raw
    binding = json.loads(output['original/binding.json'])
    for role in ['baseline', 'candidate']:
        require(sha(output['original/' + role + '.nano']) == binding[role + '_file_sha256'],
                'my role binding changed: ' + role)
    require(sha(output['original/harness.nano']) == binding['harness_sha256'],
            'my common harness binding changed.')
    corpus = git(repo, 'show', ARCHIVE_REV + ':tests/typecheck_scope_copy_cases.json')
    require(sha(corpus) == CORPUS_SHA and len(json.loads(corpus)['cases']) == 24,
            'my complete original report corpus changed.')
    output['original/cases.json'] = corpus
    return output


def verify_producer(repo, path):
    """I verify my exact original ZIP, fixed point, steps, sources and host closure."""
    require(path.stat().st_size == ZIP_BYTES, 'my retained ZIP size changed.')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2 * 1024 * 1024), b''):
            h.update(block)
    require(h.hexdigest() == ZIP_SHA, 'my retained ZIP digest changed.')
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) == 4065, 'my retained ZIP members changed.')
        require(all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts
                    for n in names), 'my ZIP contains an unsafe member.')
        require(z.testzip() is None, 'my ZIP CRC check failed.')
        read = lambda name: z.read(PREFIX + name)
        guard = '.test_output/c-repair-original-gates/'
        require(read(guard + 'revision.txt').decode().strip() == PRODUCER_REV,
                'my retained producer source pin changed.')
        require(read(guard + 'source-tree.txt') == git(repo, 'ls-tree', '-r', PRODUCER_REV),
                'my retained Git source tree changed.')
        receipt_raw = read('bin/nanoc_bootstrap.json')
        require(sha(receipt_raw) == BOOTSTRAP_SHA, 'my exact bootstrap receipt changed.')
        receipt = json.loads(receipt_raw)
        require(receipt['phase'] == 'stage2' and receipt['raw_stage1_stage2_equal'] is True,
                'my producer is not the bootstrapped Stage2 fixed point.')
        require(receipt['stage_timeout_seconds'] == 1800 and
                receipt['shadow_timeout_seconds'] == 30, 'my bootstrap limits changed.')
        require([s['label'] for s in receipt['steps']] == STEP_LABELS,
                'my original bootstrap steps changed.')
        root = PurePosixPath(receipt['root'])
        require(str(root) == '/home/runner/work/nanolang/nanolang',
                'my embedded producer root changed.')
        retained = lambda absolute: str(PurePosixPath(absolute).relative_to(root))
        for step in receipt['steps']:
            require(step['exit_code'] == 0 and step['elapsed_seconds'] < 1800 and
                    sha(read(retained(step['log']))) == step['log_sha256'],
                    'my bootstrap step or its complete log changed: ' + step['label'])
        for name, expected in {**receipt['tools'], **receipt['artifacts']}.items():
            require(sha(read('bin/' + name)) == expected,
                    'my producer prerequisite bytes changed: ' + name)
        require(receipt['artifacts']['nanoc_stage2'] == PRODUCER_SHA,
                'my genuine producer identity changed.')
        require(read('bin/nanoc_stage1.nvm') == read('bin/nanoc_stage2.nvm') and
                sha(read('bin/nanoc')) == PRODUCER_SHA, 'my installed fixed point changed.')
        elf(read('bin/nanoc_stage2'))
        require(len(receipt['hosts']) == 6, 'my six-library host closure changed.')
        output = {'producer/nanoc_stage2': read('bin/nanoc_stage2'),
                  'producer/bootstrap.json': receipt_raw}
        for name, expected in receipt['hosts'].items():
            relative = retained(name)
            require(relative.startswith('obj/module_cache/'), 'my host escapes its cache.')
            raw = read(relative)
            require(sha(raw) == expected, 'my actual retained host bytes changed: ' + name)
            elf(raw, library=True)
            output['hosts/' + relative] = raw
        source_names = list(receipt['sources'])
        require(len(source_names) == 1389 and all(not PurePosixPath(n).is_absolute() and
                '..' not in PurePosixPath(n).parts and '\n' not in n for n in source_names),
                'my producer source set changed.')
        request = ''.join(PRODUCER_REV + ':' + n + '\n' for n in source_names).encode()
        data = git(repo, 'cat-file', '--batch', data=request)
        offset = 0
        generated = []
        for name in source_names:
            end = data.index(b'\n', offset)
            header = data[offset:end].split()
            if len(header) == 2 and header[-1] == b'missing':
                generated.append(name)
                raw = read(name)
                offset = end + 1
            else:
                require(len(header) == 3 and header[1] == b'blob', 'my source is not a blob.')
                size = int(header[-1])
                raw = data[end + 1:end + 1 + size]
                offset = end + 2 + size
            require(sha(raw) == receipt['sources'][name], 'my producer source changed: ' + name)
        require(offset == len(data) and generated == ['modules/index.json'],
                'my generated source boundary changed.')
        log = read(guard + 'native-suites.log').decode()
        require(re.findall(r'^Ran (\d+) tests? in ', log, re.M) == ['36', '0'] and
                re.search(r'^Ran 36 tests in [^\n]+\n\nOK(?:\n|$)', log, re.M) and
                'I stopped shadow execution after 10 seconds.' in log,
                'my native36 pass or subsequent emitter failure changed.')
        require(re.search(r'^✅ bin/nanoc succeeded with bin/nanoc_c removed$',
                          read(guard + 'bootstrap.log').decode(), re.M),
                'my no-C-seed receipt is missing.')
    return output, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--producer-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'I require a new preparation directory.')
    output, receipt = verify_producer(args.repo, args.producer_zip)
    output.update(reconstruct(args.repo))
    manifest = {'producer_revision': PRODUCER_REV, 'original_archive_revision': ARCHIVE_REV,
                'producer_run': 46646740088, 'producer_artifact': 15491462118,
                'producer_zip_sha256': ZIP_SHA, 'producer_sha256': PRODUCER_SHA,
                'original_archive_manifest_sha256': ARCHIVE_SHA,
                'producer_bootstrap_steps': 17, 'producer_native_methods': 36,
                'producer_emitter_methods': 0, 'producer_emitter_accepted': False,
                'producer_root': receipt['root'], 'producer_hosts': receipt['hosts'],
                'new_bootstrap': False, 'product_executed': False,
                'paired_five_routes_accepted': False, 'release_accepted': False,
                'files': {n: {'bytes': len(raw), 'sha256': sha(raw)}
                          for n, raw in sorted(output.items())}}
    args.output.mkdir(parents=True)
    for name, raw in output.items():
        dest = args.output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    (args.output / 'prepared.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('I verified my retained genuine Stage2, six hosts and exact original map pair.')


if __name__ == '__main__':
    main()
