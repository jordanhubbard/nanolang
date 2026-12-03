"""I reject a coherently rehashed wrong-size leak report from my actual Darwin packet."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('private-root', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    root = args.private_root.resolve()
    reader = args.repo.resolve() / 'docs/evidence/current-copy-census-1298-20261203/read-census.py'
    reader_source = reader.read_bytes()
    digest = lambda raw: hashlib.sha256(raw).hexdigest()
    metadata = json.loads((root / '15699031599.json').read_text())
    with tempfile.TemporaryDirectory(prefix='darwin-leak-reader-', dir=root) as temporary:
        directory = Path(temporary)
        archive = directory / 'wrong-leak-size.zip'
        with zipfile.ZipFile(root / '15699031599.zip') as original:
            bodies = {row.filename: original.read(row) for row in original.infolist()}
            name = 'positive-leak-run.stderr'
            assert bodies[name].count(b'Direct leak of 1337 byte(s)') == 1
            bodies[name] = bodies[name].replace(b'Direct leak of 1337 byte(s)', b'Direct leak of 1338 byte(s)')
            index = json.loads(bodies['artifacts.json'])
            index[name] = dict(size=len(bodies[name]), sha256=digest(bodies[name]))
            bodies['artifacts.json'] = (json.dumps(index, indent=2) + '\n').encode()
            with zipfile.ZipFile(archive, 'w') as output:
                for row in original.infolist():
                    output.writestr(row, bodies[row.filename])
        raw = archive.read_bytes()
        metadata.update(size_in_bytes=len(raw), digest='sha256:' + digest(raw))
        metadata_path = directory / 'metadata.json'
        metadata_path.write_text(json.dumps(metadata))
        receipt = directory / 'must-not-publish.json'
        command = [sys.executable, str(reader), '--archive', str(archive), '--metadata', str(metadata_path),
            '--job', str(root / '144105611619-job.json'), '--repo', str(args.repo.resolve()),
            '--out', str(receipt), '--observer', '1a67106253c9214ee587ccabc6349fc2ea9cd482',
            '--run', '47063823742', '--job-id', '144105611619', '--platform', 'darwin',
            '--product', '2863d2d7fb528d34746915265e4438c984458c48']
        process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        assert process.returncode != 0 and not receipt.exists()
        assert b"b'Direct leak of 1337 byte(s)' in files['positive-leak-run.stderr']" in process.stderr, process.stderr
    assert reader.read_bytes() == reader_source
    args.out.write_text(json.dumps(dict(reader_sha256=digest(reader_source),
        actual_artifact=15699031599, coherently_rehashed_wrong_leak_size_refused=True,
        refused_at_actual_leak_assertion=True, output_published=False,
        reader_source_unchanged=True, native_execution=False), indent=2) + '\n')
    print('I refuse the coherently rehashed wrong-size leak report without publication.')


if __name__ == '__main__':
    main()
