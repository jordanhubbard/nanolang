"""I reject a coherently rehashed missing-poison report from my actual Darwin fixture packet."""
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
    reader = args.repo.resolve() / 'docs/evidence/darwin-record-fixtures-1332-20261203/read-fixtures.py'
    reader_source = reader.read_bytes()
    digest = lambda raw: hashlib.sha256(raw).hexdigest()
    metadata = json.loads((root / '15697854266.json').read_text())
    with tempfile.TemporaryDirectory(prefix='darwin-fixture-reader-', dir=root) as temporary:
        directory = Path(temporary)
        archive = directory / 'missing-poison.zip'
        with zipfile.ZipFile(root / '15697854266.zip') as original:
            bodies = {row.filename: original.read(row) for row in original.infolist()}
            name = 'retired-slot-poison.stderr'
            assert b'use-after-poison' in bodies[name]
            bodies[name] = bodies[name].replace(b'use-after-poison', b'missing-poison-report')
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
            '--job', str(root / '144112006600-job.json'), '--repo', str(args.repo.resolve()),
            '--out', str(receipt), '--observer', 'd4fba2d6bdb6a28b77a16d9f4e6375072b8a52f4',
            '--run', '47065699266', '--job-id', '144112006600']
        process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        assert process.returncode != 0 and not receipt.exists()
        assert b"b'use-after-poison' in files['retired-slot-poison.stderr']" in process.stderr, process.stderr
    assert reader.read_bytes() == reader_source
    args.out.write_text(json.dumps(dict(reader_sha256=digest(reader_source),
        actual_artifact=15697854266, coherently_rehashed_missing_poison_refused=True,
        refused_at_actual_poison_assertion=True, output_published=False,
        reader_source_unchanged=True, native_execution=False), indent=2) + '\n')
    print('I refuse the coherently rehashed missing-poison report without publication.')


if __name__ == '__main__':
    main()
