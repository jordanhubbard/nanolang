"""I require early metadata and late architecture refusals to publish no acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-root', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = args.private_root
    reader = args.repo / 'docs/evidence/selfhosted-compound-audit-1322-20261203/read-candidate.py'
    meta = json.loads((base / '15683545122.json').read_text())
    rows = []
    with tempfile.TemporaryDirectory(prefix='candidate-reader-controls-', dir=base) as folder:
        folder = Path(folder); output = folder / 'accepted.json'
        command = ['python3', str(reader.resolve()), '--archive', str(base / '15683545122.zip'),
            '--metadata', str(folder / 'metadata.json'), '--job', str(base / '143988283969-job.json'),
            '--repo', str(args.repo.resolve()), '--out', str(output), '--head',
            '26dad21b51c43a7b039608c8cb7706c82e85cee9', '--run', '47028807375', '--role', 'raw']
        for control in ('unchanged', 'wrong-run', 'wrong-head', 'wrong-size', 'wrong-digest', 'late-machine'):
            metadata = json.loads(json.dumps(meta)); argv = list(command)
            if control == 'wrong-run': metadata['workflow_run']['id'] += 1
            if control == 'wrong-head': metadata['workflow_run']['head_sha'] = '0' * 40
            if control == 'wrong-size': metadata['size_in_bytes'] += 1
            if control == 'wrong-digest': metadata['digest'] = 'sha256:' + '0' * 64
            if control == 'late-machine':
                archive = folder / 'wrong-machine.zip'
                with zipfile.ZipFile(base / '15683545122.zip') as original, zipfile.ZipFile(
                        archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as altered:
                    index = json.loads(original.read('artifacts.json'))
                    image = bytearray(original.read('case-38/program'))
                    assert image[:6] == b'\x7fELF\x02\x01' and int.from_bytes(image[18:20], 'little') == 62
                    image[18:20] = (183).to_bytes(2, 'little')
                    index['case-38/program'] = dict(size=len(image), sha256=hashlib.sha256(image).hexdigest())
                    for name in original.namelist():
                        data = (bytes(image) if name == 'case-38/program' else
                                (json.dumps(index, indent=2) + '\n').encode() if name == 'artifacts.json' else original.read(name))
                        altered.writestr(name, data)
                metadata['size_in_bytes'] = archive.stat().st_size
                metadata['digest'] = 'sha256:' + hashlib.sha256(archive.read_bytes()).hexdigest()
                argv[argv.index('--archive') + 1] = str(archive)
            (folder / 'metadata.json').write_text(json.dumps(metadata))
            if output.exists(): output.unlink()
            result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=args.repo)
            assert (result.returncode == 0) == (control == 'unchanged'), (control, result.stderr[-1500:])
            assert output.exists() == (control == 'unchanged'), control
            if control == 'late-machine':
                assert b"struct.unpack_from('<H', data, 18)[0] == 62" in result.stderr
                assert b"image_reader.image(files[f'case-{number}/program'], darwin)" in result.stderr
            rows.append(dict(control=control, exit_code=result.returncode, output_published=output.exists(),
                mutated_image='case-38/program' if control == 'late-machine' else None))
    args.out.write_text(json.dumps(dict(fixture_artifact=15683545122, role='raw', controls=rows,
        accepted_reader_publication=True, native_execution=False, accepted_release=False), indent=2) + '\n')
    print(json.dumps(rows))


if __name__ == '__main__':
    main()
