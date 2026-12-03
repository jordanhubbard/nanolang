"""I refuse coherent provider, fixed-point and final-image changes before publication."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('private-root', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    base = args.private_root
    reader = args.repo.resolve() / 'docs/evidence/selfhosted-compound-audit-1322-20261203/read-candidate.py'
    metadata = json.loads((base / '15684613963.json').read_text())
    rows = []
    with tempfile.TemporaryDirectory(prefix='stage2-reader-controls-', dir=base) as temporary:
        folder = Path(temporary)
        output = folder / 'accepted.json'
        for control in ('unchanged', 'provider-job', 'stage1-byte', 'source-digest', 'late-machine'):
            meta = json.loads(json.dumps(metadata))
            packet = base / '15684613963.zip'
            expected = None
            if control != 'unchanged':
                packet = folder / 'altered.zip'
                with zipfile.ZipFile(base / '15684613963.zip') as original:
                    if control == 'provider-job':
                        name = 'predecessor-job.json'
                        value = json.loads(original.read(name)); value['id'] += 1
                        body = (json.dumps(value) + '\n').encode()
                        expected = "provider['id'] == args.provider_job"
                    elif control == 'source-digest':
                        name = 'original-bootstrap.json'
                        value = json.loads(original.read(name)); value['sources']['Makefile.gnu'] = '0' * 64
                        body = (json.dumps(value) + '\n').encode()
                        expected = "archive.read(markers[0]) == files['original-bootstrap.json']"
                    else:
                        name = 'compiler-stage1.nvm' if control == 'stage1-byte' else 'case-38/program'
                        body = bytearray(original.read(name))
                        if control == 'stage1-byte':
                            body[-1] ^= 1
                            expected = "files['compiler.nvm'] == files['compiler-stage1.nvm']"
                        else:
                            assert body[:4] == bytes.fromhex('cffaedfe')
                            assert int.from_bytes(body[4:8], 'little') == 0x0100000c
                            body[4:8] = (0x01000007).to_bytes(4, 'little')
                            expected = "struct.unpack_from('<I', data, 4)[0] == 0x0100000c"
                        body = bytes(body)
                    index = json.loads(original.read('artifacts.json'))
                    index[name] = dict(size=len(body), sha256=hashlib.sha256(body).hexdigest())
                    with zipfile.ZipFile(packet, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as altered:
                        for member in original.namelist():
                            data = body if member == name else ((json.dumps(index) + '\n').encode()
                                if member == 'artifacts.json' else original.read(member))
                            altered.writestr(member, data)
                meta['size_in_bytes'] = packet.stat().st_size
                meta['digest'] = 'sha256:' + hashlib.sha256(packet.read_bytes()).hexdigest()
            (folder / 'metadata.json').write_text(json.dumps(meta))
            if output.exists():
                output.unlink()
            command = ['python3', str(reader), '--archive', str(packet), '--metadata', str(folder / 'metadata.json'),
                '--job', str(base / '144004706621-job.json'), '--repo', str(args.repo.resolve()), '--out', str(output),
                '--head', 'a83e40d2528f3a5e0aebcde5d726decf06b53aaa', '--run', '47033749392', '--role', 'raw',
                '--platform', 'darwin', '--stage2-product', '966cbd14d56e1cc74498427a3415103976a1a93c',
                '--provider-run', '47031216066', '--provider-job', '143996258270',
                '--provider-archive', str(base / '15684938159.zip')]
            result = subprocess.run(command, cwd=args.repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
            assert (result.returncode == 0) == (control == 'unchanged'), (control, result.stderr[-2000:])
            assert output.exists() == (control == 'unchanged')
            if expected:
                assert expected.encode() in result.stderr, (control, result.stderr[-2000:])
            rows.append(dict(control=control, exit_code=result.returncode, output_published=output.exists(),
                coherent_packet_hashes=control != 'unchanged', expected_assertion=expected))
    report = dict(artifact=15684613963, provider_artifact=15684938159, controls=rows,
        accepted_reader_publication=True, native_execution=False, accepted_release=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
