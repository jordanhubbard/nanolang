"""I require early identity and late CPU semantic refusals to publish no acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('private-root', 'provider-archive', 'repo', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    base = args.private_root
    reader = args.repo.resolve() / 'docs/evidence/current-emitter-cpu-1298-20261203/read-observation.py'
    metadata = json.loads((base / '15688351626.json').read_text())
    rows = []
    with tempfile.TemporaryDirectory(prefix='cpu-reader-controls-', dir=base) as tmp:
        folder = Path(tmp); output = folder / 'accepted.json'
        for control in ('unchanged', 'wrong-head', 'wrong-digest', 'late-birth', 'late-stack-window'):
            meta = json.loads(json.dumps(metadata)); packet = base / '15688351626.zip'
            expected = None
            if control == 'wrong-head': meta['workflow_run']['head_sha'] = '0' * 40
            if control == 'wrong-digest': meta['digest'] = 'sha256:' + '0' * 64
            if control.startswith('late-'):
                packet = folder / 'altered.zip'
                with zipfile.ZipFile(base / '15688351626.zip') as original:
                    if control == 'late-birth':
                        name = 'cpu.jsonl'
                        values = [json.loads(s) for s in original.read(name).splitlines()]
                        row = next(r for r in values[10:] if r['event'] == 'sample' and r['bsd_result'] > 0)
                        row['birth_microseconds'] += 1
                        body = ''.join(json.dumps(r) + '\n' for r in values).encode()
                        expected = 'I refuse a changed process birth identity.'
                    else:
                        name = 'cpu-workers.json'
                        values = json.loads(original.read(name))
                        next(r for r in values if r['kind'] == 'dispatch-start')['terminal_seen_ns'] = 2**62
                        body = (json.dumps(values) + '\n').encode()
                        expected = 'I refuse incomplete or phase-crossing stack windows.'
                    index = json.loads(original.read('artifacts.json'))
                    index[name] = dict(size=len(body), sha256=hashlib.sha256(body).hexdigest())
                    with zipfile.ZipFile(packet, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as altered:
                        for member in original.namelist():
                            raw = body if member == name else ((json.dumps(index) + '\n').encode()
                                if member == 'artifacts.json' else original.read(member))
                            altered.writestr(member, raw)
                meta['size_in_bytes'] = packet.stat().st_size
                meta['digest'] = 'sha256:' + hashlib.sha256(packet.read_bytes()).hexdigest()
            (folder / 'metadata.json').write_text(json.dumps(meta))
            if output.exists(): output.unlink()
            command = ['python3', str(reader), '--archive', str(packet), '--metadata', str(folder / 'metadata.json'),
                '--job', str(base / '144025100421-job.json'), '--provider-archive', str(args.provider_archive),
                '--repo', str(args.repo.resolve()), '--out', str(output),
                '--observer', 'b05d8c8df732bfdc91e5dbc43f2cd6915c8ba306', '--run', '47039836823', '--job-id', '144025100421']
            run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=args.repo, timeout=180)
            assert (run.returncode == 0) == (control == 'unchanged'), (control, run.stderr[-2000:])
            assert output.exists() == (control == 'unchanged')
            if expected: assert expected.encode() in run.stderr, (control, run.stderr[-2000:])
            rows.append(dict(control=control, exit_code=run.returncode, output_published=output.exists(),
                coherent_packet_hashes=control.startswith('late-'), expected_semantic_refusal=expected))
    report = dict(artifact=15688351626, controls=rows, accepted_reader_publication=True,
        accepted_release=False, native_execution=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
