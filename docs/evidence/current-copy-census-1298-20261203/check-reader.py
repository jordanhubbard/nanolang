"""I check publication refusals against my complete actual Linux counter-control packet."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('private-root', 'repo', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    root = args.private_root.resolve()
    reader = args.repo.resolve() / 'docs/evidence/current-copy-census-1298-20261203/read-census.py'
    source = reader.read_bytes()
    meta = json.loads((root / '15692843730.json').read_text())
    archive = root / '15692843730.zip'
    sha = lambda raw: hashlib.sha256(raw).hexdigest()
    checks = []
    with tempfile.TemporaryDirectory(prefix='census-reader-controls-', dir=root) as temporary:
        directory = Path(temporary)

        def run(label, packet, metadata, accepted, needle=None):
            receipt = directory / (label + '.json')
            metadata_path = directory / (label + '-metadata.json')
            metadata_path.write_text(json.dumps(metadata))
            command = [sys.executable, str(reader), '--archive', str(packet), '--metadata', str(metadata_path),
                '--job', str(root / '144068919205-job.json'), '--repo', str(args.repo.resolve()),
                '--out', str(receipt), '--observer', 'f79aa8b2b2c808f1be6020a1102539401f2f4eea',
                '--run', '47052876108', '--job-id', '144068919205', '--platform', 'linux']
            process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            assert (process.returncode == 0) == accepted, (label, process.stderr.decode(errors='replace'))
            assert receipt.exists() == accepted, label
            if needle is not None:
                assert needle in process.stderr, (label, process.stderr)
            if accepted:
                assert json.loads(receipt.read_text())['accepted_counter_controls']
            checks.append(dict(case=label, accepted=accepted, output_published=receipt.exists()))

        run('actual', archive, meta, True)
        for label, edit in [('wrong-run', lambda m: m['workflow_run'].update(id=1)),
                            ('wrong-head', lambda m: m['workflow_run'].update(head_sha='0' * 40)),
                            ('wrong-digest', lambda m: m.update(digest='sha256:' + '0' * 64))]:
            changed = json.loads(json.dumps(meta))
            edit(changed)
            run(label, archive, changed, False)
        with zipfile.ZipFile(archive) as original:
            bodies = {row.filename: original.read(row) for row in original.infolist()}
            name = 'control-run-san.stderr'
            old = b'"raw":4,"string":5,"function":6,"struct":7'
            assert bodies[name].count(old) == 2
            # I alter only the second, killed-child snapshot, after the full normal-profile readback.
            position = bodies[name].rfind(old)
            bodies[name] = bodies[name][:position] + bodies[name][position:].replace(old,
                b'"raw":4,"string":5,"function":6,"struct":8', 1)
            index = json.loads(bodies['artifacts.json'])
            index[name] = dict(size=len(bodies[name]), sha256=sha(bodies[name]))
            bodies['artifacts.json'] = (json.dumps(index, indent=2) + '\n').encode()
            altered = directory / 'coherent-late-field-count.zip'
            with zipfile.ZipFile(altered, 'w') as output:
                for info in original.infolist():
                    output.writestr(info, bodies[info.filename])
        changed = json.loads(json.dumps(meta))
        raw = altered.read_bytes()
        changed.update(size_in_bytes=len(raw), digest='sha256:' + sha(raw))
        run('coherent-late-field-count', altered, changed, False, b"raw=4, string=5, function=6, struct=7")
    assert reader.read_bytes() == source
    args.out.write_text(json.dumps(dict(reader_sha256=sha(source), checks=checks,
        coherently_rehashed_late_semantic_refusal=True, reader_source_unchanged=True,
        native_execution=False), indent=2) + '\n')
    print('I accept the real controls and refuse four variants without publication.')


if __name__ == '__main__':
    main()
