"""I refuse a coherently rehashed image with sanitizer strings but no sanitizer symbols."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('private-root', 'repo', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    base = args.private_root.resolve()
    reader = args.repo.resolve() / 'docs/evidence/current-packed-copy-1298-20261203/read-ownership.py'
    metadata = json.loads((base / 'ownership-artifacts.json').read_text())
    rows = []
    with tempfile.TemporaryDirectory(prefix='ownership-reader-controls-', dir=base) as tmp:
        folder = Path(tmp)
        for profile in ('unchanged', 'wrong-run', 'wrong-digest', 'late-sanitizer-symbols'):
            root = folder / profile; root.mkdir()
            current = json.loads(json.dumps(metadata))
            for meta in current['artifacts']:
                if profile == 'late-sanitizer-symbols' and meta['id'] == 15687339987:
                    name = 'obj/test_eval_record_call_origins'
                    with zipfile.ZipFile(base / '15688521629.zip') as normal:
                        body = normal.read(name)
                    assert b'__asan_init' not in body and b'__ubsan_handle_' not in body
                    body += b'\n__asan_init\0__ubsan_handle_forged\0'
                    target = root / '15687339987.zip'
                    with zipfile.ZipFile(base / '15687339987.zip') as source, zipfile.ZipFile(
                            target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as altered:
                        info = json.loads(source.read('.test_output/parser-ownership/images.json'))
                        info[name].update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
                        for member in source.namelist():
                            raw = body if member == name else ((json.dumps(info) + '\n').encode()
                                if member == '.test_output/parser-ownership/images.json' else source.read(member))
                            altered.writestr(member, raw)
                    meta.update(size_in_bytes=target.stat().st_size,
                                digest='sha256:' + hashlib.sha256(target.read_bytes()).hexdigest())
                else:
                    (root / (str(meta['id']) + '.zip')).symlink_to(base / (str(meta['id']) + '.zip'))
            for path in base.glob('144033*-job.json'):
                (root / path.name).symlink_to(path)
            if profile == 'wrong-run': current['artifacts'][0]['workflow_run']['id'] += 1
            if profile == 'wrong-digest': current['artifacts'][0]['digest'] = 'sha256:' + '0' * 64
            (root / 'ownership-artifacts.json').write_text(json.dumps(current))
            output = root / 'accepted.json'
            result = subprocess.run(['python3', str(reader), '--private-root', str(root),
                '--repo', str(args.repo.resolve()), '--out', str(output)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=240)
            assert (result.returncode == 0) == (profile == 'unchanged'), (profile, result.stderr[-2000:])
            assert output.exists() == (profile == 'unchanged')
            if profile == 'late-sanitizer-symbols':
                assert b"assert image['image'](z.read(name)" in result.stderr, result.stderr[-2000:]
            rows.append(dict(control=profile, exit_code=result.returncode, output_published=output.exists(),
                coherent_packet_hashes=profile == 'late-sanitizer-symbols',
                late_symbol_guard_reached=profile == 'late-sanitizer-symbols'))
    args.out.write_text(json.dumps(dict(run=47042208196, controls=rows,
        accepted_reader_publication=True, native_execution=False, accepted_release=False), indent=2) + '\n')
    print(json.dumps(rows))


if __name__ == '__main__':
    main()
