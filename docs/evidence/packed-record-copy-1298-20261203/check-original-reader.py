"""I falsify publication using historical bytes without accepting a current gate."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    reader = here / 'read-original-platform.py'
    original = args.root / '15654014469.zip'
    metadata = json.loads((args.root / '15654014469.json').read_text())
    job = json.loads(subprocess.check_output(['git', 'show',
        'b487ea329a1022c6c902b77a2767b9dc607edbe5:docs/evidence/short-record-names-1298-20261202/original-linux-cache-job-api.json'],
        cwd=args.repo))
    assert metadata['workflow_run']['head_sha'] == '1154eb21e70f6af78114aca5b7d5002bb1eac83d'
    assert metadata['workflow_run']['id'] == 46965850616 and metadata['id'] == 15654014469
    assert job['id'] == 143766488732
    # I alter the in-process test fixture identities explicitly. The production
    # reader's CLI retains its current candidate/run/job constants unchanged.
    harness = '''import importlib.util,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('reader',sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.HEAD='1154eb21e70f6af78114aca5b7d5002bb1eac83d';m.RUN=46965850616
m.PROFILES['linux-cache']=('ubuntu-latest','cache',143766488732,'read-linux-cache.py',15654014469,143766488732,2)
sys.argv=[sys.argv[1],*sys.argv[2:]]
m.main()
'''
    results = []
    with tempfile.TemporaryDirectory(prefix='late-guard-control-', dir=args.root) as temporary:
        root = Path(temporary)
        job_path = root / 'job.json'; job_path.write_text(json.dumps(job))
        for kind in ('unchanged-historical', 'wrong-run', 'wrong-head', 'late-architecture'):
            meta = json.loads(json.dumps(metadata))
            archive = original
            if kind == 'wrong-run':
                meta['workflow_run']['id'] += 1
            if kind == 'wrong-head':
                meta['workflow_run']['head_sha'] = '0' * 40
            if kind == 'late-architecture':
                archive = root / 'changed.zip'
                with zipfile.ZipFile(original) as source:
                    candidates = [n for n in source.namelist() if n.endswith('/bin/nano_aot_runtime.o')]
                    assert len(candidates) == 1
                    member = candidates[0]; old = source.read(member)
                    assert old[:6] == b'\x7fELF\x02\x01' and int.from_bytes(old[18:20], 'little') == 62
                    changed = bytearray(old); changed[18:20] = (183).to_bytes(2, 'little')
                    old_hash = hashlib.sha256(old).hexdigest()
                    new_hash = hashlib.sha256(changed).hexdigest()
                    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as dest:
                        for name in source.namelist():
                            raw = source.read(name)
                            if name == member:
                                raw = bytes(changed)
                            elif name.endswith('/images-before.json') or name.endswith('/images-after.json'):
                                assert old_hash.encode() in raw
                                raw = raw.replace(old_hash.encode(), new_hash.encode())
                            dest.writestr(name, raw)
                meta.update(size_in_bytes=archive.stat().st_size,
                    digest='sha256:' + hashlib.sha256(archive.read_bytes()).hexdigest())
            meta_path = root / (kind + '-metadata.json'); meta_path.write_text(json.dumps(meta))
            out = root / (kind + '-acceptance.json')
            command = ['python3', '-c', harness, str(reader), '--cohort', 'linux-cache',
                '--archive', str(archive), '--metadata', str(meta_path), '--job', str(job_path),
                '--repo', str(args.repo.resolve()), '--out', str(out)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
            if kind == 'unchanged-historical':
                assert result.returncode == 0 and out.is_file(), result.stderr
                report = json.loads(out.read_text())
                assert report['product'] != 'bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4'
                assert report['premature_writes_withheld'] == 2
            else:
                assert result.returncode != 0 and not out.exists(), (kind, result.stderr)
                if kind == 'late-architecture':
                    legacy = subprocess.check_output(['git', 'show',
                        'b487ea329a1022c6c902b77a2767b9dc607edbe5:docs/evidence/short-record-names-1298-20261202/read-linux-cache.py'], cwd=args.repo)
                    lines = [n.lineno for n in ast.walk(ast.parse(legacy)) if isinstance(n, ast.Assert)
                        and 'unpack_from' in ast.unparse(n.test)]
                    assert lines and f'File "read-linux-cache.py", line {max(lines)},' in result.stderr, result.stderr
            results.append(dict(case=kind, exit_code=result.returncode,
                output_written=out.exists(), current_cohort_accepted=False,
                stderr=result.stderr))
    args.out.write_text(json.dumps(dict(reader_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),
        fixture_head=metadata['workflow_run']['head_sha'], fixture_run=46965850616,
        fixture_artifact=15654014469, results=results,
        native_product_executed=False, current_platform_accepted=False), indent=2) + '\n')
    print(json.dumps([dict(case=r['case'], output_written=r['output_written']) for r in results]))


if __name__ == '__main__':
    main()
