"""I verify both first candidate provisioning refusals without executing a product."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

HEAD = '74915f2b80e709ae87812f5a0333cb4336721eea'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-root', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    reports = []
    for artifact, job, role in [(15682165014, 143978219059, 'raw'), (15681286699, 143978218788, 'native')]:
        base = args.private_root
        meta = json.loads((base / f'{artifact}.json').read_text())
        provider = json.loads((base / f'{job}-job.json').read_text())
        raw = (base / f'{artifact}.zip').read_bytes()
        assert meta['workflow_run']['id'] == provider['run_id'] == 47025782932
        assert meta['workflow_run']['head_sha'] == provider['head_sha'] == HEAD
        assert meta['id'] == artifact and provider['id'] == job and not meta['expired']
        assert provider['status'] == 'completed' and provider['conclusion'] == 'failure'
        assert len(raw) == meta['size_in_bytes'] and 'sha256:' + sha(raw) == meta['digest']
        with zipfile.ZipFile(base / f'{artifact}.zip') as archive:
            names = archive.namelist()
            assert len(names) == len(set(names)) == 27 and archive.testzip() is None
            assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
            files = {n: archive.read(n) for n in names}
        load = lambda n: json.loads(files[n])
        index = load('artifacts.json')
        assert len(index) == 25 and set(index) == set(files) - {'result.json', 'artifacts.json'}
        for name, row in index.items():
            assert row == dict(size=len(files[name]), sha256=sha(files[name]))
        result = load('result.json')
        assert result['product'] == result['observer'] == HEAD
        assert result['cases'] == [] and not result['audit_passed'] and result['terminal']
        assert all(result[n + '_match'] for n in ('sources', 'tools', 'images', 'hosts'))
        assert 'hosts-before.json' not in files and load('hosts-after.json') == {}
        sources = load('sources-before.json')
        assert sources == load('sources-after.json')
        request = ''.join(HEAD + ':' + n + '\n' for n in sources).encode()
        data = subprocess.check_output(['git', 'cat-file', '--batch'], cwd=args.repo, input=request)
        offset = 0
        for name, row in sources.items():
            end = data.index(b'\n', offset); header = data[offset:end].split(); size = int(header[-1])
            body = data[end + 1:end + size + 1]; offset = end + size + 2
            assert row == dict(size=size, sha256=sha(body), git_blob=header[0].decode())
        assert offset == len(data)
        for kind in ('tools', 'images'):
            assert load(kind + '-before.json') == load(kind + '-after.json')
        commands = load('commands.json')
        assert len(commands) == 2 and commands[0]['label'] == 'build' and commands[0]['exit_code'] == 0
        assert commands[0]['timeout_seconds'] == 600
        assert commands[1]['label'] == 'compiler-seed' and commands[1]['exit_code'] == 1
        assert commands[1]['timeout_seconds'] == 1800
        assert all(c['terminal'] and not c.get('timed_out') for c in commands)
        assert b'I could not retain compiler and assembler inputs for compiler_support' in files['compiler-seed.stderr']
        assert b'I could not build foreign support' in files['compiler-seed.stderr']
        images = load('images-before.json'); assert len(images) == 5
        for name, digest in images.items():
            body = files['images/' + name]
            assert sha(body) == digest and body[:6] == b'\x7fELF\x02\x01'
            assert int.from_bytes(body[18:20], 'little') == 62
        tools = load('tools-before.json'); assert len(tools) == 5
        for name, row in tools.items():
            assert sha(files['selected-tools/' + name]) == row['sha256']
        assert files['observer.py'] == subprocess.check_output(
            ['git', 'show', HEAD + ':scripts/ci_selfhosted_compound_audit.py'], cwd=args.repo)
        reports.append(dict(role=role, run=provider['run_id'], job=job, head=HEAD, artifact=artifact,
            zip_bytes=len(raw), zip_sha256=sha(raw), members=len(files), declared_artifacts=len(index),
            git_sources=len(sources), commands=2, actual_elf_products=5, fixture_executions=0,
            compiler_seed_published=False, guards_match=True,
            diagnostic='I cannot capture compiler_support compiler/assembler inputs.',
            accepted_outcome_evidence=True, accepted_product=False))
    args.out.write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps(reports))


if __name__ == '__main__':
    main()
