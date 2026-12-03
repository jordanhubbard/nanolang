"""I refuse changed provider identities and late helper drift without publication."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('private-root', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    base = args.private_root.resolve()
    reader = args.repo.resolve() / 'docs/evidence/current-packed-copy-1298-20261203/read-components.py'
    metadata = json.loads((base / '15689495544.json').read_text())
    # I alter only this child interpreter's Path reads, never the workspace file.
    harness = '''import importlib.util,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('reader',sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class DriftingPath(type(Path())):
    reads=0
    def read_bytes(self):
        data=super().read_bytes()
        if self.name=='readback.py' and self.parent.name=='compound-list-portable-1322-20261202':
            DriftingPath.reads+=1
            if DriftingPath.reads==2:return data+b'\\n# I simulate late helper drift.\\n'
        return data
m.Path=DriftingPath
sys.argv=[sys.argv[1],*sys.argv[2:]]
m.main()
'''
    results = []
    with tempfile.TemporaryDirectory(prefix='packed-reader-controls-', dir=base) as tmp:
        folder = Path(tmp)
        for control in ('unchanged', 'wrong-run', 'wrong-head', 'wrong-digest', 'late-helper-drift'):
            meta = json.loads(json.dumps(metadata))
            if control == 'wrong-run': meta['workflow_run']['id'] += 1
            if control == 'wrong-head': meta['workflow_run']['head_sha'] = '0' * 40
            if control == 'wrong-digest': meta['digest'] = 'sha256:' + '0' * 64
            (folder / 'metadata.json').write_text(json.dumps(meta))
            output = folder / 'acceptance.json'
            if output.exists(): output.unlink()
            command = ['python3'] + (['-c', harness] if control == 'late-helper-drift' else [])
            command += [str(reader), '--archive', str(base / '15689495544.zip'),
                '--metadata', str(folder / 'metadata.json'), '--job', str(base / '144032137363-job.json'),
                '--repo', str(args.repo.resolve()), '--out', str(output), '--compiler', 'gcc', '--profile', 'normal']
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
            assert (result.returncode == 0) == (control == 'unchanged'), (control, result.stderr[-2000:])
            assert output.exists() == (control == 'unchanged')
            if control == 'late-helper-drift':
                assert b'assert image_path.read_bytes() == helper' in result.stderr, result.stderr[-2000:]
            results.append(dict(control=control, exit_code=result.returncode, output_published=output.exists(),
                workspace_mutated=False, final_helper_guard_reached=control == 'late-helper-drift'))
    args.out.write_text(json.dumps(dict(artifact=15689495544, controls=results,
        accepted_reader_publication=True, native_execution=False, accepted_release=False), indent=2) + '\n')
    print(json.dumps(results))


if __name__ == '__main__':
    main()
