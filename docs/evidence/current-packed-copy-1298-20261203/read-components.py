"""I retain my frozen packed-copy assertions on the corrected compiler source."""
import argparse
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HEAD = 'af4c62e10e2559c49494c393586d046fce39ca8d'
BASE = 'a41113f04b02f658f866770323f91ae24994de39'
RUN = 47041927206


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--compiler', choices=('gcc', 'clang'), required=True)
    parser.add_argument('--profile', choices=('normal', 'san'), required=True)
    args = parser.parse_args()
    job = json.loads(args.job.read_text()); meta = json.loads(args.metadata.read_text())
    assert job['run_id'] == meta['workflow_run']['id'] == RUN
    assert job['head_sha'] == meta['workflow_run']['head_sha'] == HEAD
    assert job['name'] == f'My packed record copies ({args.compiler}, {args.profile})'
    assert job['status'] == 'completed' and job['conclusion'] == 'success'
    assert any(r['name'] == 'Compare my original, candidate and disabled components' and
               r['conclusion'] == 'success' for r in job['steps'])
    path = 'docs/evidence/packed-record-copy-1298-20261203/read-components.py'
    original = subprocess.check_output(['git', 'show', BASE + ':' + path], cwd=args.repo)
    text = original.decode()
    changes = {'bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4': HEAD,
               '5cc975383194a87e8c5ffd660c1195cf45b29121': BASE,
               '47012220241': str(RUN)}
    for old, new in changes.items():
        assert text.count(old) == 1
        text = text.replace(old, new)
    tree = ast.parse(text)
    assertions = sum(isinstance(n, ast.Assert) for n in ast.walk(tree))
    assert assertions == sum(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(original)))
    image_path = args.repo / 'docs/evidence/compound-list-portable-1322-20261202/readback.py'
    helper = image_path.read_bytes()
    assert helper == subprocess.check_output(['git', 'show', BASE + ':docs/evidence/compound-list-portable-1322-20261202/readback.py'], cwd=args.repo)
    with tempfile.TemporaryDirectory(prefix='current-packed-readback-', dir=args.archive.parent) as temporary:
        withheld = Path(temporary) / 'legacy-component.json'
        saved = sys.argv
        try:
            sys.argv = [path, '--archive', str(args.archive.resolve()), '--metadata', str(args.metadata.resolve()),
                '--compiler', args.compiler, '--profile', args.profile, '--repo', str(args.repo.resolve()),
                '--output', str(withheld)]
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(tree, 'frozen-packed-component.py', 'exec'),
                     {'__name__': '__main__', '__file__': str(Path(__file__).resolve())})
        finally:
            sys.argv = saved
        report = json.loads(withheld.read_text())
        assert report['accepted_component'] and not report['release_accepted']
        assert image_path.read_bytes() == helper
    report.update(job=job['id'], frozen_reader_revision=BASE, frozen_reader_path=path,
        frozen_reader_sha256=hashlib.sha256(original).hexdigest(),
        identity_substitutions=changes, frozen_assertions_retained=assertions,
        publication_withheld_until_final_guard=True, native_execution_by_reader=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({n: report[n] for n in ('head', 'baseline', 'compiler', 'profile',
        'artifact', 'job', 'frozen_assertions_retained', 'accepted_component')}))


if __name__ == '__main__':
    main()
